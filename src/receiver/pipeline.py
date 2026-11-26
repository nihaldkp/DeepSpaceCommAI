"""Integrated packet transmitter/channel/acquisition/synchronization/receiver."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.acquisition.detector import AcquisitionResult, acquire_preamble
from src.acquisition.sequences import maximum_length_sequence
from src.channel.fading import apply_rayleigh_fading
from src.channel.link_budget import LinkBudgetResult, LinkParameters, calculate_link_budget
from src.channel.noise import add_awgn
from src.metrics.communication import bit_error_rate
from src.synchronization.costas import CostasResult, track_bpsk_costas, track_qpsk_costas
from src.synchronization.frequency import (
    apply_frequency_offset,
    correct_frequency_offset,
    estimate_frequency_offset_hz,
)
from src.tracking.kalman import track_frequency_kalman
from src.transmitter.modulation import (
    demodulate_bpsk,
    demodulate_qpsk,
    modulate_bpsk,
    modulate_qpsk,
)
from src.transmitter.packet import frame_packet


@dataclass(frozen=True)
class EndToEndResult:
    modulation: str
    eb_n0_db: float
    link_budget: LinkBudgetResult | None
    transmitted_payload: NDArray[np.uint8]
    received_payload: NDArray[np.uint8] | None
    acquisition: AcquisitionResult
    frequency_estimate_hz: float | None
    tracking: CostasResult | None
    kalman_frequency_hz: NDArray[np.float64] | None
    ber: float | None
    packet_success: bool


def run_end_to_end(
    payload_bits: int = 256,
    modulation: str = "BPSK",
    eb_n0_db: float = 8.0,
    doppler_offset_hz: float = 12.0,
    symbol_rate_hz: float = 1000.0,
    seed: int = 2031,
    leading_symbols: int = 9,
    rayleigh_fading: bool = False,
    link_parameters: LinkParameters | None = None,
) -> EndToEndResult:
    """Run a complete packet through link budget/channel/acquisition/receiver.

    The complex baseband is unit-energy normalized. When a link budget is
    supplied, its computed Eb/N0 determines the additive-noise variance.
    Flat-fading equalization assumes a perfect per-packet channel estimate.
    """
    if payload_bits < 8 or payload_bits % 2:
        raise ValueError("payload_bits must be even and at least 8")
    if modulation not in ("BPSK", "QPSK"):
        raise ValueError("modulation must be BPSK or QPSK")
    if not np.isfinite(eb_n0_db) or not np.isfinite(doppler_offset_hz):
        raise ValueError("Eb/N0 and Doppler offset must be finite")
    if not np.isfinite(symbol_rate_hz) or symbol_rate_hz <= 0 or leading_symbols < 0:
        raise ValueError("symbol rate must be positive and leading_symbols non-negative")

    rng = np.random.default_rng(seed)
    payload = rng.integers(0, 2, payload_bits, dtype=np.uint8)
    preamble_bits = np.append(maximum_length_sequence(order=5), np.uint8(0)).astype(
        np.uint8
    )
    frame_bits = frame_packet(payload, preamble_bits)
    if modulation == "BPSK":
        modulate, demodulate = modulate_bpsk, demodulate_bpsk
        bits_per_symbol = 1
    else:
        modulate, demodulate = modulate_qpsk, demodulate_qpsk
        bits_per_symbol = 2
    transmitted_symbols = modulate(frame_bits)
    preamble_symbols = modulate(preamble_bits)

    link_result = (
        calculate_link_budget(link_parameters) if link_parameters is not None else None
    )
    actual_eb_n0_db = link_result.eb_n0_db if link_result else eb_n0_db
    es_n0_db = actual_eb_n0_db + 10.0 * np.log10(bits_per_symbol)
    channel_gain = 1.0 + 0.0j
    if rayleigh_fading:
        _, coefficients = apply_rayleigh_fading(
            np.ones(1, dtype=np.complex128), rng
        )
        channel_gain = coefficients[0]
        while abs(channel_gain) < 1e-8:
            _, coefficients = apply_rayleigh_fading(
                np.ones(1, dtype=np.complex128), rng
            )
            channel_gain = coefficients[0]
    offset_symbols = apply_frequency_offset(
        transmitted_symbols,
        doppler_offset_hz,
        symbol_rate_hz,
        initial_phase_rad=float(rng.uniform(-np.pi, np.pi)),
    )
    unit_reference = np.ones(offset_symbols.size, dtype=np.complex128)
    noise = add_awgn(unit_reference, float(es_n0_db), rng) - unit_reference
    active = offset_symbols * channel_gain + noise
    noise_std = np.sqrt(1.0 / (2.0 * 10.0 ** (es_n0_db / 10.0)))
    prefix = noise_std * (
        rng.standard_normal(leading_symbols)
        + 1j * rng.standard_normal(leading_symbols)
    )
    tail = noise_std * (
        rng.standard_normal(8) + 1j * rng.standard_normal(8)
    )
    received = np.concatenate((prefix, active, tail))

    frequency_bins = np.arange(-40.0, 40.1, 2.0)
    acquisition = acquire_preamble(
        received,
        preamble_symbols,
        symbol_rate_hz,
        frequency_bins,
        false_alarm_probability=1e-3,
    )
    if not acquisition.detected:
        return EndToEndResult(
            modulation,
            actual_eb_n0_db,
            link_result,
            payload,
            None,
            acquisition,
            None,
            None,
            None,
            None,
            False,
        )

    start = acquisition.start_sample
    frame_rx = received[start : start + transmitted_symbols.size]
    measured_frequency = estimate_frequency_offset_hz(
        frame_rx[: preamble_symbols.size],
        preamble_symbols,
        symbol_rate_hz,
    )
    corrected = correct_frequency_offset(frame_rx, measured_frequency, symbol_rate_hz)
    corrected /= channel_gain
    phase_error = np.angle(
        np.vdot(preamble_symbols, corrected[: preamble_symbols.size])
    )
    corrected *= np.exp(-1j * phase_error)

    costas = (
        track_bpsk_costas(
            corrected,
            symbol_rate_hz,
            loop_bandwidth_hz=min(10.0, symbol_rate_hz / 10.0),
            lock_error_threshold=0.35,
        )
        if modulation == "BPSK"
        else track_qpsk_costas(
            corrected,
            symbol_rate_hz,
            loop_bandwidth_hz=min(10.0, symbol_rate_hz / 10.0),
            lock_error_threshold=0.45,
        )
    )
    decoded_frame = demodulate(costas.corrected_symbols)[: frame_bits.size]
    if not np.array_equal(decoded_frame[: preamble_bits.size], preamble_bits):
        received_payload = None
        ber = None
        success = False
    else:
        received_payload = decoded_frame[
            preamble_bits.size : preamble_bits.size + payload_bits
        ]
        ber = bit_error_rate(payload, received_payload)
        success = bool(ber == 0.0)

    kalman = track_frequency_kalman(
        costas.frequency_hz,
        sample_interval_s=1.0 / symbol_rate_hz,
        measurement_noise_std_hz=0.25,
        process_noise_spectral_density_hz2_s3=0.5,
    )
    return EndToEndResult(
        modulation=modulation,
        eb_n0_db=actual_eb_n0_db,
        link_budget=link_result,
        transmitted_payload=payload,
        received_payload=received_payload,
        acquisition=acquisition,
        frequency_estimate_hz=float(measured_frequency),
        tracking=costas,
        kalman_frequency_hz=kalman.frequency_hz + measured_frequency,
        ber=ber,
        packet_success=success,
    )
