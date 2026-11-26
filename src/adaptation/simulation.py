"""Paired adaptive-strategy simulation over reproducible changing SNR profiles."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.adaptation.policies import (
    ml_based_modulation,
    required_eb_n0_db,
    rule_based_modulation,
)
from src.channel.noise import add_awgn
from src.transmitter.modulation import (
    demodulate_bpsk,
    demodulate_qpsk,
    modulate_bpsk,
    modulate_qpsk,
)
from src.transmitter.packet import frame_packet
from src.acquisition.sequences import maximum_length_sequence


@dataclass(frozen=True)
class PacketOutcome:
    ber: float
    success: bool
    duration_s: float
    effective_es_n0_db: float


def _simulate_packet(
    modulation: str,
    es_n0_db: float,
    payload_bits: int,
    symbol_rate_hz: float,
    seed: int,
    rayleigh_fading: bool,
) -> PacketOutcome:
    rng = np.random.default_rng(seed)
    payload = rng.integers(0, 2, payload_bits, dtype=np.uint8)
    preamble = maximum_length_sequence(order=5).astype(np.uint8)
    frame = frame_packet(payload, preamble)
    if modulation == "BPSK":
        symbols = modulate_bpsk(frame)
        demodulate = demodulate_bpsk
        bits_per_symbol = 1
    elif modulation == "QPSK":
        if frame.size % 2:
            frame = np.append(frame, np.uint8(0))
        symbols = modulate_qpsk(frame)
        demodulate = demodulate_qpsk
        bits_per_symbol = 2
    else:
        raise ValueError(f"unsupported modulation: {modulation}")

    channel_gain = 1.0 + 0.0j
    if rayleigh_fading:
        channel_gain = (
            rng.standard_normal() + 1j * rng.standard_normal()
        ) / np.sqrt(2.0)
        while abs(channel_gain) < 1e-8:
            channel_gain = (
                rng.standard_normal() + 1j * rng.standard_normal()
            ) / np.sqrt(2.0)
    effective_es_n0_db = float(
        es_n0_db + 10.0 * np.log10(abs(channel_gain) ** 2)
    )
    reference = np.ones(symbols.size, dtype=np.complex128)
    noise = add_awgn(reference, float(es_n0_db), rng) - reference
    received = (symbols * channel_gain + noise) / channel_gain
    decoded = demodulate(received)[: frame.size]
    decoded_payload = decoded[preamble.size : preamble.size + payload_bits]
    payload_errors = decoded_payload != payload
    preamble_ok = np.array_equal(decoded[: preamble.size], preamble)
    success = preamble_ok and not np.any(payload_errors)
    return PacketOutcome(
        ber=float(np.mean(payload_errors)),
        success=bool(success),
        duration_s=symbols.size / symbol_rate_hz,
        effective_es_n0_db=effective_es_n0_db,
    )


def run_adaptive_comparison(
    model: object,
    seed: int = 2030,
    packets_per_snr: int = 80,
    payload_bits: int = 256,
    symbol_rate_hz: float = 1000.0,
    target_packet_reliability: float = 0.90,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare four strategies on the same ordered SNR/fading packet schedule.

    Each strategy sees the same SNR, fading profile, bits, and seed per packet.
    The adaptive policies use one packet of delayed feedback for their
    historical statistics; current SNR estimates are available at packet start.
    """
    if packets_per_snr <= 1 or payload_bits < 8 or payload_bits % 2:
        raise ValueError("packets_per_snr must exceed one and payload_bits must be even")
    snr_levels = (-6.0, -2.0, 2.0, 6.0, 10.0, 14.0, 18.0)
    strategies = ("Fixed BPSK", "Fixed QPSK", "Rule-based", "ML-based")
    history = {
        strategy: {
            order: {"ber": 0.5, "success": 0.0, "count": 0}
            for order in (1, 2)
        }
        for strategy in strategies
    }
    records = []
    sequence_rng = np.random.default_rng(seed)
    snr_threshold = required_eb_n0_db(payload_bits, target_packet_reliability)
    feedback_es_n0_db = snr_levels[0]
    for segment_index, es_n0_db in enumerate(snr_levels):
        for packet_index in range(packets_per_snr):
            packet_seed = seed + segment_index * 100_000 + packet_index
            observed_es_n0 = feedback_es_n0_db
            doppler_estimate = float(35.0 + sequence_rng.normal(0.0, 0.4))
            drift_estimate = float(0.30 + sequence_rng.normal(0.0, 0.025))
            residual_estimate = float(abs(sequence_rng.normal(0.0, 0.7)))
            confidence = float(
                np.clip(
                    np.exp(-residual_estimate / 2.0)
                    / (1.0 + np.exp(-(observed_es_n0 - 1.0) / 3.0)),
                    0.0,
                    1.0,
                )
            )
            selected = {
                "Fixed BPSK": "BPSK",
                "Fixed QPSK": "QPSK",
                "Rule-based": rule_based_modulation(
                    observed_es_n0, payload_bits, target_packet_reliability
                ),
            }
            ml_choice, ml_probabilities = ml_based_modulation(
                model,
                observed_es_n0,
                doppler_estimate,
                drift_estimate,
                confidence,
                residual_estimate,
                history["ML-based"],
                minimum_success_probability=target_packet_reliability,
            )
            selected["ML-based"] = ml_choice

            for strategy in strategies:
                modulation = selected[strategy]
                outcome = _simulate_packet(
                    modulation,
                    es_n0_db,
                    payload_bits,
                    symbol_rate_hz,
                    packet_seed,
                    rayleigh_fading=True,
                )
                order = 1 if modulation == "BPSK" else 2
                state = history[strategy][order]
                state["ber"] = (
                    state["ber"] * state["count"] + outcome.ber
                ) / (state["count"] + 1)
                state["success"] = (
                    state["success"] * state["count"] + int(outcome.success)
                ) / (state["count"] + 1)
                state["count"] += 1
                records.append(
                    {
                        "strategy": strategy,
                        "segment": segment_index,
                        "snr_es_n0_db": es_n0_db,
                        "packet_index": packet_index,
                        "modulation": modulation,
                        "ber": outcome.ber,
                        "packet_success": int(outcome.success),
                        "packet_duration_s": outcome.duration_s,
                        "effective_es_n0_db": outcome.effective_es_n0_db,
                        "estimated_es_n0_db": observed_es_n0,
                        "ml_p_bpsk": ml_probabilities.get("BPSK", np.nan),
                        "ml_p_qpsk": ml_probabilities.get("QPSK", np.nan),
                    }
                )
            feedback_es_n0_db = float(es_n0_db + sequence_rng.normal(0.0, 0.8))
    packets = pd.DataFrame(records)
    summary_rows = []
    for strategy, group in packets.groupby("strategy", sort=False):
        elapsed_s = float(group["packet_duration_s"].sum())
        successes = int(group["packet_success"].sum())
        outage_weight = group["packet_duration_s"].where(
            group["effective_es_n0_db"] < snr_threshold, 0.0
        ).sum()
        total_packets = len(group)
        recovery_time_s = float("nan")
        recovery_intervals = []
        outage_active = False
        recovery_elapsed_s = 0.0
        ordered = group.sort_values(["segment", "packet_index"])
        for row in ordered.itertuples():
            is_outage = row.effective_es_n0_db < snr_threshold
            if is_outage:
                outage_active = True
            if outage_active:
                recovery_elapsed_s += row.packet_duration_s
                if row.packet_success:
                    recovery_intervals.append(recovery_elapsed_s)
                    outage_active = False
                    recovery_elapsed_s = 0.0
        if recovery_intervals:
            recovery_time_s = float(np.mean(recovery_intervals))
        is_adaptive = strategy in ("Rule-based", "ML-based")
        switches = 0
        if is_adaptive:
            modulation = group["modulation"]
            switches = int(
                (modulation.ne(modulation.shift()) & modulation.shift().notna()).sum()
            )
        summary_rows.append(
            {
                "strategy": strategy,
                "ber": float(group["ber"].mean()),
                "per": float(1.0 - group["packet_success"].mean()),
                "throughput_bps": float(successes * payload_bits / elapsed_s),
                "outage_fraction": float(outage_weight / elapsed_s),
                "availability": float(1.0 - outage_weight / elapsed_s),
                "reliability": float(successes / total_packets),
                "spectral_efficiency_bps_hz": float(
                    successes * payload_bits / (elapsed_s * symbol_rate_hz)
                ),
                "successful_packets": successes,
                "failed_packets": total_packets - successes,
                "recovery_time_s": recovery_time_s,
                "adaptation_delay_s": (
                    float(group["packet_duration_s"].mean())
                    if is_adaptive
                    else float("nan")
                ),
                "modulation_switches": switches,
            }
        )
    return pd.DataFrame(summary_rows), packets
