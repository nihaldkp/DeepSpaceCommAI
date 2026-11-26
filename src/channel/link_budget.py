"""Free-space deep-space link-budget calculations in SI units."""

from dataclasses import dataclass
import math

import numpy as np

SPEED_OF_LIGHT_M_S = 299_792_458.0
BOLTZMANN_J_K = 1.380_649e-23


@dataclass(frozen=True)
class LinkParameters:
    distance_m: float
    carrier_frequency_hz: float
    transmit_power_w: float
    transmit_gain_dbi: float
    receive_gain_dbi: float
    system_noise_temperature_k: float
    noise_bandwidth_hz: float
    data_rate_bps: float
    pointing_loss_db: float = 0.0
    other_losses_db: float = 0.0

    def __post_init__(self) -> None:
        positive = (
            self.distance_m,
            self.carrier_frequency_hz,
            self.transmit_power_w,
            self.system_noise_temperature_k,
            self.noise_bandwidth_hz,
            self.data_rate_bps,
        )
        if not all(math.isfinite(value) and value > 0 for value in positive):
            raise ValueError("distance, frequency, power, temperature, bandwidth, and rate must be positive")
        if not all(
            math.isfinite(value)
            for value in (
                self.transmit_gain_dbi,
                self.receive_gain_dbi,
                self.pointing_loss_db,
                self.other_losses_db,
            )
        ):
            raise ValueError("antenna gains and losses must be finite")


@dataclass(frozen=True)
class LinkBudgetResult:
    free_space_path_loss_db: float
    received_power_w: float
    received_power_dbw: float
    noise_power_w: float
    snr_linear: float
    snr_db: float
    eb_n0_linear: float
    eb_n0_db: float


def free_space_path_loss_db(distance_m: float, frequency_hz: float) -> float:
    """Return free-space path loss, 20 log10(4 pi R f / c), in dB."""
    if not all(math.isfinite(v) and v > 0 for v in (distance_m, frequency_hz)):
        raise ValueError("distance_m and frequency_hz must be finite and positive")
    wavelength_m = SPEED_OF_LIGHT_M_S / frequency_hz
    return float(20.0 * math.log10(4.0 * math.pi * distance_m / wavelength_m))


def calculate_link_budget(parameters: LinkParameters) -> LinkBudgetResult:
    """Calculate received power, thermal noise, SNR, and Eb/N0."""
    fspl_db = free_space_path_loss_db(
        parameters.distance_m, parameters.carrier_frequency_hz
    )
    tx_power_dbw = 10.0 * math.log10(parameters.transmit_power_w)
    received_power_dbw = (
        tx_power_dbw
        + parameters.transmit_gain_dbi
        + parameters.receive_gain_dbi
        - fspl_db
        - parameters.pointing_loss_db
        - parameters.other_losses_db
    )
    received_power_w = 10.0 ** (received_power_dbw / 10.0)
    noise_power_w = (
        BOLTZMANN_J_K
        * parameters.system_noise_temperature_k
        * parameters.noise_bandwidth_hz
    )
    snr_linear = received_power_w / noise_power_w
    eb_n0_linear = received_power_w / (
        BOLTZMANN_J_K
        * parameters.system_noise_temperature_k
        * parameters.data_rate_bps
    )
    return LinkBudgetResult(
        free_space_path_loss_db=fspl_db,
        received_power_w=received_power_w,
        received_power_dbw=received_power_dbw,
        noise_power_w=noise_power_w,
        snr_linear=snr_linear,
        snr_db=10.0 * math.log10(snr_linear),
        eb_n0_linear=eb_n0_linear,
        eb_n0_db=10.0 * math.log10(eb_n0_linear),
    )


def doppler_shift_hz(carrier_frequency_hz: float, radial_velocity_m_s: float) -> float:
    """Return one-way Doppler; positive radial velocity means receding."""
    if not math.isfinite(carrier_frequency_hz) or carrier_frequency_hz <= 0:
        raise ValueError("carrier_frequency_hz must be finite and positive")
    if not math.isfinite(radial_velocity_m_s):
        raise ValueError("radial_velocity_m_s must be finite")
    return -carrier_frequency_hz * radial_velocity_m_s / SPEED_OF_LIGHT_M_S


def doppler_drift_hz_s(
    carrier_frequency_hz: float, radial_acceleration_m_s2: float
) -> float:
    """Return Doppler frequency derivative for positive receding acceleration."""
    if not math.isfinite(carrier_frequency_hz) or carrier_frequency_hz <= 0:
        raise ValueError("carrier_frequency_hz must be finite and positive")
    if not math.isfinite(radial_acceleration_m_s2):
        raise ValueError("radial_acceleration_m_s2 must be finite")
    return -carrier_frequency_hz * radial_acceleration_m_s2 / SPEED_OF_LIGHT_M_S
