"""Constant-acceleration-noise Kalman tracking of frequency and drift."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class KalmanResult:
    state: NDArray[np.float64]
    covariance: NDArray[np.float64]

    @property
    def frequency_hz(self) -> NDArray[np.float64]:
        return self.state[:, 0]

    @property
    def drift_hz_s(self) -> NDArray[np.float64]:
        return self.state[:, 1]


def track_frequency_kalman(
    measurements_hz: NDArray[np.floating],
    sample_interval_s: float,
    measurement_noise_std_hz: float,
    process_noise_spectral_density_hz2_s3: float,
    initial_frequency_hz: float | None = None,
    initial_drift_hz_s: float = 0.0,
) -> KalmanResult:
    """Estimate frequency and drift using state [frequency_Hz, drift_Hz/s].

    The process model assumes continuous white acceleration noise driving
    frequency drift. Its spectral density is in Hz^2/s^3.
    """
    measurements = np.asarray(measurements_hz, dtype=np.float64)
    if measurements.ndim != 1 or measurements.size == 0 or not np.isfinite(measurements).all():
        raise ValueError("measurements_hz must be a non-empty finite vector")
    if not np.isfinite(sample_interval_s) or sample_interval_s <= 0:
        raise ValueError("sample_interval_s must be finite and positive")
    if not np.isfinite(measurement_noise_std_hz) or measurement_noise_std_hz <= 0:
        raise ValueError("measurement_noise_std_hz must be finite and positive")
    if (
        not np.isfinite(process_noise_spectral_density_hz2_s3)
        or process_noise_spectral_density_hz2_s3 < 0
    ):
        raise ValueError(
            "process_noise_spectral_density_hz2_s3 must be finite and non-negative"
        )
    if not np.isfinite(initial_drift_hz_s):
        raise ValueError("initial_drift_hz_s must be finite")

    dt = sample_interval_s
    transition = np.array([[1.0, dt], [0.0, 1.0]])
    observation = np.array([[1.0, 0.0]])
    spectral_density = process_noise_spectral_density_hz2_s3
    process_covariance = spectral_density * np.array(
        [[dt**3 / 3.0, dt**2 / 2.0], [dt**2 / 2.0, dt]]
    )
    measurement_variance = measurement_noise_std_hz**2
    state = np.array(
        [measurements[0] if initial_frequency_hz is None else initial_frequency_hz, initial_drift_hz_s],
        dtype=np.float64,
    )
    covariance = np.diag([measurement_variance * 10.0, measurement_variance])
    states = np.empty((measurements.size, 2), dtype=np.float64)
    covariances = np.empty((measurements.size, 2, 2), dtype=np.float64)

    for index, measurement in enumerate(measurements):
        predicted_state = transition @ state
        predicted_covariance = transition @ covariance @ transition.T + process_covariance
        innovation = measurement - predicted_state[0]
        innovation_variance = float(
            (observation @ predicted_covariance @ observation.T)[0, 0]
            + measurement_variance
        )
        gain = (predicted_covariance @ observation.T / innovation_variance).reshape(2)
        state = predicted_state + gain * innovation
        identity_minus_kh = np.eye(2) - np.outer(gain, observation.reshape(2))
        covariance = (
            identity_minus_kh @ predicted_covariance @ identity_minus_kh.T
            + np.outer(gain, gain) * measurement_variance
        )
        states[index] = state
        covariances[index] = covariance

    return KalmanResult(state=states, covariance=covariances)
