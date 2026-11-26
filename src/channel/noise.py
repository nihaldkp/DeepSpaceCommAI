"""Additive white Gaussian noise models."""

import numpy as np
from numpy.typing import NDArray


def add_awgn(
    signal: NDArray[np.generic],
    snr_db: float,
    rng: np.random.Generator,
) -> NDArray[np.generic]:
    """Add Gaussian noise at the requested average signal-to-noise ratio.

    SNR is average signal power divided by total noise power, measured per
    real sample or complex symbol. Complex noise has equal I/Q variances.
    """
    samples = np.asarray(signal)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("signal must be a non-empty one-dimensional array")
    if not np.isfinite(samples).all() or not np.isfinite(snr_db):
        raise ValueError("signal and snr_db must be finite")
    signal_power = float(np.mean(np.abs(samples) ** 2))
    if signal_power == 0.0:
        raise ValueError("signal must have non-zero average power")
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    if np.iscomplexobj(samples):
        component_std = np.sqrt(noise_power / 2.0)
        noise = component_std * (
            rng.standard_normal(samples.size) + 1j * rng.standard_normal(samples.size)
        )
    else:
        noise = np.sqrt(noise_power) * rng.standard_normal(samples.size)
    return samples + noise
