"""Normalized flat Rayleigh fading for packet-level simulations."""

import numpy as np
from numpy.typing import NDArray


def apply_rayleigh_fading(
    signal: NDArray[np.generic],
    rng: np.random.Generator,
    coherence_symbols: int = 1,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Apply a unit-average-power complex Rayleigh channel.

    One independent coefficient is drawn per coherence block and repeated
    across that many symbols. The returned tuple is (faded_signal, channel).
    """
    samples = np.asarray(signal, dtype=np.complex128)
    if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
        raise ValueError("signal must be a non-empty finite vector")
    if coherence_symbols <= 0:
        raise ValueError("coherence_symbols must be positive")
    block_count = (samples.size + coherence_symbols - 1) // coherence_symbols
    coefficients = (
        rng.standard_normal(block_count) + 1j * rng.standard_normal(block_count)
    ) / np.sqrt(2.0)
    channel = np.repeat(coefficients, coherence_symbols)[: samples.size]
    return samples * channel, channel
