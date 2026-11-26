"""Reproducible binary payload generation."""

import numpy as np
from numpy.typing import NDArray


BitArray = NDArray[np.uint8]


def generate_bits(length: int, rng: np.random.Generator) -> BitArray:
    """Generate ``length`` independent equiprobable bits using ``rng``."""
    if length < 0:
        raise ValueError("length must be non-negative")
    return rng.integers(0, 2, size=length, dtype=np.uint8)
