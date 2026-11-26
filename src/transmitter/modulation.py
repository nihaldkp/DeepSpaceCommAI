"""Coherent BPSK and Gray-mapped QPSK modulation and hard decisions."""

import numpy as np
from numpy.typing import NDArray

BitArray = NDArray[np.uint8]


def _validate_bits(bits: NDArray[np.integer]) -> BitArray:
    array = np.asarray(bits)
    if array.ndim != 1 or not np.isin(array, (0, 1)).all():
        raise ValueError("bits must be a one-dimensional binary array")
    return array.astype(np.uint8, copy=False)


def modulate_bpsk(bits: NDArray[np.integer]) -> NDArray[np.float64]:
    """Map bit 0 to +1 and bit 1 to -1 (unit symbol energy)."""
    return 1.0 - 2.0 * _validate_bits(bits)


def demodulate_bpsk(symbols: NDArray[np.generic]) -> BitArray:
    """Make zero-threshold hard decisions on real BPSK symbols."""
    received = np.asarray(symbols)
    if received.ndim != 1 or not np.isfinite(received).all():
        raise ValueError("symbols must be a finite one-dimensional array")
    return (received.real < 0).astype(np.uint8)


def modulate_qpsk(bits: NDArray[np.integer]) -> NDArray[np.complex128]:
    """Map bit pairs to unit-energy Gray-coded QPSK symbols."""
    validated = _validate_bits(bits)
    if validated.size % 2:
        raise ValueError("QPSK requires an even number of input bits")
    pairs = validated.reshape(-1, 2)
    in_phase = 1.0 - 2.0 * pairs[:, 0]
    quadrature = 1.0 - 2.0 * pairs[:, 1]
    return (in_phase + 1j * quadrature) / np.sqrt(2.0)


def demodulate_qpsk(symbols: NDArray[np.generic]) -> BitArray:
    """Hard-decision decode the in-phase and quadrature signs."""
    received = np.asarray(symbols)
    if received.ndim != 1 or not np.isfinite(received).all():
        raise ValueError("symbols must be a finite one-dimensional array")
    decisions = np.empty((received.size, 2), dtype=np.uint8)
    decisions[:, 0] = received.real < 0
    decisions[:, 1] = received.imag < 0
    return decisions.reshape(-1)
