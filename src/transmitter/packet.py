"""Simple packet framing with a configurable synchronization preamble."""

import numpy as np
from numpy.typing import NDArray

BitArray = NDArray[np.uint8]


def _validate_bits(bits: NDArray[np.integer], name: str) -> BitArray:
    array = np.asarray(bits)
    if array.ndim != 1 or not np.isin(array, (0, 1)).all():
        raise ValueError(f"{name} must be a one-dimensional binary array")
    return array.astype(np.uint8, copy=False)


def frame_packet(payload_bits: NDArray[np.integer], preamble_bits: NDArray[np.integer]) -> BitArray:
    """Prepend a preamble to payload bits; the preamble is not a Barker code."""
    payload = _validate_bits(payload_bits, "payload_bits")
    preamble = _validate_bits(preamble_bits, "preamble_bits")
    if preamble.size == 0:
        raise ValueError("preamble_bits must not be empty")
    return np.concatenate((preamble, payload))


def deframe_packet(frame_bits: NDArray[np.integer], preamble_bits: NDArray[np.integer]) -> BitArray:
    """Verify and remove a known preamble from the start of a received frame."""
    frame = _validate_bits(frame_bits, "frame_bits")
    preamble = _validate_bits(preamble_bits, "preamble_bits")
    if preamble.size == 0:
        raise ValueError("preamble_bits must not be empty")
    if frame.size < preamble.size or not np.array_equal(frame[: preamble.size], preamble):
        raise ValueError("received frame does not start with the configured preamble")
    return frame[preamble.size :].copy()
