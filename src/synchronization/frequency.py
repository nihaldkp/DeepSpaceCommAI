"""Known-symbol frequency-offset estimation and complex-baseband correction."""

import numpy as np
from numpy.typing import NDArray


def estimate_frequency_offset_hz(
    received: NDArray[np.generic],
    reference: NDArray[np.generic],
    sample_rate_hz: float,
) -> float:
    """Estimate constant carrier offset from the phase slope of known symbols."""
    rx = np.asarray(received, dtype=np.complex128)
    ref = np.asarray(reference, dtype=np.complex128)
    if rx.ndim != 1 or ref.ndim != 1 or rx.size != ref.size or rx.size < 2:
        raise ValueError("received and reference must be equal-length vectors of length >= 2")
    if not np.isfinite(rx).all() or not np.isfinite(ref).all():
        raise ValueError("received and reference symbols must be finite")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be finite and positive")
    if np.any(np.abs(ref) == 0):
        raise ValueError("reference symbols must have non-zero magnitude")
    phase = np.unwrap(np.angle(rx * np.conj(ref)))
    index = np.arange(rx.size, dtype=np.float64)
    centered_index = index - index.mean()
    slope = float(np.dot(centered_index, phase - phase.mean()) / np.dot(centered_index, centered_index))
    return slope * sample_rate_hz / (2.0 * np.pi)


def correct_frequency_offset(
    samples: NDArray[np.generic], frequency_offset_hz: float, sample_rate_hz: float
) -> NDArray[np.complex128]:
    """Derotate complex baseband samples by an estimated carrier offset."""
    values = np.asarray(samples, dtype=np.complex128)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("samples must be a finite vector")
    if not np.isfinite(frequency_offset_hz):
        raise ValueError("frequency_offset_hz must be finite")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be finite and positive")
    index = np.arange(values.size, dtype=np.float64)
    return values * np.exp(-2j * np.pi * frequency_offset_hz * index / sample_rate_hz)


def apply_frequency_offset(
    samples: NDArray[np.generic],
    frequency_offset_hz: float,
    sample_rate_hz: float,
    initial_phase_rad: float = 0.0,
) -> NDArray[np.complex128]:
    """Apply constant frequency and phase offset to a complex waveform."""
    values = np.asarray(samples, dtype=np.complex128)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("samples must be a finite vector")
    if not np.isfinite(frequency_offset_hz) or not np.isfinite(initial_phase_rad):
        raise ValueError("frequency and phase offsets must be finite")
    if not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("sample_rate_hz must be finite and positive")
    index = np.arange(values.size, dtype=np.float64)
    phase = initial_phase_rad + 2.0 * np.pi * frequency_offset_hz * index / sample_rate_hz
    return values * np.exp(1j * phase)
