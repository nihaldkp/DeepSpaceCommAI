"""Second-order BPSK Costas loop for carrier phase/frequency tracking."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class CostasResult:
    corrected_symbols: NDArray[np.complex128]
    phase_rad: NDArray[np.float64]
    frequency_hz: NDArray[np.float64]
    error: NDArray[np.float64]
    locked: NDArray[np.bool_]
    loss_of_lock_events: int
    lock_time_s: float | None
    reacquisition_times_s: tuple[float, ...]


def _track_costas_loop(
    received: NDArray[np.generic],
    symbol_rate_hz: float,
    loop_bandwidth_hz: float = 0.02,
    damping: float = 0.707,
    lock_window_symbols: int = 32,
    lock_error_threshold: float = 0.2,
    modulation: str = "BPSK",
) -> CostasResult:
    """Track phase and frequency with a normalized decision-directed loop.

    Frequency estimates are in Hz. BPSK and QPSK retain their usual phase
    ambiguities; a known preamble can resolve them.
    """
    samples = np.asarray(received, dtype=np.complex128)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("received must be a finite one-dimensional vector")
    if samples.size == 0:
        raise ValueError("received must not be empty")
    if not np.isfinite(symbol_rate_hz) or symbol_rate_hz <= 0:
        raise ValueError("symbol_rate_hz must be finite and positive")
    if not 0 < loop_bandwidth_hz < symbol_rate_hz / 4:
        raise ValueError("loop_bandwidth_hz must be positive and below symbol_rate_hz/4")
    if damping <= 0 or lock_window_symbols < 2 or lock_error_threshold <= 0:
        raise ValueError("damping, lock window, and lock threshold must be positive")
    if modulation not in ("BPSK", "QPSK"):
        raise ValueError("modulation must be BPSK or QPSK")

    theta = 2.0 * np.pi * loop_bandwidth_hz / symbol_rate_hz
    denominator = 1.0 + 2.0 * damping * theta + theta**2
    alpha = 4.0 * damping * theta / denominator
    beta = 4.0 * theta**2 / denominator
    phase_state = 0.0
    frequency_state = 0.0
    corrected = np.empty(samples.size, dtype=np.complex128)
    phases = np.empty(samples.size, dtype=np.float64)
    frequencies = np.empty(samples.size, dtype=np.float64)
    errors = np.empty(samples.size, dtype=np.float64)
    lock_flags = np.zeros(samples.size, dtype=np.bool_)
    was_locked = False
    loss_events = 0

    for index, sample in enumerate(samples):
        value = sample * np.exp(-1j * phase_state)
        amplitude = max(abs(value), np.finfo(float).tiny)
        if modulation == "BPSK":
            detector_error = np.sign(value.real) * value.imag
        else:
            detector_error = (
                np.sign(value.real) * value.imag
                - np.sign(value.imag) * value.real
            )
        error = float(detector_error / amplitude)
        frequency_state += beta * error
        phase_state += frequency_state + alpha * error
        phase_state = float(np.angle(np.exp(1j * phase_state)))
        corrected[index] = value
        phases[index] = phase_state
        frequencies[index] = frequency_state * symbol_rate_hz / (2.0 * np.pi)
        errors[index] = error

        start = max(0, index - lock_window_symbols + 1)
        recent_error = float(np.sqrt(np.mean(errors[start : index + 1] ** 2)))
        locked_now = index + 1 >= lock_window_symbols and recent_error < lock_error_threshold
        lock_flags[index] = locked_now
        if was_locked and not locked_now:
            loss_events += 1
        was_locked = locked_now

    first_lock = np.flatnonzero(lock_flags)
    lock_time_s = (
        float(first_lock[0] / symbol_rate_hz) if first_lock.size else None
    )
    loss_indices = np.flatnonzero(lock_flags[:-1] & ~lock_flags[1:]) + 1
    relock_indices = np.flatnonzero(~lock_flags[:-1] & lock_flags[1:]) + 1
    reacquisition_times = []
    for relock_index in relock_indices:
        prior_losses = loss_indices[loss_indices < relock_index]
        if prior_losses.size:
            reacquisition_times.append(
                float((relock_index - prior_losses[-1]) / symbol_rate_hz)
            )
    return CostasResult(
        corrected_symbols=corrected,
        phase_rad=phases,
        frequency_hz=frequencies,
        error=errors,
        locked=lock_flags,
        loss_of_lock_events=loss_events,
        lock_time_s=lock_time_s,
        reacquisition_times_s=tuple(reacquisition_times),
    )


def track_bpsk_costas(
    received: NDArray[np.generic],
    symbol_rate_hz: float,
    loop_bandwidth_hz: float = 0.02,
    damping: float = 0.707,
    lock_window_symbols: int = 32,
    lock_error_threshold: float = 0.2,
) -> CostasResult:
    """Track BPSK carrier phase/frequency; the phase has a 180-degree ambiguity."""
    return _track_costas_loop(
        received,
        symbol_rate_hz,
        loop_bandwidth_hz,
        damping,
        lock_window_symbols,
        lock_error_threshold,
        modulation="BPSK",
    )


def track_qpsk_costas(
    received: NDArray[np.generic],
    symbol_rate_hz: float,
    loop_bandwidth_hz: float = 0.02,
    damping: float = 0.707,
    lock_window_symbols: int = 32,
    lock_error_threshold: float = 0.2,
) -> CostasResult:
    """Track Gray-coded QPSK carrier phase/frequency with a fourfold ambiguity."""
    return _track_costas_loop(
        received,
        symbol_rate_hz,
        loop_bandwidth_hz,
        damping,
        lock_window_symbols,
        lock_error_threshold,
        modulation="QPSK",
    )
