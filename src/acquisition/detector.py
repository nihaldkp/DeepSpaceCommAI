"""Preamble acquisition by normalized correlation and frequency search."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class AcquisitionResult:
    detected: bool
    start_sample: int
    frequency_offset_hz: float
    normalized_correlation: float
    threshold: float
    acquisition_time_s: float
    false_alarm_probability_bound: float


def acquisition_threshold(
    sequence_length: int, number_of_search_cells: int, false_alarm_probability: float
) -> float:
    """Bonferroni threshold for normalized correlation under complex AWGN.

    A single-cell squared normalized correlation has Beta(1, N-1) null
    distribution for a known template in independent complex Gaussian noise.
    """
    if sequence_length < 2 or number_of_search_cells < 1:
        raise ValueError("sequence length must be >= 2 and search cells >= 1")
    if not 0.0 < false_alarm_probability < 1.0:
        raise ValueError("false_alarm_probability must be between zero and one")
    cell_probability = false_alarm_probability / number_of_search_cells
    return float(1.0 - cell_probability ** (1.0 / (sequence_length - 1)))


def acquire_preamble(
    received: NDArray[np.generic],
    preamble: NDArray[np.generic],
    sample_rate_hz: float,
    frequency_bins_hz: NDArray[np.floating],
    false_alarm_probability: float = 1e-3,
) -> AcquisitionResult:
    """Search sample offset and frequency hypotheses using normalized correlation.

    Frequency hypotheses are applied as complex derotations. The time search is
    linear; no cyclic wrap-around is allowed. Reported acquisition time is the
    observation-buffer duration plus one preamble dwell per serial frequency
    hypothesis; CPU vectorization time is not treated as RF acquisition time.
    """
    samples = np.asarray(received, dtype=np.complex128)
    template = np.asarray(preamble, dtype=np.complex128)
    frequencies = np.asarray(frequency_bins_hz, dtype=np.float64)
    if samples.ndim != 1 or template.ndim != 1 or frequencies.ndim != 1:
        raise ValueError("received, preamble, and frequency bins must be vectors")
    if template.size < 2 or samples.size < template.size or frequencies.size == 0:
        raise ValueError("need a preamble of length >= 2 and at least one full search window")
    if not np.isfinite(samples).all() or not np.isfinite(template).all():
        raise ValueError("received samples and preamble must be finite")
    if not np.isfinite(frequencies).all() or not np.isfinite(sample_rate_hz) or sample_rate_hz <= 0:
        raise ValueError("frequency bins must be finite and sample_rate_hz positive")
    if np.sum(np.abs(template) ** 2) == 0:
        raise ValueError("preamble must have non-zero energy")

    windows = samples.size - template.size + 1
    cell_count = windows * frequencies.size
    threshold = acquisition_threshold(
        template.size, cell_count, false_alarm_probability
    )
    template_energy = float(np.sum(np.abs(template) ** 2))
    sample_index = np.arange(samples.size)
    best_score = -1.0
    best_offset = 0
    best_frequency = float(frequencies[0])

    for frequency_hz in frequencies:
        derotated = samples * np.exp(
            -2j * np.pi * frequency_hz * sample_index / sample_rate_hz
        )
        correlations = np.correlate(derotated, template, mode="valid")
        energy = np.convolve(
            np.abs(derotated) ** 2,
            np.ones(template.size, dtype=np.float64),
            mode="valid",
        )
        scores = np.divide(
            np.abs(correlations) ** 2,
            template_energy * energy,
            out=np.zeros_like(energy),
            where=energy > 0.0,
        )
        offset = int(np.argmax(scores))
        if float(scores[offset]) > best_score:
            best_score = float(scores[offset])
            best_offset = offset
            best_frequency = float(frequency_hz)

    return AcquisitionResult(
        detected=best_score >= threshold,
        start_sample=best_offset,
        frequency_offset_hz=best_frequency,
        normalized_correlation=best_score,
        threshold=threshold,
        acquisition_time_s=(
            samples.size + frequencies.size * template.size
        ) / sample_rate_hz,
        false_alarm_probability_bound=false_alarm_probability,
    )
