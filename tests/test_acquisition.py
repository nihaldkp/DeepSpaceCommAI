import numpy as np

from src.acquisition.detector import acquire_preamble
from src.acquisition.sequences import bipolar_m_sequence, maximum_length_sequence, periodic_autocorrelation
from src.synchronization.frequency import apply_frequency_offset


def test_m_sequence_periodic_autocorrelation_properties():
    sequence = bipolar_m_sequence(order=5)
    assert sequence.size == 31
    correlation = periodic_autocorrelation(sequence)
    assert correlation[0] == 31
    np.testing.assert_array_equal(correlation[1:], -np.ones(30))
    assert np.unique(maximum_length_sequence(5)).tolist() == [0, 1]


def test_acquisition_finds_known_time_and_frequency_offset():
    preamble = bipolar_m_sequence(5).astype(np.complex128)
    base = np.concatenate((np.zeros(13), preamble, np.zeros(9))).astype(np.complex128)
    shifted = apply_frequency_offset(base, 100.0, 1000.0, initial_phase_rad=0.4)
    result = acquire_preamble(
        shifted,
        preamble,
        sample_rate_hz=1000.0,
        frequency_bins_hz=np.arange(-200.0, 201.0, 25.0),
        false_alarm_probability=1e-3,
    )
    assert result.detected
    assert result.start_sample == 13
    assert result.frequency_offset_hz == 100.0


def test_acquisition_rejects_noise_at_high_threshold():
    rng = np.random.default_rng(42)
    result = acquire_preamble(
        rng.normal(size=300) + 1j * rng.normal(size=300),
        bipolar_m_sequence(5),
        sample_rate_hz=1000.0,
        frequency_bins_hz=np.array([0.0]),
        false_alarm_probability=1e-5,
    )
    assert not result.detected
