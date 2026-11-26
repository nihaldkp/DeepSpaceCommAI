import numpy as np
import pytest

from src.channel.noise import add_awgn


def test_awgn_is_reproducible_and_has_requested_power():
    signal = np.ones(200_000, dtype=np.complex128)
    first = add_awgn(signal, 10.0, np.random.default_rng(12))
    second = add_awgn(signal, 10.0, np.random.default_rng(12))
    np.testing.assert_array_equal(first, second)
    measured_noise_power = np.mean(np.abs(first - signal) ** 2)
    assert measured_noise_power == pytest.approx(0.1, rel=0.02)


def test_awgn_rejects_zero_power_signal():
    with pytest.raises(ValueError, match="non-zero"):
        add_awgn(np.zeros(4), 0.0, np.random.default_rng(0))
