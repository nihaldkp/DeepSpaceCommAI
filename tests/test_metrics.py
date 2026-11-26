import numpy as np
import pytest

from src.metrics.communication import (
    bit_error_rate,
    packet_error_rate,
    symbol_error_rate,
    throughput_bps,
)
from src.metrics.ber_curve import simulate_ber_curve


def test_error_metrics_and_throughput():
    tx = np.array([0, 1, 0, 1], dtype=np.uint8)
    rx = np.array([0, 0, 0, 1], dtype=np.uint8)
    assert bit_error_rate(tx, rx) == pytest.approx(0.25)
    assert symbol_error_rate(tx, rx, bits_per_symbol=2) == pytest.approx(0.5)
    assert packet_error_rate(tx.reshape(2, 2), rx.reshape(2, 2)) == pytest.approx(0.5)
    assert throughput_bps(100, 8, 10, 2.0) == pytest.approx(40.0)


def test_error_rate_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        bit_error_rate(np.array([], dtype=np.uint8), np.array([], dtype=np.uint8))


def test_monte_carlo_ber_matches_coherent_awgn_theory():
    results = simulate_ber_curve((0.0,), bit_count=100_000, seed=41)
    theoretical = float(results["theoretical_ber"].iloc[0])
    assert results["measured_ber"].to_numpy() == pytest.approx(
        [theoretical, theoretical], abs=0.004
    )
