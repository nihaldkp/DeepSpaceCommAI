import numpy as np
import pytest

from src.synchronization.costas import track_bpsk_costas
from src.synchronization.frequency import (
    apply_frequency_offset,
    correct_frequency_offset,
    estimate_frequency_offset_hz,
)
from src.tracking.kalman import track_frequency_kalman


def test_frequency_estimate_and_correction():
    symbols = np.where(np.arange(256) % 2, -1.0, 1.0).astype(np.complex128)
    shifted = apply_frequency_offset(symbols, 37.5, 1000.0, initial_phase_rad=0.6)
    estimate = estimate_frequency_offset_hz(shifted, symbols, 1000.0)
    assert estimate == pytest.approx(37.5, abs=1e-8)
    corrected = correct_frequency_offset(shifted, estimate, 1000.0)
    assert np.max(np.abs(np.angle(corrected * np.conj(symbols)) - np.angle(corrected[0]))) < 1e-8


def test_costas_loop_tracks_small_bpsk_frequency_offset():
    bits = np.random.default_rng(2).integers(0, 2, size=1200)
    symbols = (1.0 - 2.0 * bits).astype(np.complex128)
    shifted = apply_frequency_offset(symbols, 2.0, 1000.0, initial_phase_rad=0.5)
    result = track_bpsk_costas(
        shifted, symbol_rate_hz=1000.0, loop_bandwidth_hz=15.0, lock_window_symbols=32
    )
    assert np.mean(result.locked[-200:]) > 0.9
    assert np.mean(np.abs(result.frequency_hz[-200:] - 2.0)) < 0.2
    decisions = (result.corrected_symbols.real < 0).astype(np.uint8)
    np.testing.assert_array_equal(decisions, bits.astype(np.uint8))


def test_costas_detects_loss_and_recovers_after_frequency_step():
    rng = np.random.default_rng(42)
    sample_rate_hz = 1000.0
    symbol_count = 6000
    bits = rng.integers(0, 2, symbol_count, dtype=np.uint8)
    symbols = (1.0 - 2.0 * bits).astype(np.complex128)
    frequency = np.where(np.arange(symbol_count) < 3000, 1.0, 100.0)
    phase = 0.2 + 2.0 * np.pi * np.cumsum(frequency) / sample_rate_hz
    received = symbols * np.exp(1j * phase)
    result = track_bpsk_costas(
        received,
        sample_rate_hz,
        loop_bandwidth_hz=15.0,
        lock_window_symbols=32,
    )
    assert result.loss_of_lock_events >= 1
    assert not result.locked[3000:3100].all()
    assert result.locked[-300:].mean() > 0.95
    assert np.mean(result.frequency_hz[-300:]) == pytest.approx(100.0, abs=1.0)
    assert result.lock_time_s is not None
    assert result.reacquisition_times_s


def test_kalman_frequency_tracking_reduces_measurement_rmse():
    rng = np.random.default_rng(9)
    time_s = np.arange(500) * 0.1
    truth = 12.0 + 0.3 * time_s
    measurements = truth + rng.normal(0.0, 0.8, size=truth.size)
    result = track_frequency_kalman(
        measurements, 0.1, measurement_noise_std_hz=0.8,
        process_noise_spectral_density_hz2_s3=0.0009,
    )
    raw_rmse = np.sqrt(np.mean((measurements[20:] - truth[20:]) ** 2))
    filtered_rmse = np.sqrt(np.mean((result.frequency_hz[20:] - truth[20:]) ** 2))
    assert filtered_rmse < raw_rmse
    assert np.all(np.linalg.eigvalsh(result.covariance) > 0)
