import numpy as np
import pytest

from src.adaptation.simulation import run_adaptive_comparison
from src.channel.fading import apply_rayleigh_fading
from src.channel.link_budget import LinkParameters
from src.receiver.pipeline import run_end_to_end
from src.simulation.closed_loop import run_closed_loop_simulation
from src.synchronization.costas import track_qpsk_costas
from src.synchronization.frequency import apply_frequency_offset


class _DeterministicProbabilityModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, features):
        order = features["modulation_order"].to_numpy()
        snr = features["snr_estimate_db"].to_numpy()
        probability = 1.0 / (1.0 + np.exp(-(snr - 7.0 - 3.0 * (order - 1.0))))
        return np.column_stack((1.0 - probability, probability))


@pytest.mark.parametrize("modulation", ["BPSK", "QPSK"])
def test_full_receiver_acquires_tracks_and_recovers_packet(modulation):
    result = run_end_to_end(
        payload_bits=128,
        modulation=modulation,
        eb_n0_db=18.0,
        doppler_offset_hz=12.0,
        seed=10,
    )
    assert result.acquisition.detected
    assert result.acquisition.start_sample == 9
    assert result.frequency_estimate_hz == pytest.approx(12.0, abs=1.0)
    assert result.packet_success
    assert result.ber == 0.0
    assert result.tracking is not None
    assert result.kalman_frequency_hz is not None


def test_link_budget_eb_n0_drives_integrated_channel_noise():
    parameters = LinkParameters(
        distance_m=2.25e11,
        carrier_frequency_hz=8.4e9,
        transmit_power_w=20.0,
        transmit_gain_dbi=45.0,
        receive_gain_dbi=60.0,
        system_noise_temperature_k=25.0,
        noise_bandwidth_hz=20_000.0,
        data_rate_bps=1_000.0,
        pointing_loss_db=1.0,
    )
    result = run_end_to_end(
        payload_bits=128,
        modulation="BPSK",
        link_parameters=parameters,
        seed=20,
    )
    assert result.link_budget is not None
    assert result.eb_n0_db == pytest.approx(result.link_budget.eb_n0_db)
    assert result.packet_success


def test_rayleigh_fading_is_reproducible_and_unit_average_power():
    signal = np.ones(100_000, dtype=np.complex128)
    first, channel = apply_rayleigh_fading(
        signal, np.random.default_rng(5), coherence_symbols=1
    )
    second, _ = apply_rayleigh_fading(
        signal, np.random.default_rng(5), coherence_symbols=1
    )
    np.testing.assert_array_equal(first, second)
    assert np.mean(np.abs(channel) ** 2) == pytest.approx(1.0, rel=0.02)


def test_qpsk_costas_loop_corrects_phase_and_frequency():
    bits = np.tile(np.array([0, 0, 0, 1, 1, 1, 1, 0]), 100)
    symbols = ((1 - 2 * bits[::2]) + 1j * (1 - 2 * bits[1::2])) / np.sqrt(2)
    shifted = apply_frequency_offset(symbols, 1.0, 1000.0, initial_phase_rad=0.2)
    result = track_qpsk_costas(
        shifted, 1000.0, loop_bandwidth_hz=15.0, lock_window_symbols=32
    )
    assert np.mean(result.locked[-100:]) > 0.8
    assert np.mean(np.abs(result.frequency_hz[-100:] - 1.0)) < 0.5


def test_adaptive_comparison_uses_paired_profiles_and_returns_real_metrics():
    summary, packets = run_adaptive_comparison(
        _DeterministicProbabilityModel(),
        seed=15,
        packets_per_snr=3,
        payload_bits=64,
    )
    assert set(summary["strategy"]) == {
        "Fixed BPSK",
        "Fixed QPSK",
        "Rule-based",
        "ML-based",
    }
    assert packets.groupby("strategy").size().nunique() == 1
    assert set(packets["packet_success"].unique()).issubset({0, 1})
    assert np.isfinite(summary["throughput_bps"]).all()
    channel_conditions = packets.pivot_table(
        index=["segment", "packet_index"],
        columns="strategy",
        values="effective_es_n0_db",
    )
    np.testing.assert_allclose(
        channel_conditions.to_numpy(),
        np.repeat(channel_conditions.iloc[:, [0]].to_numpy(), 4, axis=1),
    )


def test_closed_loop_uses_previous_receiver_feedback():
    results = run_closed_loop_simulation(
        _DeterministicProbabilityModel(),
        policy="ml",
        eb_n0_levels_db=(12.0,),
        packets_per_level=3,
        payload_bits=64,
        seed=19,
    )
    assert len(results) == 3
    assert results.loc[0, "modulation"] == "BPSK"
    assert results.loc[1, "estimated_doppler_hz"] == pytest.approx(12.0, abs=1.0)
    assert results.loc[1, "feedback_tracking_confidence"] >= 0.0
