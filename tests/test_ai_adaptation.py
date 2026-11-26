import numpy as np
import pytest

from src.adaptation.policies import required_eb_n0_db, rule_based_modulation
from src.ai.dataset import FEATURE_COLUMNS, create_simulation_dataset, split_by_channel_profile
from src.ai.training import evaluate_channel_models


def test_dataset_is_reproducible_and_profiles_do_not_leak():
    first = create_simulation_dataset(seed=77, packets_per_scenario=20, payload_bits=64)
    second = create_simulation_dataset(seed=77, packets_per_scenario=20, payload_bits=64)
    assert first.equals(second)
    split = split_by_channel_profile(first)
    assert not set(split.train_profiles) & set(split.test_profiles)
    assert set(FEATURE_COLUMNS).issubset(first.columns)
    assert "packet_success" not in FEATURE_COLUMNS
    assert "profile_id" not in FEATURE_COLUMNS
    assert set(first["packet_success"].unique()) == {0, 1}


def test_models_evaluate_only_held_out_profiles():
    dataset = create_simulation_dataset(seed=78, packets_per_scenario=20, payload_bits=64)
    result = evaluate_channel_models(dataset, seed=79)
    assert len(result.evaluations) == 2
    assert not set(result.split.train_profiles) & set(result.split.test_profiles)
    for evaluation in result.evaluations:
        assert 0.0 <= evaluation.metrics["accuracy"] <= 1.0
        assert evaluation.confusion.shape == (2, 2)


def test_rule_controller_respects_reliability_threshold():
    threshold = required_eb_n0_db(payload_bits=128, target_packet_reliability=0.9)
    assert -20.0 < threshold < 40.0
    assert rule_based_modulation(threshold + 4.0, 128, 0.9) == "QPSK"
    assert rule_based_modulation(threshold + 1.0, 128, 0.9) == "BPSK"
    with pytest.raises(ValueError):
        required_eb_n0_db(128, 1.0)
