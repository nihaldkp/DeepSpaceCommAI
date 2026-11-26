"""Leakage-aware synthetic packet dataset generation from the channel model."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.channel.noise import add_awgn
from src.channel.fading import apply_rayleigh_fading
from src.synchronization.frequency import apply_frequency_offset
from src.transmitter.modulation import (
    demodulate_bpsk,
    demodulate_qpsk,
    modulate_bpsk,
    modulate_qpsk,
)

FEATURE_COLUMNS = (
    "snr_estimate_db",
    "modulation_order",
    "doppler_estimate_hz",
    "drift_estimate_hz_s",
    "tracking_confidence",
    "frequency_residual_estimate_hz",
    "prior_ber",
    "prior_packet_success",
)


@dataclass(frozen=True)
class DatasetSplit:
    train: pd.DataFrame
    test: pd.DataFrame
    train_profiles: tuple[str, ...]
    test_profiles: tuple[str, ...]


def create_simulation_dataset(
    seed: int = 2028,
    packets_per_scenario: int = 40,
    payload_bits: int = 128,
) -> pd.DataFrame:
    """Simulate packet outcomes over grouped unseen Doppler/fading profiles.

    The label is the actual packet-success outcome. All history features are
    computed from earlier packets only. `profile_id` is a grouping key and is
    deliberately not an input feature.
    """
    if packets_per_scenario < 2 or payload_bits < 8 or payload_bits % 2:
        raise ValueError("use at least two packets and an even payload of at least 8 bits")

    rng = np.random.default_rng(seed)
    rows = []
    snr_values = (-6.0, -2.0, 2.0, 6.0, 10.0, 14.0, 18.0)
    doppler_values = (0.0, 15.0, 35.0)
    drift_values = (0.0, 0.15, 0.30)
    fading_values = (False, True)
    symbol_rate_hz = 1000.0
    for doppler_hz in doppler_values:
        for drift_hz_s in drift_values:
            for fading in fading_values:
                profile_id = (
                    f"doppler={doppler_hz:.1f}|drift={drift_hz_s:.2f}|"
                    f"rayleigh={int(fading)}"
                )
                for snr_db in snr_values:
                    history = {
                        order: {"ber": 0.5, "success": 0.0, "count": 0}
                        for order in (1, 2)
                    }
                    for packet_index in range(packets_per_scenario):
                        bits = rng.integers(0, 2, payload_bits, dtype=np.uint8)
                        for order, modulate, demodulate in (
                            (1, modulate_bpsk, demodulate_bpsk),
                            (2, modulate_qpsk, demodulate_qpsk),
                        ):
                            received_snr_estimate = snr_db + rng.normal(0.0, 1.0)
                            doppler_estimate = doppler_hz + rng.normal(
                                0.0, 0.4 + 0.02 * abs(drift_hz_s)
                            )
                            drift_estimate = drift_hz_s + rng.normal(0.0, 0.025)
                            frequency_error_std = 0.15 + 0.8 * 10.0 ** (-snr_db / 20.0)
                            frequency_error = rng.normal(0.0, frequency_error_std)
                            frequency_measurement = frequency_error + rng.normal(
                                0.0, frequency_error_std * 0.2
                            )
                            tracking_confidence = float(
                                np.clip(
                                    np.exp(-abs(frequency_measurement) / 2.0)
                                    * (1.0 / (1.0 + np.exp(-(snr_db + 1.0) / 3.0))),
                                    0.0,
                                    1.0,
                                )
                            )

                            symbols = modulate(bits)
                            channel_gain = 1.0 + 0.0j
                            if fading:
                                _, channel = apply_rayleigh_fading(
                                    np.array([1.0 + 0.0j]), rng
                                )
                                channel_gain = channel[0]
                                while abs(channel_gain) < 1e-8:
                                    _, channel = apply_rayleigh_fading(
                                        np.array([1.0 + 0.0j]), rng
                                    )
                                    channel_gain = channel[0]
                            es_n0_db = snr_db
                            unit_reference = np.ones(symbols.size, dtype=np.complex128)
                            noise = (
                                add_awgn(unit_reference, float(es_n0_db), rng)
                                - unit_reference
                            )
                            noisy = symbols * channel_gain + noise
                            symbols_per_packet = symbols.size
                            residual_offset = (
                                frequency_error
                                + drift_hz_s * symbols_per_packet / symbol_rate_hz / 2.0
                            )
                            noisy = apply_frequency_offset(
                                noisy, residual_offset, symbol_rate_hz
                            )
                            if fading:
                                noisy = noisy / channel_gain
                            decoded = demodulate(noisy)
                            ber = float(np.mean(decoded != bits))
                            success = int(np.array_equal(decoded, bits))
                            previous = history[order]
                            rows.append(
                                {
                                    "profile_id": profile_id,
                                    "scenario_id": f"{profile_id}|snr={snr_db:.1f}",
                                    "es_n0_db_truth": snr_db,
                                    "snr_estimate_db": received_snr_estimate,
                                    "modulation_order": order,
                                    "doppler_estimate_hz": doppler_estimate,
                                    "drift_estimate_hz_s": drift_estimate,
                                    "tracking_confidence": tracking_confidence,
                                    "frequency_residual_estimate_hz": abs(
                                        frequency_measurement
                                    ),
                                    "prior_ber": previous["ber"],
                                    "prior_packet_success": previous["success"],
                                    "packet_index": packet_index,
                                    "packet_success": success,
                                    "packet_ber": ber,
                                    "rayleigh_fading": int(fading),
                                }
                            )
                            previous["ber"] = (
                                previous["ber"] * previous["count"] + ber
                            ) / (previous["count"] + 1)
                            previous["success"] = (
                                previous["success"] * previous["count"] + success
                            ) / (previous["count"] + 1)
                            previous["count"] += 1

    dataset = pd.DataFrame(rows)
    if dataset[list(FEATURE_COLUMNS)].isna().any().any():
        raise RuntimeError("generated feature matrix contains missing values")
    if not set(dataset["packet_success"].unique()).issubset({0, 1}):
        raise RuntimeError("packet_success labels are not binary")
    return dataset


def split_by_channel_profile(
    dataset: pd.DataFrame,
    held_out_profiles: tuple[str, ...] | None = None,
) -> DatasetSplit:
    """Create an explicit profile-held-out split with no group overlap."""
    if "profile_id" not in dataset or "packet_success" not in dataset:
        raise ValueError("dataset must contain profile_id and packet_success")
    profiles = tuple(sorted(dataset["profile_id"].unique()))
    if held_out_profiles is None:
        held_out_profiles = tuple(
            profile
            for profile in profiles
            if "doppler=35.0|drift=0.30|rayleigh=1" in profile
        )
    test_profiles = tuple(sorted(set(held_out_profiles)))
    if not test_profiles or not set(test_profiles).issubset(profiles):
        raise ValueError("held_out_profiles must name one or more dataset profiles")
    train = dataset.loc[~dataset["profile_id"].isin(test_profiles)].copy()
    test = dataset.loc[dataset["profile_id"].isin(test_profiles)].copy()
    if train.empty or test.empty:
        raise ValueError("profile split must have non-empty train and test sets")
    train_profiles = tuple(sorted(train["profile_id"].unique()))
    test_profiles_actual = tuple(sorted(test["profile_id"].unique()))
    if set(train_profiles) & set(test_profiles_actual):
        raise RuntimeError("channel profile leakage detected across train/test split")
    return DatasetSplit(train, test, train_profiles, test_profiles_actual)
