"""Stress Costas lock/relock against drift, acceleration, steps, and noise."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.channel.noise import add_awgn
from src.synchronization.costas import track_bpsk_costas
from src.utils.data_sources import create_simulated_experiment_run


def run_scenarios(seed: int = 2034, trials: int = 8) -> pd.DataFrame:
    if trials <= 0:
        raise ValueError("trials must be positive")
    rng = np.random.default_rng(seed)
    sample_rate_hz = 1000.0
    symbol_count = 3000
    time_s = np.arange(symbol_count) / sample_rate_hz
    step_index = symbol_count // 2
    scenario_profiles = {
        "constant": np.full(symbol_count, 1.0),
        "linear_drift": 1.0 + 0.8 * time_s,
        "changing_acceleration": 1.0 + 0.4 * time_s + 0.12 * time_s**2,
        "frequency_step": np.where(np.arange(symbol_count) < step_index, 1.0, 100.0),
    }
    rows = []
    for scenario, truth in scenario_profiles.items():
        for snr_db in (0.0, 4.0, 8.0, 12.0):
            trial_rows = []
            for _ in range(trials):
                bits = rng.integers(0, 2, symbol_count, dtype=np.uint8)
                symbols = (1.0 - 2.0 * bits).astype(np.complex128)
                phase = 0.3 + 2.0 * np.pi * np.cumsum(truth) / sample_rate_hz
                clean = symbols * np.exp(1j * phase)
                received = add_awgn(clean, snr_db, rng)
                track = track_bpsk_costas(
                    received,
                    sample_rate_hz,
                    loop_bandwidth_hz=15.0,
                    lock_window_symbols=32,
                    lock_error_threshold=0.35,
                )
                evaluation_start = 100
                post_step_recovery_s = float("nan")
                if scenario == "frequency_step":
                    post_step_locked = np.flatnonzero(track.locked[step_index:])
                    if post_step_locked.size:
                        post_step_recovery_s = float(
                            post_step_locked[0] / sample_rate_hz
                        )
                    if track.locked[step_index]:
                        post_step_recovery_s = 0.0
                trial_rows.append(
                    {
                        "frequency_rmse_hz": float(
                            np.sqrt(
                                np.mean(
                                    (track.frequency_hz[evaluation_start:] - truth[evaluation_start:]) ** 2
                                )
                            )
                        ),
                        "locked_fraction": float(np.mean(track.locked)),
                        "lock_time_s": (
                            track.lock_time_s
                            if track.lock_time_s is not None
                            else float("nan")
                        ),
                        "loss_of_lock_events": track.loss_of_lock_events,
                        "mean_reacquisition_time_s": (
                            float(np.mean(track.reacquisition_times_s))
                            if track.reacquisition_times_s
                            else float("nan")
                        ),
                        "post_step_recovery_s": post_step_recovery_s,
                    }
                )
            frame = pd.DataFrame(trial_rows)
            rows.append(
                {
                    "scenario": scenario,
                    "snr_db": snr_db,
                    "trials": trials,
                    **frame.mean(numeric_only=True).to_dict(),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    data = run_scenarios()
    output = create_simulated_experiment_run(
        "tracking-scenarios",
        root=Path(__file__).resolve().parents[1],
        metadata={"seed": 2034, "trials": 8},
    )
    data.to_csv(output / "tracking_scenarios.csv", index=False)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for scenario, group in data.groupby("scenario"):
        axes[0].plot(
            group["snr_db"],
            group["frequency_rmse_hz"],
            marker="o",
            label=scenario,
        )
        axes[1].plot(
            group["snr_db"],
            group["locked_fraction"],
            marker="o",
            label=scenario,
        )
    axes[0].set(xlabel="Input complex SNR (dB)", ylabel="Frequency RMSE (Hz)")
    axes[1].set(xlabel="Input complex SNR (dB)", ylabel="Fraction classified locked", ylim=(-0.03, 1.03))
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "tracking_scenarios.png", dpi=160)
    print(data.to_string(index=False))
    print(f"Saved {output / 'tracking_scenarios.csv'} and {output / 'tracking_scenarios.png'}")


if __name__ == "__main__":
    main()
