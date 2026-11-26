"""Generate a seeded acquisition detection/false-alarm sweep and plot."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.acquisition.detector import acquire_preamble
from src.acquisition.sequences import bipolar_m_sequence
from src.synchronization.frequency import apply_frequency_offset
from src.utils.data_sources import create_simulated_experiment_run


def run_sweep(seed: int = 2026, trials_per_snr: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    preamble = bipolar_m_sequence(order=5).astype(np.complex128)
    sample_rate_hz = 1000.0
    frequency_bins_hz = np.arange(-20.0, 20.1, 2.0)
    snr_values_db = (-8.0, -4.0, 0.0, 4.0, 8.0, 12.0)
    rows = []

    for snr_db in snr_values_db:
        detections = 0
        errors_hz = []
        for _ in range(trials_per_snr):
            start = int(rng.integers(8, 24))
            offset_hz = float(rng.uniform(-18.0, 18.0))
            phase_rad = float(rng.uniform(-np.pi, np.pi))
            active = apply_frequency_offset(
                preamble, offset_hz, sample_rate_hz, phase_rad
            )
            signal = np.zeros(80, dtype=np.complex128)
            signal[start : start + preamble.size] = active
            noise_std = np.sqrt(1.0 / (2.0 * 10.0 ** (snr_db / 10.0)))
            received = signal + noise_std * (
                rng.standard_normal(signal.size) + 1j * rng.standard_normal(signal.size)
            )
            result = acquire_preamble(
                received,
                preamble,
                sample_rate_hz,
                frequency_bins_hz,
                false_alarm_probability=0.01,
            )
            detections += int(result.detected)
            if result.detected:
                errors_hz.append(result.frequency_offset_hz - offset_hz)
        rows.append(
            {
                "snr_db": snr_db,
                "detection_probability": detections / trials_per_snr,
                "frequency_rmse_hz": (
                    float(np.sqrt(np.mean(np.square(errors_hz))))
                    if errors_hz
                    else float("nan")
                ),
                "trials": trials_per_snr,
            }
        )

    false_alarms = 0
    false_alarm_trials = 300
    noise_std = 1.0 / np.sqrt(2.0)
    for _ in range(false_alarm_trials):
        noise = noise_std * (
            rng.standard_normal(80) + 1j * rng.standard_normal(80)
        )
        result = acquire_preamble(
            noise,
            preamble,
            sample_rate_hz,
            frequency_bins_hz,
            false_alarm_probability=0.01,
        )
        false_alarms += int(result.detected)
    for row in rows:
        row["measured_false_alarm_probability"] = false_alarms / false_alarm_trials
        row["false_alarm_trials"] = false_alarm_trials
    return pd.DataFrame(rows)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    results = run_sweep()
    output = create_simulated_experiment_run(
        "acquisition-sweep",
        root=root,
        metadata={"seed": 2026, "trials_per_snr": 120},
    )
    results.to_csv(output / "acquisition_sweep.csv", index=False)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(results["snr_db"], results["detection_probability"], "o-", label="Detection")
    axis.axhline(
        results["measured_false_alarm_probability"].iloc[0],
        color="tab:red",
        linestyle="--",
        label="Measured false alarm (noise only)",
    )
    axis.set(xlabel="Input SNR (dB)", ylabel="Probability", ylim=(-0.03, 1.03))
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "acquisition_sweep.png", dpi=160)
    print(results.to_string(index=False))
    print(f"Saved {output / 'acquisition_sweep.csv'} and {output / 'acquisition_sweep.png'}")


if __name__ == "__main__":
    main()
