"""Compare raw frequency measurements with PLL and Kalman tracking."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.channel.noise import add_awgn
from src.synchronization.costas import track_bpsk_costas
from src.synchronization.frequency import (
    apply_frequency_offset,
    estimate_frequency_offset_hz,
)
from src.tracking.kalman import track_frequency_kalman
from src.utils.data_sources import create_simulated_experiment_run


def run_comparison(seed: int = 2027, snr_db: float = 12.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    symbol_rate_hz = 1000.0
    block_symbols = 64
    block_count = 120
    total_symbols = block_symbols * block_count
    index = np.arange(total_symbols)
    time_s = index / symbol_rate_hz
    truth = 12.0 + 0.8 * time_s + 0.12 * time_s**2
    phase = 0.35 + 2.0 * np.pi * np.cumsum(truth) / symbol_rate_hz
    bits = rng.integers(0, 2, total_symbols, dtype=np.uint8)
    reference = (1.0 - 2.0 * bits).astype(np.complex128)
    clean = reference * np.exp(1j * phase)
    received = add_awgn(clean, snr_db, rng)

    raw_estimates = []
    block_times = []
    for block in range(block_count):
        start = block * block_symbols
        stop = start + block_symbols
        raw_estimates.append(
            estimate_frequency_offset_hz(
                received[start:stop], reference[start:stop], symbol_rate_hz
            )
        )
        block_times.append(float(np.mean(time_s[start:stop])))
    raw = np.asarray(raw_estimates)
    kalman = track_frequency_kalman(
        raw,
        sample_interval_s=block_symbols / symbol_rate_hz,
        measurement_noise_std_hz=0.2,
        process_noise_spectral_density_hz2_s3=0.09,
    )

    corrected = np.empty_like(received)
    coarse_per_symbol = np.repeat(raw, block_symbols)
    corrected[:] = received * np.exp(
        -2j * np.pi * np.cumsum(coarse_per_symbol) / symbol_rate_hz
    )
    pll = track_bpsk_costas(
        corrected,
        symbol_rate_hz=symbol_rate_hz,
        loop_bandwidth_hz=5.0,
        lock_window_symbols=64,
    )
    pll_residual = np.asarray(
        [
            np.mean(pll.frequency_hz[i * block_symbols : (i + 1) * block_symbols])
            for i in range(block_count)
        ]
    )
    rows = pd.DataFrame(
        {
            "time_s": block_times,
            "ground_truth_hz": [
                float(np.mean(truth[i * block_symbols : (i + 1) * block_symbols]))
                for i in range(block_count)
            ],
            "raw_measurement_hz": raw,
            "kalman_hz": kalman.frequency_hz,
            "pll_hz": raw + pll_residual,
            "pll_locked_fraction": [
                float(np.mean(pll.locked[i * block_symbols : (i + 1) * block_symbols]))
                for i in range(block_count)
            ],
        }
    )
    return rows


def main() -> None:
    results = run_comparison()
    output = create_simulated_experiment_run(
        "doppler-tracking-comparison",
        root=Path(__file__).resolve().parents[1],
        metadata={"seed": 2027, "snr_db": 12.0},
    )
    results.to_csv(output / "doppler_tracking.csv", index=False)
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.plot(results["time_s"], results["ground_truth_hz"], label="Ground truth", linewidth=2)
    axis.plot(results["time_s"], results["raw_measurement_hz"], ".", alpha=0.5, label="Raw pilot estimate")
    axis.plot(results["time_s"], results["pll_hz"], label="Costas PLL")
    axis.plot(results["time_s"], results["kalman_hz"], label="Kalman filter")
    axis.set(xlabel="Time (s)", ylabel="Frequency offset (Hz)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "doppler_tracking.png", dpi=160)
    for column in ("raw_measurement_hz", "pll_hz", "kalman_hz"):
        rmse = np.sqrt(np.mean((results[column] - results["ground_truth_hz"]) ** 2))
        print(f"{column} RMSE: {rmse:.6f} Hz")
    print(f"Saved {output / 'doppler_tracking.csv'} and {output / 'doppler_tracking.png'}")


if __name__ == "__main__":
    main()
