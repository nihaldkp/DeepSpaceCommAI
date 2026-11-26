"""Compare fixed, rule-based, and ML-driven modulation under paired profiles."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.adaptation.simulation import run_adaptive_comparison
from src.ai.dataset import create_simulation_dataset
from src.ai.training import evaluate_channel_models
from src.utils.data_sources import (
    create_simulated_experiment_run,
    persist_simulated_frame,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    dataset = create_simulation_dataset(seed=2028, packets_per_scenario=40)
    persist_simulated_frame(
        dataset,
        category="datasets",
        name="channel-quality-simulation",
        root=root,
        metadata={"seed": 2028, "packets_per_scenario": 40},
    )
    models = evaluate_channel_models(dataset, seed=2029)
    forest = next(item.model for item in models.evaluations if item.name == "Random forest")
    summary, packet_results = run_adaptive_comparison(
        forest, seed=2030, packets_per_snr=80, payload_bits=256
    )
    output = create_simulated_experiment_run(
        "adaptive-comparison",
        root=root,
        metadata={
            "dataset_id": "channel-quality-simulation",
            "dataset_seed": 2028,
            "model_seed": 2029,
            "comparison_seed": 2030,
            "packets_per_snr": 80,
            "payload_bits": 256,
        },
    )
    summary.to_csv(output / "adaptive_strategy_summary.csv", index=False)
    packet_results.to_csv(output / "adaptive_packet_results.csv", index=False)
    per_snr_rows = []
    for (strategy, snr_db), group in packet_results.groupby(
        ["strategy", "snr_es_n0_db"], sort=True
    ):
        per_snr_rows.append(
            {
                "strategy": strategy,
                "snr_es_n0_db": snr_db,
                "ber": float(group["ber"].mean()),
                "per": float(1.0 - group["packet_success"].mean()),
                "throughput_bps": float(
                    group["packet_success"].sum()
                    * 256
                    / group["packet_duration_s"].sum()
                ),
            }
        )
    per_snr = pd.DataFrame(per_snr_rows)
    per_snr.to_csv(output / "adaptive_per_snr.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    summary.plot(
        x="strategy",
        y="throughput_bps",
        kind="bar",
        ax=axes[0],
        legend=False,
        color="tab:blue",
    )
    axes[0].set_ylabel("Delivered payload throughput (bit/s)")
    axes[0].tick_params(axis="x", rotation=25)
    summary.plot(
        x="strategy",
        y="per",
        kind="bar",
        ax=axes[1],
        legend=False,
        color="tab:orange",
    )
    axes[1].set_ylabel("Packet error rate")
    axes[1].tick_params(axis="x", rotation=25)
    figure.tight_layout()
    figure.savefig(output / "adaptive_strategy_comparison.png", dpi=160)
    print(summary.to_string(index=False))
    print(f"Saved paired packet-level outputs and plot under {output}")


if __name__ == "__main__":
    main()
