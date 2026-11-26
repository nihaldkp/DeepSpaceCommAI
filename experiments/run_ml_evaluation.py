"""Generate channel data, train two classifiers, and evaluate unseen profiles."""

from pathlib import Path

import pandas as pd

from src.ai.dataset import FEATURE_COLUMNS, create_simulation_dataset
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
    comparison = evaluate_channel_models(dataset, seed=2029)
    output = create_simulated_experiment_run(
        "ml-evaluation",
        root=root,
        metadata={
            "dataset_id": "channel-quality-simulation",
            "dataset_seed": 2028,
            "model_seed": 2029,
            "train_profiles": list(comparison.split.train_profiles),
            "test_profiles": list(comparison.split.test_profiles),
        },
    )
    dataset.to_csv(output / "channel_dataset.csv", index=False)
    dataset.loc[:, [*FEATURE_COLUMNS, "packet_success"]].corr().to_csv(
        output / "ml_feature_correlation.csv"
    )
    pd.DataFrame(
        [
            {"packet_success": label, "count": int(count)}
            for label, count in dataset["packet_success"].value_counts().sort_index().items()
        ]
    ).to_csv(output / "ml_class_distribution.csv", index=False)
    rows = []
    for evaluation in comparison.evaluations:
        rows.append({"model": evaluation.name, **evaluation.metrics})
        pd.DataFrame(
            evaluation.confusion,
            index=["actual_failure", "actual_success"],
            columns=["predicted_failure", "predicted_success"],
        ).to_csv(output / f"confusion_{evaluation.name.lower().replace(' ', '_')}.csv")
        if evaluation.feature_importance is not None:
            evaluation.feature_importance.to_csv(
                output / "ml_feature_importance.csv", index=False
            )
    pd.DataFrame(rows).to_csv(output / "ml_model_comparison.csv", index=False)
    split_summary = pd.DataFrame(
        {
            "split": ["train", "test"],
            "rows": [len(comparison.split.train), len(comparison.split.test)],
            "profile_count": [
                len(comparison.split.train_profiles),
                len(comparison.split.test_profiles),
            ],
        }
    )
    split_summary.to_csv(output / "ml_split_summary.csv", index=False)
    print(f"Generated {len(dataset)} packet records.")
    print("Feature columns:", ", ".join(FEATURE_COLUMNS))
    print("Class distribution:")
    print(dataset["packet_success"].value_counts(normalize=True).sort_index().to_string())
    print("Held-out profiles:", comparison.split.test_profiles)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved dataset and evaluation tables to {output}")


if __name__ == "__main__":
    main()
