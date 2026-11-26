import hashlib
import json

import pandas as pd

from src.ai.dataset import FEATURE_COLUMNS
from src.utils.data_sources import (
    DATASET_TYPE,
    create_simulated_experiment_run,
    data_directories,
    discover_real_datasets,
    persist_real_derived_frame,
    persist_simulated_frame,
    resolve_data_source,
)


def channel_quality_fixture():
    rows = []
    for profile_index, profile in enumerate(("profile-A", "profile-B", "profile-C")):
        for label in (0, 1, 0, 1):
            rows.append(
                {
                    "profile_id": profile,
                    "scenario_id": f"{profile}-scenario",
                    "snr_estimate_db": 6.0 + profile_index,
                    "modulation_order": 1 if label == 0 else 2,
                    "doppler_estimate_hz": 12.0 + profile_index,
                    "drift_estimate_hz_s": 0.1,
                    "tracking_confidence": 0.8,
                    "frequency_residual_estimate_hz": 0.25,
                    "prior_ber": 0.02 if label else 0.1,
                    "prior_packet_success": 0.75,
                    "packet_success": label,
                }
            )
    return pd.DataFrame(rows, columns=["profile_id", "scenario_id", *FEATURE_COLUMNS, "packet_success"])


def incoming_dir(root):
    return data_directories(root)["incoming"]


def test_empty_incoming_selects_simulation_in_auto(tmp_path):
    selection, inventory = resolve_data_source("AUTO", "ai_ml", tmp_path)

    assert selection.source == "SIMULATION DATA"
    assert selection.display_label == "SIMULATION FALLBACK"
    assert "No compatible" in selection.fallback_reason
    assert selection.data is None
    assert inventory.found_count == 0


def test_valid_csv_is_preferred_and_normalized_in_auto(tmp_path):
    source = incoming_dir(tmp_path) / "channel_quality.csv"
    frame = channel_quality_fixture()
    frame.to_csv(source, index=False)
    persist_simulated_frame(
        pd.DataFrame({"synthetic_example": [True]}),
        category="datasets",
        name="available-synthetic-dataset",
        root=tmp_path,
    )
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()

    selection, inventory = resolve_data_source("AUTO", "ai_ml", tmp_path)

    assert inventory.compatible_count == 1
    assert selection.source == "REAL DATA"
    assert selection.display_label == "REAL DATA → PROCESSED"
    assert selection.dataset_filename == source.name
    assert selection.dataset_type == DATASET_TYPE
    assert selection.validation_status == "Valid · schema-normalized"
    assert selection.data is not None
    assert len(selection.data) == len(frame)
    processed = list((tmp_path / "data" / "real" / "processed").glob("*.csv"))
    assert processed
    metadata_files = list((tmp_path / "data" / "real" / "metadata").glob("*.json"))
    assert metadata_files
    assert any(
        json.loads(path.read_text(encoding="utf-8")).get("validation_status")
        for path in metadata_files
    )
    assert hashlib.sha256(source.read_bytes()).hexdigest() == original_hash


def test_valid_json_dataset_and_embedded_provenance_are_supported(tmp_path):
    source = incoming_dir(tmp_path) / "channel_quality.json"
    source.write_text(
        json.dumps(
            {
                "metadata": {
                    "source": "user test campaign",
                    "collected_at": "2026-01-02T03:04:05Z",
                    "units": {"snr_estimate_db": "dB"},
                },
                "records": channel_quality_fixture().to_dict(orient="records"),
            }
        ),
        encoding="utf-8",
    )

    selection, _ = resolve_data_source("AUTO", "ai_ml", tmp_path)

    assert selection.source == "REAL DATA"
    assert "user test campaign" in selection.provenance
    assert "collected 2026-01-02" in selection.provenance
    assert "dB" in selection.provenance
    assert selection.metadata["units"]["snr_estimate_db"] == "dB"


def test_nested_incoming_dataset_is_discovered(tmp_path):
    source = incoming_dir(tmp_path) / "campaign-1" / "channel_quality.csv"
    source.parent.mkdir()
    channel_quality_fixture().to_csv(source, index=False)

    selection, inventory = resolve_data_source("AUTO", "ai_ml", tmp_path)

    assert selection.source == "REAL DATA"
    assert selection.dataset_filename == "campaign-1/channel_quality.csv"
    assert inventory.compatible_count == 1


def test_simulation_only_ignores_compatible_real_input(tmp_path):
    channel_quality_fixture().to_csv(
        incoming_dir(tmp_path) / "channel_quality.csv", index=False
    )

    selection, inventory = resolve_data_source("SIMULATION ONLY", "ai_ml", tmp_path)

    assert selection.source == "SIMULATION DATA"
    assert selection.display_label == "SIMULATION DATA"
    assert selection.data is None
    assert inventory.compatible_count == 1


def test_auto_returns_to_simulation_after_real_dataset_is_removed(tmp_path):
    source = incoming_dir(tmp_path) / "channel_quality.csv"
    channel_quality_fixture().to_csv(source, index=False)

    real_selection, _ = resolve_data_source("AUTO", "ai_ml", tmp_path)
    source.unlink()
    simulation_selection, _ = resolve_data_source("AUTO", "ai_ml", tmp_path)

    assert real_selection.source == "REAL DATA"
    assert simulation_selection.source == "SIMULATION DATA"
    assert simulation_selection.display_label == "SIMULATION FALLBACK"


def test_real_only_reports_missing_dataset_without_fallback(tmp_path):
    selection, _ = resolve_data_source("REAL DATA ONLY", "ai_ml", tmp_path)

    assert selection.source == "UNAVAILABLE"
    assert selection.error is not None
    assert "No compatible" in selection.error
    assert selection.fallback_reason is None


def test_invalid_and_unsupported_files_are_reported_with_auto_fallback(tmp_path):
    incoming = incoming_dir(tmp_path)
    (incoming / "broken.csv").write_text('"unterminated', encoding="utf-8")
    (incoming / "waveform.npz").write_bytes(b"not an npz archive")

    selection, inventory = resolve_data_source("AUTO", "ai_ml", tmp_path)

    assert selection.source == "SIMULATION DATA"
    assert "broken.csv" in selection.fallback_reason
    assert "waveform.npz" in selection.fallback_reason
    assert inventory.invalid_count == 1
    assert inventory.unsupported_count == 1
    records = {record.filename: record for record in inventory.records}
    assert records["broken.csv"].status == "invalid"
    assert records["waveform.npz"].status == "unsupported"
    manifests = list((tmp_path / "data" / "real" / "metadata").glob("*.json"))
    assert len(manifests) == 2
    assert all(
        "validation_status" in json.loads(path.read_text(encoding="utf-8"))
        for path in manifests
    )


def test_real_only_rejects_invalid_dataset_and_unsupported_formats(tmp_path):
    incoming = incoming_dir(tmp_path)
    (incoming / "bad.csv").write_text("wrong,columns\n1,2\n", encoding="utf-8")
    (incoming / "unknown.bin").write_bytes(b"data")

    selection, _ = resolve_data_source("REAL DATA ONLY", "ai_ml", tmp_path)

    assert selection.source == "UNAVAILABLE"
    assert selection.error is not None
    assert "No compatible" in selection.error


def test_non_ml_subsystems_do_not_accept_arbitrary_real_tables(tmp_path):
    channel_quality_fixture().to_csv(
        incoming_dir(tmp_path) / "channel_quality.csv", index=False
    )

    selection, inventory = resolve_data_source("AUTO", "tracking", tmp_path)

    assert selection.source == "SIMULATION DATA"
    assert "No real-data adapter" in selection.fallback_reason
    assert inventory.compatible_count == 1


def test_simulated_and_real_derived_outputs_are_kept_separate(tmp_path):
    source = incoming_dir(tmp_path) / "channel_quality.csv"
    frame = channel_quality_fixture()
    frame.to_csv(source, index=False)
    original_bytes = source.read_bytes()
    selection, _ = resolve_data_source("AUTO", "ai_ml", tmp_path)
    assert selection.data is not None

    simulation_path = persist_simulated_frame(
        pd.DataFrame({"ber": [0.0]}),
        category="experiment_results",
        name="test-result",
        root=tmp_path,
        metadata={"seed": 10},
    )
    real_path = persist_real_derived_frame(
        selection,
        pd.DataFrame({"model": ["test"], "f1": [0.5]}),
        name="test-evaluation",
        root=tmp_path,
    )

    assert simulation_path.is_relative_to(
        tmp_path / "data" / "simulated" / "experiment_results"
    )
    assert real_path.is_relative_to(tmp_path / "data" / "real" / "processed")
    assert not simulation_path.is_relative_to(tmp_path / "data" / "real")
    assert source.read_bytes() == original_bytes
    assert simulation_path.with_suffix(".metadata.json").exists()
    assert real_path.with_suffix(".metadata.json").exists()


def test_experiment_runs_have_unique_simulation_provenance(tmp_path):
    first = create_simulated_experiment_run(
        "unit-test",
        root=tmp_path,
        metadata={"seed": 42, "configuration": {"snr_db": 6}},
    )
    second = create_simulated_experiment_run(
        "unit-test",
        root=tmp_path,
        metadata={"seed": 42, "configuration": {"snr_db": 6}},
    )
    manifest = json.loads((first / "metadata.json").read_text(encoding="utf-8"))

    assert first != second
    assert first.is_relative_to(
        tmp_path / "data" / "simulated" / "experiment_results"
    )
    assert manifest["source"] == "simulation"
    assert manifest["seed"] == 42
    assert manifest["created_at"]
    assert manifest["dataset_id"] == first.name


def test_incompatible_group_labels_are_rejected(tmp_path):
    frame = channel_quality_fixture()
    frame.loc[frame["profile_id"] == "profile-C", "packet_success"] = 1
    frame.to_csv(incoming_dir(tmp_path) / "one-class-test.csv", index=False)

    inventory = discover_real_datasets(incoming_dir(tmp_path))

    assert inventory.invalid_count == 1
    assert "both packet_success classes" in inventory.records[0].reason


def test_duplicate_csv_headers_are_rejected(tmp_path):
    source = incoming_dir(tmp_path) / "duplicate.csv"
    source.write_text("profile_id,profile_id\nprofile-A,profile-B\n", encoding="utf-8")

    inventory = discover_real_datasets(incoming_dir(tmp_path))

    assert inventory.invalid_count == 1
    assert "column names must be unique" in inventory.records[0].reason
