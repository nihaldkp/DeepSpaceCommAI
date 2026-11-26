"""Safe discovery, validation, selection, and provenance for project datasets."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.ai.dataset import FEATURE_COLUMNS

DataMode = Literal["AUTO", "REAL DATA ONLY", "SIMULATION ONLY"]
MODES: tuple[DataMode, ...] = ("AUTO", "REAL DATA ONLY", "SIMULATION ONLY")
SUPPORTED_EXTENSIONS = {".csv", ".json"}
MAX_REAL_FILE_BYTES = 100 * 1024 * 1024
DATASET_TYPE = "channel_quality_packet_outcomes"
SUPPORTED_REAL_SUBSYSTEMS = {
    "ai_ml": "Channel-quality supervised evaluation",
}
LABEL_COLUMNS = {"profile_id", "packet_success"}
NUMERIC_COLUMNS = set(FEATURE_COLUMNS) | {"packet_success"}
PROBABILITY_COLUMNS = {
    "tracking_confidence",
    "prior_ber",
    "prior_packet_success",
}


class DatasetValidationError(ValueError):
    """Raised when a user-provided dataset cannot safely enter a subsystem."""


@dataclass(frozen=True)
class DatasetRecord:
    filename: str
    format: str
    status: str
    compatible_subsystems: tuple[str, ...]
    validation_status: str
    reason: str
    size_bytes: int
    modified_at: str
    sha256: str | None
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DataInventory:
    records: tuple[DatasetRecord, ...]

    @property
    def found_count(self) -> int:
        return len(self.records)

    @property
    def compatible_count(self) -> int:
        return sum(record.status == "compatible" for record in self.records)

    @property
    def invalid_count(self) -> int:
        return sum(record.status == "invalid" for record in self.records)

    @property
    def unsupported_count(self) -> int:
        return sum(record.status == "unsupported" for record in self.records)

    def compatible_for(self, subsystem: str) -> tuple[DatasetRecord, ...]:
        return tuple(
            record
            for record in self.records
            if subsystem in record.compatible_subsystems
        )


@dataclass(frozen=True)
class DataSelection:
    mode: DataMode
    subsystem: str
    source: str
    display_label: str
    dataset_filename: str | None
    dataset_type: str
    validation_status: str
    provenance: str
    fallback_reason: str | None
    error: str | None
    dataset_id: str | None
    data: pd.DataFrame | None = field(default=None, repr=False, compare=False)
    metadata: dict[str, object] = field(default_factory=dict)


def data_directories(root: Path) -> dict[str, Path]:
    """Return and create the documented real/simulated data tree."""
    data_root = root / "data"
    directories = {
        "simulated": data_root / "simulated",
        "generated": data_root / "simulated" / "generated",
        "datasets": data_root / "simulated" / "datasets",
        "experiment_results": data_root / "simulated" / "experiment_results",
        "real": data_root / "real",
        "incoming": data_root / "real" / "incoming",
        "processed": data_root / "real" / "processed",
        "metadata": data_root / "real" / "metadata",
    }
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories


def _read_metadata(path: Path, embedded: object = None) -> dict[str, object]:
    sidecar = path.with_name(f"{path.name}.metadata.json")
    metadata: dict[str, object] = {}
    if embedded is not None:
        if not isinstance(embedded, dict):
            raise DatasetValidationError("embedded metadata must be a JSON object")
        metadata.update(embedded)
    if sidecar.exists():
        try:
            sidecar_data = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as error:
            raise DatasetValidationError(
                f"metadata sidecar is unreadable: {error}"
            ) from error
        if not isinstance(sidecar_data, dict):
            raise DatasetValidationError("metadata sidecar must contain a JSON object")
        metadata.update(sidecar_data)
    return metadata


def _read_records(path: Path) -> tuple[pd.DataFrame, dict[str, object]]:
    try:
        if path.suffix.lower() == ".csv":
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                header = next(csv.reader(stream), None)
            if not header:
                raise DatasetValidationError("CSV has no header row")
            if len(header) != len(set(header)):
                raise DatasetValidationError("CSV column names must be unique")
            frame = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
            metadata = _read_metadata(path)
        elif path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                records = payload
                embedded = None
            elif isinstance(payload, dict):
                records = payload.get("records")
                embedded = payload.get("metadata")
            else:
                raise DatasetValidationError(
                    "JSON must be a records array or an object containing records"
                )
            if not isinstance(records, list) or not all(
                isinstance(row, dict) for row in records
            ):
                raise DatasetValidationError(
                    "JSON records must be an array of objects"
                )
            frame = pd.DataFrame.from_records(records)
            metadata = _read_metadata(path, embedded)
        else:
            raise DatasetValidationError("unsupported file extension")
    except DatasetValidationError:
        raise
    except (
        OSError,
        UnicodeError,
        ValueError,
        TypeError,
        pd.errors.ParserError,
        json.JSONDecodeError,
    ) as error:
        raise DatasetValidationError(f"could not parse dataset: {error}") from error
    return frame, metadata


def _validate_channel_quality_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = set(FEATURE_COLUMNS) | LABEL_COLUMNS
    if frame.empty:
        raise DatasetValidationError("dataset contains no records")
    if frame.columns.duplicated().any():
        raise DatasetValidationError("column names must be unique")
    missing = sorted(required - set(frame.columns))
    if missing:
        raise DatasetValidationError(
            "missing required columns: " + ", ".join(missing)
        )

    normalized = frame.copy()
    if normalized["profile_id"].isna().any():
        raise DatasetValidationError("profile_id must be present for every record")
    normalized["profile_id"] = normalized["profile_id"].astype(str).str.strip()
    if normalized["profile_id"].eq("").any():
        raise DatasetValidationError("profile_id must not be empty")
    for column in NUMERIC_COLUMNS:
        try:
            normalized[column] = pd.to_numeric(
                normalized[column], errors="raise"
            )
        except (TypeError, ValueError) as error:
            raise DatasetValidationError(
                f"column {column!r} must contain numeric values"
            ) from error
        if not np.isfinite(normalized[column].to_numpy(dtype=float)).all():
            raise DatasetValidationError(
                f"column {column!r} contains missing or non-finite values"
            )

    if not normalized["modulation_order"].isin((1, 2)).all():
        raise DatasetValidationError("modulation_order values must be 1 (BPSK) or 2 (QPSK)")
    for column in PROBABILITY_COLUMNS | {"packet_success"}:
        if not normalized[column].between(0.0, 1.0).all():
            raise DatasetValidationError(f"{column} values must be between 0 and 1")
    if not normalized["packet_success"].isin((0, 1)).all():
        raise DatasetValidationError("packet_success labels must be binary 0 or 1")
    if (normalized["frequency_residual_estimate_hz"] < 0).any():
        raise DatasetValidationError(
            "frequency_residual_estimate_hz must be non-negative"
        )

    profiles = sorted(normalized["profile_id"].unique())
    if len(profiles) < 3:
        raise DatasetValidationError(
            "at least three distinct profile_id groups are required for "
            "fit/calibration/held-out evaluation"
        )
    held_out = profiles[-1]
    training_profiles = [profile for profile in profiles if profile != held_out]
    calibration = training_profiles[-1]
    fit_profiles = training_profiles[:-1]
    for role, role_profiles in (
        ("fit", fit_profiles),
        ("calibration", [calibration]),
        ("held-out test", [held_out]),
    ):
        labels = normalized.loc[
            normalized["profile_id"].isin(role_profiles), "packet_success"
        ]
        if set(labels.unique()) != {0, 1}:
            raise DatasetValidationError(
                f"{role} profile group(s) must contain both packet_success classes"
            )
    return normalized


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def discover_real_datasets(incoming: Path) -> DataInventory:
    """Inventory files in incoming recursively without modifying user files."""
    incoming.mkdir(parents=True, exist_ok=True)
    records: list[DatasetRecord] = []
    paths = sorted(
        incoming.rglob("*"),
        key=lambda item: item.relative_to(incoming).as_posix().lower(),
    )
    for path in paths:
        filename = path.relative_to(incoming).as_posix()
        if path.is_symlink():
            records.append(
                DatasetRecord(
                    filename,
                    path.suffix.lower().lstrip(".") or "unknown",
                    "unsupported",
                    (),
                    "Not validated",
                    "Symbolic links are not followed; copy the dataset into incoming.",
                    0,
                    "unknown",
                    None,
                )
            )
            continue
        if (
            not path.is_file()
            or path.name == ".gitkeep"
            or path.name.lower().endswith(".metadata.json")
        ):
            continue
        try:
            stat = path.stat()
            modified_at = datetime.fromtimestamp(
                stat.st_mtime, timezone.utc
            ).isoformat()
        except OSError as error:
            records.append(
                DatasetRecord(
                    filename, path.suffix.lower().lstrip(".") or "unknown",
                    "invalid", (), "Unreadable", str(error), 0, "unknown", None,
                )
            )
            continue
        metadata: dict[str, object] = {}
        metadata_error: str | None = None
        try:
            metadata = _read_metadata(path)
        except DatasetValidationError as error:
            metadata_error = str(error)
        extension = path.suffix.lower()
        format_name = extension.lstrip(".") or "unknown"
        if extension not in SUPPORTED_EXTENSIONS:
            reason = (
                f"Unsupported file type {extension or '(no extension)'}; "
                f"supported types are {', '.join(sorted(SUPPORTED_EXTENSIONS))}."
            )
            if metadata_error:
                reason += f" Metadata: {metadata_error}"
            records.append(
                DatasetRecord(
                    filename, format_name, "unsupported", (), "Not validated",
                    reason, stat.st_size, modified_at, None,
                    {
                        **metadata,
                        "source": metadata.get(
                            "source", "User-supplied incoming dataset"
                        ),
                    },
                )
            )
            continue
        if stat.st_size > MAX_REAL_FILE_BYTES:
            reason = (
                f"File exceeds the {MAX_REAL_FILE_BYTES // (1024 * 1024)} MiB "
                "validation limit."
            )
            if metadata_error:
                reason += f" Metadata: {metadata_error}"
            records.append(
                DatasetRecord(
                    filename, format_name, "invalid", (), "Rejected",
                    reason, stat.st_size, modified_at, None,
                    {
                        **metadata,
                        "source": metadata.get(
                            "source", "User-supplied incoming dataset"
                        ),
                    },
                )
            )
            continue
        try:
            frame, metadata = _read_records(path)
            normalized = _validate_channel_quality_frame(frame)
            file_hash = _sha256_file(path)
            source = str(metadata.get("source", "User-supplied incoming dataset"))
            reason = (
                f"{len(normalized):,} records; {normalized['profile_id'].nunique()} "
                "profiles; schema and grouped labels valid."
            )
            records.append(
                DatasetRecord(
                    filename, format_name, "compatible", ("ai_ml",), "Valid",
                    reason, stat.st_size, modified_at, file_hash,
                    {
                        **metadata,
                        "source": source,
                        "record_count": len(normalized),
                        "profile_count": int(normalized["profile_id"].nunique()),
                        "columns": list(normalized.columns),
                        "dataset_type": DATASET_TYPE,
                    },
                )
            )
        except (DatasetValidationError, OSError) as error:
            records.append(
                DatasetRecord(
                    filename, format_name, "invalid", (), "Invalid",
                    (
                        f"{error}; metadata sidecar: {metadata_error}"
                        if metadata_error
                        else str(error)
                    ),
                    stat.st_size, modified_at, None,
                    {
                        **metadata,
                        "source": metadata.get(
                            "source", "User-supplied incoming dataset"
                        ),
                    },
                )
            )
    inventory = DataInventory(tuple(records))
    for record in inventory.records:
        _persist_inventory_metadata(record, incoming)
    return inventory


def _provenance(record: DatasetRecord) -> str:
    details = [
        str(record.metadata.get("source", "User-supplied incoming dataset")),
        f"modified {record.modified_at}",
    ]
    if record.metadata.get("collected_at"):
        details.append(f"collected {record.metadata['collected_at']}")
    if record.sha256:
        details.append(f"SHA-256 {record.sha256}")
    description = record.metadata.get("description")
    if description:
        details.append(str(description))
    units = record.metadata.get("units")
    if units:
        details.append(f"units {json.dumps(units, sort_keys=True, default=str)}")
    return " · ".join(details)


def _fallback_reason(inventory: DataInventory, subsystem: str) -> str:
    if subsystem not in SUPPORTED_REAL_SUBSYSTEMS:
        return (
            f"No real-data adapter is implemented for {subsystem}; this subsystem "
            "requires the existing simulator."
        )
    compatible = inventory.compatible_for(subsystem)
    if compatible:
        return ""
    issues = [
        f"{record.filename}: {record.reason}"
        for record in inventory.records
        if record.status in {"invalid", "unsupported"}
    ]
    if issues:
        return "No compatible real dataset was found. " + " ".join(issues)
    return (
        f"No compatible {SUPPORTED_REAL_SUBSYSTEMS[subsystem]} dataset was found "
        "in data/real/incoming."
    )


def resolve_data_source(
    mode: DataMode,
    subsystem: str,
    root: Path,
) -> tuple[DataSelection, DataInventory]:
    """Choose real data only for a registered, validated adapter."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    directories = data_directories(root)
    inventory = discover_real_datasets(directories["incoming"])
    compatible = sorted(
        inventory.compatible_for(subsystem),
        key=lambda record: (record.modified_at, record.filename.lower()),
        reverse=True,
    )
    if mode == "SIMULATION ONLY":
        return (
            DataSelection(
                mode, subsystem, "SIMULATION DATA", "SIMULATION DATA", None,
                DATASET_TYPE if subsystem == "ai_ml" else "simulation output",
                "Real datasets ignored by mode selection",
                "Existing seeded simulator pipeline",
                "SIMULATION ONLY mode is active; real files were not selected.",
                None, None,
            ),
            inventory,
        )
    if compatible and subsystem in SUPPORTED_REAL_SUBSYSTEMS:
        record = compatible[0]
        try:
            frame, embedded_metadata = _read_records(
                directories["incoming"] / record.filename
            )
            normalized = _validate_channel_quality_frame(frame)
            current_hash = _sha256_file(directories["incoming"] / record.filename)
            if record.sha256 and current_hash != record.sha256:
                raise DatasetValidationError(
                    "file changed after inventory validation; rerun the dashboard"
                )
        except (DatasetValidationError, OSError) as error:
            # A file may change between inventory and load; re-resolve on next rerun.
            message = f"{record.filename} changed or became unreadable: {error}"
            if mode == "REAL DATA ONLY":
                return (
                    DataSelection(
                        mode, subsystem, "UNAVAILABLE",
                        "REAL DATA ONLY · UNAVAILABLE", record.filename,
                        DATASET_TYPE, "Invalid", _provenance(record), None,
                        message, None,
                    ),
                    inventory,
                )
            return (
                DataSelection(
                    mode, subsystem, "SIMULATION DATA", "SIMULATION FALLBACK",
                    None, DATASET_TYPE, "Invalid", "Existing seeded simulator pipeline",
                    message, None, None,
                ),
                inventory,
            )
        dataset_id = record.sha256 or hashlib.sha256(
            record.filename.encode("utf-8")
        ).hexdigest()
        metadata = {**record.metadata, **embedded_metadata}
        selection = DataSelection(
            mode,
            subsystem,
            "REAL DATA",
            "REAL DATA → PROCESSED",
            record.filename,
            DATASET_TYPE,
            "Valid · schema-normalized",
            _provenance(record),
            None,
            None,
            dataset_id,
            normalized,
            metadata,
        )
        persist_processed_real_dataset(selection, root)
        return selection, inventory

    reason = _fallback_reason(inventory, subsystem)
    if mode == "REAL DATA ONLY":
        selection = DataSelection(
            mode, subsystem, "UNAVAILABLE", "REAL DATA ONLY · UNAVAILABLE",
            None, DATASET_TYPE if subsystem == "ai_ml" else "not supported",
            "No compatible dataset", "No real data processed", None, reason, None,
        )
        return selection, inventory
    return (
        DataSelection(
            mode,
            subsystem,
            "SIMULATION DATA",
            "SIMULATION FALLBACK",
            None,
            DATASET_TYPE if subsystem == "ai_ml" else "simulation output",
            "No compatible real dataset",
            "Existing seeded simulator pipeline",
            reason,
            None,
            None,
        ),
        inventory,
    )


def _atomic_write(path: Path, content: bytes) -> bool:
    """Create a file once; return False rather than replacing an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as stream:
            stream.write(content)
        return True
    except FileExistsError:
        return False


def _persist_inventory_metadata(record: DatasetRecord, incoming: Path) -> None:
    identity_source = (
        record.sha256
        or f"{record.filename}|{record.size_bytes}|{record.modified_at}|{record.status}"
    )
    identity = hashlib.sha256(identity_source.encode("utf-8")).hexdigest()[:16]
    manifest = {
        "dataset_id": f"real-inventory-{identity}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_type": "user-supplied real-data file",
        "source_file": record.filename,
        "format": record.format,
        "size_bytes": record.size_bytes,
        "modified_at": record.modified_at,
        "validation_status": record.validation_status,
        "validation_reason": record.reason,
        "compatible_subsystems": list(record.compatible_subsystems),
        "sha256": record.sha256,
        "source_metadata": record.metadata,
    }
    metadata_path = (
        incoming.parent / "metadata" / f"inventory-{identity}.metadata.json"
    )
    _atomic_write(
        metadata_path,
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str).encode(
            "utf-8"
        ),
    )


def persist_processed_real_dataset(selection: DataSelection, root: Path) -> Path | None:
    """Write a normalized derivative, leaving the user-supplied source untouched."""
    if selection.source != "REAL DATA" or selection.data is None:
        return None
    processed_dir = data_directories(root)["processed"]
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", Path(selection.dataset_filename or "dataset").stem)
    processed_path = processed_dir / f"{stem}-{(selection.dataset_id or 'unknown')[:12]}.csv"
    csv_bytes = selection.data.to_csv(index=False).encode("utf-8")
    metadata = {
        "dataset_id": selection.dataset_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "real",
        "source_filename": selection.dataset_filename,
        "source_provenance": selection.provenance,
        "source_metadata": selection.metadata,
        "dataset_type": DATASET_TYPE,
        "processing": "Schema validation and numeric normalization for ML evaluation",
        "validation_status": selection.validation_status,
        "record_count": len(selection.data),
    }
    _atomic_write(processed_path, csv_bytes)
    _atomic_write(
        processed_path.with_suffix(".metadata.json"),
        json.dumps(metadata, indent=2, ensure_ascii=False).encode("utf-8"),
    )
    metadata_path = (
        data_directories(root)["metadata"]
        / f"{selection.dataset_id or 'unknown'}.metadata.json"
    )
    _atomic_write(
        metadata_path,
        json.dumps(metadata, indent=2, ensure_ascii=False).encode("utf-8"),
    )
    return processed_path


def persist_real_derived_frame(
    selection: DataSelection,
    frame: pd.DataFrame,
    *,
    name: str,
    root: Path,
    metadata: dict[str, object] | None = None,
) -> Path:
    """Keep metrics derived from real input under real/processed with provenance."""
    processed_dir = data_directories(root)["processed"]
    clean_name = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-").lower()
    csv_bytes = frame.to_csv(index=False).encode("utf-8")
    digest = hashlib.sha256(csv_bytes).hexdigest()
    output = processed_dir / (
        f"{clean_name}-{(selection.dataset_id or 'unknown')[:10]}-{digest[:10]}.csv"
    )
    manifest = {
        **(metadata or {}),
        "dataset_id": output.stem,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "real",
        "source_filename": selection.dataset_filename,
        "source_dataset_id": selection.dataset_id,
        "source_provenance": selection.provenance,
        "source_metadata": selection.metadata,
        "dataset_type": name,
        "record_count": len(frame),
        "columns": list(frame.columns),
        "sha256": digest,
    }
    if not output.exists():
        _atomic_write(output, csv_bytes)
        _atomic_write(
            output.with_suffix(".metadata.json"),
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str).encode(
                "utf-8"
            ),
        )
        _atomic_write(
            data_directories(root)["metadata"]
            / f"{output.stem}.metadata.json",
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str).encode(
                "utf-8"
            ),
        )
    return output


def persist_simulated_frame(
    frame: pd.DataFrame,
    *,
    category: Literal["generated", "datasets", "experiment_results"],
    name: str,
    root: Path,
    metadata: dict[str, object] | None = None,
) -> Path:
    """Persist a simulation artifact without overwriting existing files."""
    directories = data_directories(root)
    directory = directories[category]
    clean_name = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-").lower()
    csv_bytes = frame.to_csv(index=False).encode("utf-8")
    configuration = metadata or {}
    identity = hashlib.sha256(
        csv_bytes
        + json.dumps(
            configuration, sort_keys=True, default=str, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    dataset_id = f"{clean_name}-{identity[:16]}"
    output = directory / f"{dataset_id}.csv"
    manifest = {
        **configuration,
        "dataset_id": dataset_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "simulation",
        "dataset_type": name,
        "record_count": len(frame),
        "columns": list(frame.columns),
        "sha256": hashlib.sha256(csv_bytes).hexdigest(),
    }
    if not output.exists():
        _atomic_write(output, csv_bytes)
        _atomic_write(
            output.with_suffix(".metadata.json"),
            json.dumps(manifest, indent=2, ensure_ascii=False, default=str).encode(
                "utf-8"
            ),
        )
    return output


def create_simulated_experiment_run(
    name: str,
    *,
    root: Path,
    metadata: dict[str, object] | None = None,
) -> Path:
    """Create a unique simulation-only experiment folder with provenance."""
    directory = data_directories(root)["experiment_results"]
    clean_name = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-").lower()
    dataset_id = f"{clean_name}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{uuid.uuid4().hex[:8]}"
    run_dir = directory / clean_name / dataset_id
    run_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        **(metadata or {}),
        "dataset_id": dataset_id,
        "experiment": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": "simulation",
    }
    _atomic_write(
        run_dir / "metadata.json",
        json.dumps(manifest, indent=2, ensure_ascii=False, default=str).encode(
            "utf-8"
        ),
    )
    return run_dir
