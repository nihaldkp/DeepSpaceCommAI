# Data management and real-data input

This project keeps user-supplied data separate from simulation data:

```text
data/
├── simulated/
│   ├── generated/          # Generated packet-level/dashboard outputs
│   ├── datasets/           # Reusable, synthetic datasets
│   └── experiment_results/ # Simulation-only tables, plots, and manifests
└── real/
    ├── incoming/           # Copy user files here; originals are read-only
    ├── processed/          # Validated/normalized copies and derived real-data metrics
    └── metadata/           # Reserved for user/project data provenance metadata
```

## Currently supported real dataset

The only real-data adapter currently implemented is for the **AI/ML channel
quality evaluation**. It accepts a labeled, tabular packet-outcome dataset as
CSV (`.csv`) or JSON (`.json`). These formats are suitable for the existing
`src/ai/training.py` interface; this does not imply support for arbitrary RF,
telemetry, waveform, or mission datasets.

Required columns:

| Column | Meaning and units |
| --- | --- |
| `profile_id` | Non-empty channel/profile group ID used to prevent profile leakage. |
| `snr_estimate_db` | Estimated signal-to-noise ratio, dB. |
| `modulation_order` | `1` for BPSK or `2` for QPSK. |
| `doppler_estimate_hz` | Estimated Doppler offset, Hz. |
| `drift_estimate_hz_s` | Estimated frequency drift, Hz/s. |
| `tracking_confidence` | Dimensionless value in `[0, 1]`. |
| `frequency_residual_estimate_hz` | Non-negative residual frequency magnitude, Hz. |
| `prior_ber` | BER history available before the labeled packet, in `[0, 1]`. |
| `prior_packet_success` | Prior success fraction available before the labeled packet, in `[0, 1]`. |
| `packet_success` | Observed outcome for the current packet, exactly `0` or `1`. |

`scenario_id` and other descriptive columns are optional and are not model
features. The eight feature names and order match
`src/ai/dataset.py::FEATURE_COLUMNS`. History values must be computed from
earlier packets only. Provide at least three distinct `profile_id` groups:
the existing evaluator reserves separate groups for model fitting,
probability calibration, and held-out testing. Each of those partitions must
contain both outcome classes.

CSV files use a header row. JSON may be either an array of row objects:

```json
[
  {
    "profile_id": "profile-A",
    "snr_estimate_db": 8.0,
    "modulation_order": 1,
    "doppler_estimate_hz": 12.0,
    "drift_estimate_hz_s": 0.1,
    "tracking_confidence": 0.9,
    "frequency_residual_estimate_hz": 0.2,
    "prior_ber": 0.01,
    "prior_packet_success": 0.98,
    "packet_success": 1
  }
]
```

or an object with a `records` array and optional descriptive `metadata`:

```json
{
  "metadata": {
    "source": "my measurement campaign",
    "collected_at": "2026-01-02T03:04:05Z",
    "units": {"snr_estimate_db": "dB"}
  },
  "records": [
    {
      "profile_id": "profile-A",
      "snr_estimate_db": 8.0,
      "modulation_order": 1,
      "doppler_estimate_hz": 12.0,
      "drift_estimate_hz_s": 0.1,
      "tracking_confidence": 0.9,
      "frequency_residual_estimate_hz": 0.2,
      "prior_ber": 0.01,
      "prior_packet_success": 0.98,
      "packet_success": 1
    }
  ]
}
```

The examples above show the record shape only; an evaluable file must contain
enough `profile_id` groups and labeled records to pass the grouped-split
requirements.

For CSV, an optional sidecar named `dataset.csv.metadata.json` can hold
descriptive fields such as `source`, `description`, `collected_at`, and
`units`. This information is provenance only; it is not interpreted as
evidence that the data is flight-qualified or representative.

## Add a dataset

Copy your own file into the incoming directory, for example:

```powershell
Copy-Item "C:\Users\you\Documents\channel_quality.csv" `
  ".\data\real\incoming\channel_quality.csv"
```

Then refresh/rerun the Streamlit app. Select **AUTO** (the startup default).
For AI/ML Evaluation the application will select the newest compatible file;
the original stays in `incoming/`, while a normalized copy and provenance
record are written under `real/processed/`. The Data Management page shows
the selected file, data type, validation, source metadata, timestamps, and
discovery results. You can also select **SIMULATION ONLY** or **REAL DATA
ONLY** in the sidebar.

## Validation and fallback

The manager checks file size (maximum 100 MiB), parseability, unique column
names, required fields, numeric/finite values, modulation values, probability
ranges, binary labels, profile grouping, and the presence of both labels in
fit/calibration/test profile groups. A file that fails validation is reported
as invalid; unknown extensions are reported as unsupported. In **AUTO**, an
invalid, unsupported, or subsystem-incompatible file produces a visible
reason and the existing simulator is used. **REAL DATA ONLY** reports an
error and does not substitute simulation. **SIMULATION ONLY** does not select
real files.

Real input is currently consumed only by AI/ML channel-model training and
profile-held-out evaluation. Adaptive and closed-loop experiments can use an
ML model trained from that real table in **AUTO**, but their packet outcomes
are still simulated and are saved/labeled as simulation results. Link budget,
waveform/packet reception, acquisition, BER sweeps, Doppler/PLL/Kalman
experiments, and experiment-result plots remain simulation-only. No raw IQ
or arbitrary telemetry format is interpreted by the current application.

Real-derived files and generated simulation files are kept in separate
directories. Files already in the legacy project `results/` folder are
preserved and remain browsable; new experiment runs are written to
`simulated/experiment_results/`. Nothing downloads external data or writes
to/overwrites a supplied source file.
