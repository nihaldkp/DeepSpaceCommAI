# AI-Enabled Deep-Space Communication System

A modular ECE major project for a digital deep-space communication link with
packet acquisition, residual Doppler tracking, Kalman filtering,
channel-quality prediction, adaptive modulation, and an interactive Streamlit
dashboard. The link and communication experiments are simulation-only; an
optional user-supplied labeled dataset can be consumed by AI/ML channel-quality
evaluation. No RF hardware or real transmission is used.

## Implemented scope

The project includes:

- Reproducible payloads, configurable preambles, unit-energy BPSK/QPSK, and
  real/complex AWGN.
- Free-space link budget, thermal noise, SNR, Eb/N0, Doppler shift/drift,
  optional packet-level flat Rayleigh fading, and pointing loss.
- m-sequence correlation acquisition with time/frequency search and a
  family-wise false-alarm threshold.
- Pilot-based frequency estimation/correction, BPSK/QPSK Costas loops with
  lock/loss/relock measurements, and a frequency/drift Kalman filter.
- BER/SER/PER/throughput and outage/availability/reliability calculations.
- A channel packet dataset, profile-held-out RF and gradient-boosting models,
  separate profile-level probability calibration, and adaptive comparisons.
- A packet-level integrated receiver, delayed-feedback simulation, Streamlit
  dashboard, reproducible experiments, and scientific/software tests.
- An aerospace-inspired dark dashboard with calculated system-status metrics,
  19 subsystem pages, consistent chart styling, and browsable/downloadable
  experiment outputs.
- Separate real/simulated data management, AUTO/REAL DATA ONLY/SIMULATION
  ONLY selection, file validation, source provenance, and non-overwriting
  processed/result storage.

The project is a simplified educational model, not a mission-ready link.
See [docs/limitations.md](docs/limitations.md) and
[docs/methodology.md](docs/methodology.md).

## Real and simulated data

The application starts in **AUTO** mode. A validated CSV or JSON
channel-quality packet-outcome table in `data/real/incoming/` is preferred for
AI/ML training and profile-held-out evaluation. Other subsystems continue to
use the simulation pipeline and show why real data is not applicable.
**REAL DATA ONLY** refuses to substitute simulated results; **SIMULATION
ONLY** ignores incoming real files. The dashboard's Data Management page
shows inventory, validation, provenance, source mode, and fallbacks.

The current real-data schema is specific to the existing supervised ML
pipeline; it is not raw IQ/telemetry ingestion and does not establish
real-world or mission performance. See [data/README.md](data/README.md) for
required columns, units, JSON/CSV examples, and a copy command. User files
remain untouched. Existing `results/` outputs are retained; new simulation
datasets and experiment outputs are written to `data/simulated/`.

## Setup on Windows

Python 3.12 or newer is required. Validation was performed with Python 3.12.10;
other Python versions have not been certified here. From the project root:

```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

In this workspace, `.venv312` is the tested Python 3.12 environment. The
pre-existing Python 3.15 `.venv` is separate and is not required.

## Run the application and tests

```powershell
.\.venv312\Scripts\python.exe -m streamlit run app.py
.\.venv312\Scripts\python.exe -m pytest -q
```

The dashboard uses a dark navy/cyan theme and offers pages for project
overview, Data Management, architecture, link budget, channel simulation,
acquisition, Doppler/PLL/Kalman tracking, ML, adaptation, BER, throughput,
full-system feedback, experiment artifacts, methodology, assumptions,
limitations, and future scope. ML and adaptive model runs are on demand and
may take tens of seconds.

## Reproduce experiments

Run each command from the project root; each command writes into a unique
simulation-only run directory under `data/simulated/experiment_results/`.
Generated ML data is also stored under `data/simulated/datasets/`; the
baseline experiment writes a compact packet-recovery CSV alongside its console
report.

```powershell
.\.venv312\Scripts\python.exe -m experiments.run_baseline
.\.venv312\Scripts\python.exe -m experiments.run_acquisition
.\.venv312\Scripts\python.exe -m experiments.run_tracking_comparison
.\.venv312\Scripts\python.exe -m experiments.run_tracking_scenarios
.\.venv312\Scripts\python.exe -m experiments.run_ber_sweep
.\.venv312\Scripts\python.exe -m experiments.run_ml_evaluation
.\.venv312\Scripts\python.exe -m experiments.run_adaptive_comparison
.\.venv312\Scripts\python.exe -m experiments.run_full_system
```

Results and commands actually executed are recorded in
[docs/validation.md](docs/validation.md). Configuration defaults are in
[config/simulation_config.yaml](config/simulation_config.yaml).

## Project map

- `src/transmitter/`: bits, packet framing, BPSK/QPSK.
- `src/channel/`: AWGN, Rayleigh fading, and link budget.
- `src/acquisition/`: m-sequences and correlation detector.
- `src/synchronization/`: frequency estimate/correction and Costas loops.
- `src/tracking/`: frequency/drift Kalman filter.
- `src/receiver/`: integrated packet receive path.
- `src/ai/`: simulation dataset, grouped evaluation, and calibrated predictors.
- `src/adaptation/`: fixed/rule/ML policies and paired comparison.
- `src/simulation/`: closed-loop transmitter/receiver feedback.
- `src/metrics/`: communications metrics and BER curves.
- `src/utils/data_sources.py`: real/simulation inventory, validation,
  selection, persistence, and provenance.
- `experiments/`: executable seeded experiments.
- `data/`: user-supplied real data, derived real data, synthetic datasets,
  and simulation-only experiment results; see [data/README.md](data/README.md).
- `tests/`: scientific and software regression tests.
- `docs/`: architecture, equations, methodology, assumptions, validation,
  progress, limitations, and handoff reports.

The order-5, 31-chip preamble is a maximum-length sequence; it is not a
Barker code. See [docs/architecture.md](docs/architecture.md),
[docs/equations.md](docs/equations.md), and
[docs/assumptions.md](docs/assumptions.md).

## Handoff reports

- [Final major-project handoff](docs/final_major_project_handoff.md)
- [ChatGPT study handoff](docs/chatgpt_study_handoff.md)
