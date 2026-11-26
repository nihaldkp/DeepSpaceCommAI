# Project progress

## Milestone 0 — Foundation: complete

- Inspected the workspace and available Python interpreters.
- Created the modular source, tests, experiments, config, results, and docs
  structure.
- Created `.venv312` with Python 3.12.10 while preserving the pre-existing
  Python 3.15 `.venv`.
- Installed the declared dependencies and verified imports, compilation, and
  dependency consistency.

## Milestone 1 — Digital communication baseline: complete

- Reproducible payloads, packet framing, known preamble, unit-energy BPSK and
  Gray-coded QPSK, and real/complex AWGN.
- BER, SER, PER, delivered throughput, and spectral-efficiency metrics.
- Seeded noise-free experiment recovers all 1,024 BPSK and QPSK payload bits.

## Milestone 2 — Deep-space channel: complete

- SI-unit free-space link budget, pointing/other losses, thermal noise, SNR,
  Eb/N0, one-way Doppler shift, and drift.
- Optional packet/block-level flat Rayleigh fading.
- Configured example: FSPL 277.977 dB, received power -160.967 dBW, and
  Eb/N0 23.653 dB.

## Milestone 3 — Signal acquisition: complete

- Order-5, 31-chip maximum-length sequence; normalized correlation over
  captured-buffer timing and a finite frequency grid.
- Family-wise false-alarm threshold from a single-cell complex-noise null
  distribution with Bonferroni allocation.
- Seeded sweep measured detection probabilities 0.050 at -8 dB, 0.542 at
  -4 dB, 0.983 at 0 dB, and 1.000 at 4 dB and above; measured false-alarm
  probability was 0.010 (3/300 noise-only trials).

## Milestone 4 — Doppler and tracking: complete

- Pilot-based frequency estimation/correction; BPSK/QPSK Costas loops with
  phase, frequency, lock, loss, and reacquisition metrics.
- Tested constant offset, linear drift, changing acceleration, and a 100 Hz
  frequency step across 0, 4, 8, and 12 dB.
- Lock behavior is SNR-dependent; see the tracking stress results and caveats
  in [validation.md](validation.md).

## Milestone 5 — Kalman filter: complete

- Two-state [frequency, drift] Kalman model with continuous white-acceleration
  process covariance.
- On the seeded changing-acceleration pilot trajectory, frequency RMSE was
  0.190940 Hz for raw pilot measurements, 0.191462 Hz for Costas, and
  0.108165 Hz for Kalman. The Costas estimate did not improve RMSE over raw
  measurements in this experiment.

## Milestone 6 — AI/ML: complete

- Generated 10,080 packet records with prior-packet-only history features.
- Grouped test split holds out the unseen
  `doppler=35 Hz, drift=0.30 Hz/s, Rayleigh` profile; probability calibration
  uses a separate training-profile group.
- Compared Random Forest and Histogram Gradient Boosting using accuracy,
  precision, recall, F1, confusion matrices, class balance, feature
  importance, and feature correlations. Results are in
  [validation.md](validation.md).

## Milestone 7 — Adaptive communication: complete

- Paired fixed-BPSK, fixed-QPSK, rule-based, and ML-based comparisons use
  identical channel/packet conditions and equal symbol energy/rate. QPSK
  therefore has 3.0103 dB lower Eb/N0 than BPSK at equal symbol energy.
- Finite-run results do not show ML as universally superior. Fixed QPSK had
  the highest aggregate throughput; fixed BPSK had the highest reliability
  among the tested strategies. Detailed metrics are in
  [validation.md](validation.md).

## Milestone 8 — Full-system integration: complete

- Integrated link-derived noise, optional fading, acquisition, frequency
  correction, phase ambiguity resolution, Costas/Kalman tracking, demodulation,
  and packet metrics.
- Added delayed packet-telemetry feedback into rule-based/ML adaptation.
- Executed seeded end-to-end SNR cases and a configured link-budget-backed
  packet; detailed outcomes are recorded in [validation.md](validation.md).

## Milestone 9 — Dashboard: complete

- Streamlit dashboard provides calculated subsystem, experiment, ML,
  adaptation, tracking, link-budget, and limitation views.
- Streamlit health endpoint returned HTTP 200; overview and Link Budget views
  rendered calculated metrics.

## Milestone 10 — Validation: complete

- Original simulation suite: 30 tests passed; the current suite has 48 tests
  including data-source and dashboard regression coverage.
- Python compilation and `pip check` passed.
- Reproducible experiment scripts generated their original CSV/PNG results
  under `results/`; new runs use `data/simulated/`. Exact commands and measured
  outcomes are recorded in [validation.md](validation.md).

## Milestone 11 — Handoff and documentation: complete

- Architecture, equations, assumptions, methodology, limitations, progress,
  validation, and changelog are documented.
- Final project and study handoffs: [final_major_project_handoff.md](final_major_project_handoff.md)
  and [chatgpt_study_handoff.md](chatgpt_study_handoff.md).

## Milestone 12 — Real/simulation data management: complete

- Created separate `data/real/` and `data/simulated/` folders for incoming
  user files, processed derivatives/provenance, generated data, reusable
  datasets, and experiment results. Existing `results/` outputs were retained.
- Added AUTO, REAL DATA ONLY, and SIMULATION ONLY modes with CSV/JSON
  validation for the exact existing channel-quality ML schema. Real files are
  consumed by AI/ML evaluation; other subsystem calculations remain
  simulation-only and show the reason.
- Adaptive/feedback experiments can use an AUTO-selected real-trained model,
  while their output is explicitly simulation data. New experiment runs have
  separate manifests and non-overwriting paths under `data/simulated/`.
- Added Data Management dashboard page, per-page source/provenance indicators,
  real-input schema documentation, and temporary-fixture tests.
- Validation: 48 tests, Python compilation, `pip check`, and seeded baseline
  output passed under the documented Python 3.12.10 environment. No external
  or user-provided real data was used.
