# Changelog

## Automatic real/simulation data management

- Added `data/real/{incoming,processed,metadata}` and
  `data/simulated/{generated,datasets,experiment_results}` with separate
  provenance and storage policies.
- Added CSV/JSON validation for the existing profile-held-out channel-quality
  ML schema, AUTO/REAL DATA ONLY/SIMULATION ONLY selection, file inventory,
  visible fallback/error reasons, and immutable input handling.
- Integrated selected real datasets into AI/ML training/evaluation. Adaptive
  and feedback outcomes remain simulation results, even when their ML policy
  was trained from the selected real dataset. Other subsystems are explicitly
  simulation-only.
- Added a dashboard Data Management page and source/provenance indicators to
  every page; generated new experiment runs under unique simulation-only
  directories while preserving legacy `results/`.
- Added focused data-source and dashboard regression tests and documented
  schema, units, validation, provenance, scope, and practical file placement
  in [data/README.md](../data/README.md).

## Project completion

- Added a consistent dark aerospace dashboard theme, a calculated project
  overview, labelled Plotly charts, focused result previews/downloads, and
  full-document methodology/assumptions/limitations pages.
- Added Streamlit route/control regression coverage for all dashboard pages.
- Completed the modular simulation from digital-link baseline through link
  budget, acquisition, Costas/Kalman tracking, profile-held-out ML, adaptive
  comparison, integrated receiver/feedback, and Streamlit dashboard.
- Added seeded experiments and saved actual CSV/PNG outputs under `results/`;
  current runs use separate directories under `data/simulated/`.
- Corrected complex-baseband BER noise normalization and compared modulation
  strategies at equal symbol energy/rate; QPSK's resulting Eb/N0 tradeoff is
  documented.
- Calibrated ML probabilities on a training-profile group separate from
  estimator fitting and the held-out test profile.
- Added final project and study handoff reports. Recorded scientific
  limitations and actual validation evidence in
  [validation.md](validation.md).

## Initial baseline

- Established the modular project foundation and Python 3.12 environment.
- Implemented reproducible bit generation, packet framing, BPSK/QPSK, AWGN,
  communication metrics, baseline experiment, and focused tests.
