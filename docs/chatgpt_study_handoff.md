# CHATGPT STUDY HANDOFF

## What this project does

This repository is an academic digital deep-space communication project. Its
communication link is simulation-only. It implements a BPSK/QPSK packet link,
link budget and noisy channel,
correlation acquisition, residual-Doppler correction, Costas/Kalman tracking,
packet metrics, profile-held-out ML channel prediction, adaptive modulation,
and a Streamlit dashboard. It does not transmit RF or represent a
mission-qualified system. A user-supplied CSV/JSON table can train/evaluate
the existing channel-quality ML models, but is not raw waveform ingestion or
proof of real-world link performance.

Start with [README.md](../README.md) for setup and
[final_major_project_handoff.md](final_major_project_handoff.md) for the
complete architecture, equations, measured results, tests, and limitations.

## Study in implementation order

1. **Digital link:** `src/transmitter/modulation.py`,
   `src/transmitter/packet.py`, `src/channel/noise.py`, and
   `src/metrics/communication.py`. Derive BPSK/QPSK decisions and compare
   noise-free results with the BER curve.
2. **Link budget:** `src/channel/link_budget.py` and
   `docs/equations.md`. Work through dB/W conversions, Friis loss, \(kTB\),
   \(E_b/N_0\), and the Doppler sign convention.
3. **Acquisition:** `src/acquisition/sequences.py` and `detector.py`.
   Explain the m-sequence autocorrelation, normalized correlation, searched
   cells, threshold, detection probability, and false alarms.
4. **Synchronization/tracking:** `src/synchronization/frequency.py`,
   `costas.py`, and `src/tracking/kalman.py`. Derive phase-slope CFO
   estimation, loop lock definition, state transition, and covariance.
5. **Receiver integration:** `src/receiver/pipeline.py`. Trace one packet
   from link-derived noise through acquisition, correction, tracking, and
   payload metrics.
6. **ML:** `src/ai/dataset.py` and `training.py`. Audit current vs prior
   features, grouped split, separate calibration profile, confusion matrices,
   and unseen-profile limitations.
7. **Data provenance:** `src/utils/data_sources.py` and
   [../data/README.md](../data/README.md). Understand AUTO selection, the
   `profile_id`/binary-label schema, the separate fit/calibration/test groups,
   immutable real inputs, and why only AI/ML accepts real data today.
8. **Adaptation:** `src/adaptation/` and `src/simulation/closed_loop.py`.
   Explain why equal symbol energy/rate gives QPSK 3.0103 dB less \(E_b/N_0\),
   and compare reliability and throughput without claiming ML superiority.
   If AUTO selects a real training table, the policy model uses it but
   adaptive packet outcomes remain simulation data.

## Measured anchors to use while studying

- Configured example: FSPL 277.977 dB, received power -160.967 dBW,
  \(E_b/N_0=23.653\) dB.
- At 0 dB AWGN, measured BPSK/QPSK BER: 0.07786/0.07994; theoretical:
  0.07865 for both.
- Frequency RMSE: raw pilot 0.190940 Hz, Costas 0.191462 Hz, Kalman
  0.108165 Hz on one seeded trajectory. Costas did not beat raw measurements
  in that test.
- ML held-out Random Forest: accuracy 0.8446, precision 0.8071, recall
  0.7644, F1 0.7852, on one unseen channel profile.
- Adaptive aggregate throughput: fixed BPSK 366.35, fixed QPSK 542.86,
  rule-based 388.80, ML-based 461.81 bit/s. Reliability was 0.4107, 0.3054,
  0.3661, and 0.3482 respectively. No strategy achieved the 0.90 target.

These are finite seeded simulator measurements, not guaranteed field
performance. Consult [validation.md](validation.md) for experiment sizes and
interpretation; consult [limitations.md](limitations.md) before making
engineering claims.

## Run and reproduce

From the project root on Windows, with dependencies installed in `.venv312`:

```powershell
.\.venv312\Scripts\python.exe -m pytest -q
.\.venv312\Scripts\python.exe -m experiments.run_ber_sweep
.\.venv312\Scripts\python.exe -m experiments.run_tracking_comparison
.\.venv312\Scripts\python.exe -m experiments.run_ml_evaluation
.\.venv312\Scripts\python.exe -m experiments.run_adaptive_comparison
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Final validation recorded 48 passing tests, successful Python compilation,
and a clean `pip check` under Python 3.12.10. Existing evidence remains in
`results/`; new simulation output is stored separately under
`data/simulated/`. No external or user-provided real dataset was available
during validation; the data adapter was checked with temporary fixtures.

## Suggested tutoring prompts

- “Trace one BPSK packet through the actual receiver code and explain every
  transformation and unit.”
- “Derive the link budget from the configured YAML values and show each dB
  conversion.”
- “Use the acquisition CSV to explain detection probability versus false
  alarms and the limits of these trial counts.”
- “Compare the raw, Costas, and Kalman estimates using the saved CSV; explain
  why Costas did not improve RMSE here.”
- “Audit the ML split for leakage and explain what the held-out-profile result
  does and does not establish.”
- “Explain the adaptive table and why the highest-throughput strategy is not
  the most reliable.”
- “Help me extend one subsystem, first proposing tests and a scientifically
  defensible model.”
