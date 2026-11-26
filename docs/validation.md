# Validation record

This record reports commands actually executed in `.venv312` (Python 3.12.10,
NumPy 2.5.5, pytest 9.2.0). All experiment scripts use fixed default seeds.
Numbers are simulation measurements, not flight or hardware results.

## Software and environment checks

| Executed command/check | Actual result |
| --- | --- |
| `python -m experiments.run_baseline` | BPSK and QPSK each recovered all 1,024 payload bits; BER = 0 and SER = 0. |
| `python -m pytest -q` | 48 passed in 11.07 s, including data-source, dashboard, and mode-transition coverage. |
| `python -m compileall -q src tests experiments app.py` | Passed. |
| `python -m pip check` | No broken requirements found. |
| Complex AWGN, target SNR 10 dB, 200,000 unit-power symbols, seed 12 | Measured noise power 0.1000770; target 0.1. |
| Streamlit `/_stcore/health` | HTTP 200; redesigned overview and Link Budget page rendered calculated values. |
| Dashboard `AppTest` | All 19 navigation routes rendered without exceptions; link-budget input recalculated FSPL; acquisition and real-data ML evaluation controls rendered outputs; AUTO/REAL/SIMULATION selection, removal detection, invalid-file fallback, and strict-mode errors were checked. |
| Link Budget control | Changing range from 2.25e11 m to 4.50e11 m recalculated FSPL from 277.98 dB to 284.00 dB. |

Commands above are run from the project root using
`.\.venv312\Scripts\python.exe` in PowerShell. For example:
`.\.venv312\Scripts\python.exe -m pytest -q`.

## Real/simulation data-source validation

The expanded test suite uses isolated temporary data roots and small generated
fixtures only; no external or personal real dataset was downloaded or read.
Verified behaviors:

- Empty incoming folder in AUTO selects **SIMULATION FALLBACK**.
- Valid CSV and JSON channel-quality datasets select **REAL DATA → PROCESSED**
  for AI/ML in AUTO; a real compatible dataset takes priority even when a
  synthetic dataset is present.
- Removing the input is detected on the next rerun and returns AI/ML to
  simulation. SIMULATION ONLY ignores a valid incoming dataset.
- REAL DATA ONLY reports an unavailable/invalid real-data error without
  simulation substitution.
- Corrupt/invalid CSV and unsupported NPZ/BIN extensions are inventoried with
  clear reasons and AUTO safely falls back.
- A non-ML subsystem does not accept a generic ML feature table.
- Source bytes remain unchanged; normalized real copies/evaluation metrics
  stay under `data/real/processed/`, while generated data/results stay under
  `data/simulated/`.
- Manifests include dataset IDs, UTC timestamps, source labels, checksums,
  configuration/provenance, and validation status. Existing `results/`
  artifacts were not moved or overwritten.

The dashboard tests render all 19 routes. They exercise acquisition, link
budget updates, real-table ML evaluation, source-mode switching, detection
after file removal, invalid-file warning display, and the REAL DATA ONLY
error. Additional simulation controls continue to render and existing
simulation algorithms are unchanged.

The seeded baseline was rerun:

| Modulation | Payload recovered | BER | SER |
| --- | ---: | ---: | ---: |
| BPSK | 1,024 bits | 0 | 0 |
| QPSK | 1,024 bits | 0 | 0 |

Its CSV and manifest were saved in a unique directory under
`data/simulated/experiment_results/` without replacing legacy `results/`
outputs.

The initial direct invocation `python experiments\run_baseline.py` failed
because Python put the `experiments` directory, rather than the project root,
on the import path. The supported package invocation
`python -m experiments.run_baseline` was then executed successfully; no
production workaround for direct-script mode was added.

## Link budget and packet integration

The configured example link budget measured:

| Quantity | Value |
| --- | ---: |
| Free-space path loss | 277.977 dB |
| Received power | -160.967 dBW |
| Eb/N0 | 23.653 dB |

A packet passed through the integrated receiver using the configured link
budget and measured noise: acquisition succeeded, BER was 0, and packet
recovery succeeded. This is a deterministic simulated packet, not an estimate
of field performance.

The seeded full-system sweep used 8 packets per modulation/SNR point:

| Modulation | Eb/N0 | Acquisition | Successful packets |
| --- | ---: | ---: | ---: |
| BPSK | 0 dB | 8/8 | 0/8 |
| BPSK | 4 dB | 8/8 | 0/8 |
| BPSK | 8 dB | 8/8 | 8/8 |
| BPSK | 12 dB | 8/8 | 8/8 |
| QPSK | 0 dB | 5/8 | 0/8 |
| QPSK | 4 dB | 8/8 | 0/8 |
| QPSK | 8 dB | 8/8 | 7/8 |
| QPSK | 12 dB | 8/8 | 8/8 |

These small packet counts are illustrative, not statistically precise
performance estimates. QPSK's lower success at equal Eb/N0 is expected to
reflect its reduced Eb/N0 at equal symbol energy; the separate modulation
fairness experiment uses equal symbol energy/rate conditions.

## Acquisition

`experiments.run_acquisition` used 120 signal trials per SNR and 300
noise-only trials. Measured detection probability was 0.050 at -8 dB, 0.542
at -4 dB, 0.983 at 0 dB, and 1.000 at 4, 8, and 12 dB. The measured
noise-only false-alarm probability was 0.010 (3/300). Frequency-estimation
RMSE declined from 8.203 Hz at -8 dB to 0.829 Hz at 12 dB. These estimates
are specific to the tested sequence, search grid, and trial counts.

The 31-chip preamble is an order-5 maximum-length sequence, not a Barker
sequence. The configured acquisition-time figure is a modeled dwell-time
calculation, not measured execution latency.

## Tracking and Kalman

For the seeded changing-acceleration comparison:

| Estimator | Frequency RMSE |
| --- | ---: |
| Raw pilot measurement | 0.190940 Hz |
| Costas loop | 0.191462 Hz |
| Kalman filter | 0.108165 Hz |

The Costas loop did not improve frequency RMSE over raw measurements in this
case; Kalman did. This single configured trajectory does not establish a
general ranking.

The separate Costas stress experiment ran 8 trials for each scenario/SNR.
At 12 dB in the constant-offset scenario, lock fraction was 0.9897, mean
frequency RMSE 1.359 Hz, and mean lock time 0.0310 s. At 8 dB, constant,
linear-drift, and changing-acceleration lock fractions were 0.8634, 0.8986,
and 0.8616; average loss-of-lock event counts were 47.25, 37.75, and 44.00
per trial. Fractional event counts are means over 8 trials. The rolling
decision-directed lock criterion can toggle under noise; a reported lock
state is not equivalent to error-free payload recovery.

For a 100 Hz frequency step, mean post-step recovery was 0.0439 s at 8 dB
(lock fraction 0.8341) and 0 s at 12 dB (the loop was already locked at the
step). At 4 dB, lock fraction was 0.0166 and mean post-step recovery was
0.612 s. RMSE across a step includes transient samples and should not be
interpreted as steady-state error.

## BER curve

`experiments.run_ber_sweep` evaluated 100,000 bits per modulation/Eb/N0
point with complex-baseband AWGN. At 0 dB, measured BER was 0.07786 for BPSK
and 0.07994 for QPSK, versus coherent-AWGN theory 0.07865 for both. At 8 dB,
measured BERs were 0.00014 and 0.00018 versus theory 0.000191. At 10 and
12 dB, the finite runs observed zero errors; this means BER below the
experiment's resolution, not a true zero error probability.

## ML evaluation

The seeded dataset contains 10,080 packet rows: 5,843 failures (57.97%) and
4,237 successes (42.03%). The test set contains 560 packets from the held-out
`doppler=35 Hz, drift=0.30 Hz/s, Rayleigh` profile. Estimator fitting used
8,960 rows and probability calibration used 560 rows from a different
training-profile group.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0.8446 | 0.8071 | 0.7644 | 0.7852 |
| Histogram Gradient Boosting | 0.8250 | 0.7723 | 0.7500 | 0.7610 |

The held-out confusion matrices (actual rows; predicted columns ordered
failure, success) were Random Forest `[[314, 38], [49, 159]]` and Histogram
Gradient Boosting `[[306, 46], [52, 156]]`. The Random Forest's leading
feature importances were prior packet success 0.3080, estimated SNR 0.2446,
prior BER 0.1680, and tracking confidence 0.1371. These scores describe
simulator-generated packets and one held-out profile only; they do not
establish broad channel generalization.

## Adaptive strategy comparison

The paired run compared 560 packet attempts per policy using identical
packet/channel realizations, equal average symbol energy and symbol rate, and
delayed feedback. QPSK therefore had 3.0103 dB less Eb/N0 than BPSK while
carrying twice the bits per symbol.

| Strategy | BER | PER | Throughput (bit/s) | Outage | Availability | Reliability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed BPSK | 0.0960 | 0.5893 | 366.35 | 0.6446 | 0.3554 | 0.4107 |
| Fixed QPSK | 0.1333 | 0.6946 | 542.86 | 0.6446 | 0.3554 | 0.3054 |
| Rule-based | 0.0986 | 0.6339 | 388.80 | 0.7326 | 0.2674 | 0.3661 |
| ML-based | 0.1161 | 0.6518 | 461.81 | 0.6965 | 0.3035 | 0.3482 |

Fixed QPSK had the highest measured throughput; fixed BPSK had the highest
measured packet reliability. ML outperformed rule-based and fixed BPSK in
throughput in this run, but not fixed QPSK, and its reliability was lower
than rule-based and fixed BPSK. No strategy met a 0.90 reliability target.
These are finite seeded results, not evidence that ML is generally better or
worse. Outage is packet-time-weighted and uses effective SNR after fading;
availability is one minus that outage, while reliability is packet success
probability.

## Generated result files

Experiment commands are listed in [README.md](../README.md). Their measured
tables and plots are retained in `results/`, including:

- `acquisition_sweep.csv` / `.png`
- `tracking_scenarios.csv` / `.png`
- `doppler_tracking.csv` / `.png`
- `ber_sweep.csv` / `.png`
- `channel_dataset.csv`, `ml_model_comparison.csv`,
  `ml_feature_importance.csv`, `ml_feature_correlation.csv`, class balance,
  split summary, and confusion matrices
- `adaptive_strategy_summary.csv`, `adaptive_per_snr.csv`,
  `adaptive_packet_results.csv`, and comparison plot
- `full_system_packet_results.csv` and `closed_loop_feedback.csv`

The Python 3.12 environment used for these checks is `.venv312`; the
pre-existing Python 3.15 `.venv` was preserved and is not certified by these
results.
