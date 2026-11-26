# FINAL MAJOR PROJECT HANDOFF REPORT FOR CHATGPT

## 1. Project overview

**Title:** AI-Enabled Deep-Space Communication System with Intelligent Signal
Acquisition, Doppler Tracking and Adaptive Transmission.

This is a modular, reproducible Python project whose communication link is an
uncoded digital simulation. It connects a packet transmitter, a simplified
deep-space link/channel, acquisition and residual-frequency synchronization,
tracking, decoding/metrics, ML channel-quality prediction, adaptive
modulation, and delayed packet feedback. A Streamlit application exposes the
calculations and experiments interactively. A separate data manager can
consume an explicitly user-supplied labeled channel-quality table for the
existing AI/ML subsystem; this does not convert the link simulation into
real-world validation.

The project does not use real RF hardware, does not transmit, and is not a
flight-qualified or mission-ready communication design.

## 2. Architecture and data flow

```text
seeded bits and packet/preamble
        ↓
unit-energy BPSK/QPSK
        ↓
link-budget-derived noise + residual Doppler + optional flat Rayleigh fading
        ↓
correlation timing/frequency acquisition
        ↓
pilot frequency estimate and correction
        ↓
known-preamble phase resolution → Costas phase/frequency tracking
        ↓
frequency/drift Kalman estimate → hard demodulation
        ↓
BER / SER / PER / throughput / reliability / outage
        ↓
simulator-labelled packet history → calibrated ML or rule controller
        └──────── delayed feedback selects the next packet modulation
```

The Python implementation is separated by engineering responsibility:

| Area | Key files | Responsibility |
| --- | --- | --- |
| Transmitter | `src/transmitter/bits.py`, `packet.py`, `modulation.py` | Reproducible payloads, framing, preamble, BPSK/QPSK |
| Channel | `src/channel/link_budget.py`, `noise.py`, `fading.py` | SI-unit link budget, AWGN, packet-level flat Rayleigh |
| Acquisition | `src/acquisition/sequences.py`, `detector.py` | Order-5 m-sequence and normalized correlation search |
| Synchronization | `src/synchronization/frequency.py`, `costas.py` | Pilot-based CFO estimate/correction and BPSK/QPSK Costas loops |
| Tracking | `src/tracking/kalman.py` | Two-state frequency/drift Kalman filter |
| Receiver | `src/receiver/pipeline.py` | Integrated packet-receive path |
| Metrics | `src/metrics/communication.py`, `ber_curve.py` | Communication metrics and theoretical/empirical BER |
| ML | `src/ai/dataset.py`, `training.py` | Packet dataset, grouped split, RF/HGB model comparison, calibration |
| Adaptation | `src/adaptation/policies.py`, `simulation.py` | Fixed, rule-based, ML policies and paired experiments |
| Feedback | `src/simulation/closed_loop.py` | Delayed telemetry/adaptation experiment |
| Configuration | `src/utils/config.py`, `config/simulation_config.yaml` | Configuration loading and documented defaults |
| Data manager | `src/utils/data_sources.py` | Real/simulation selection, schema validation, provenance, safe storage |
| Dashboard | `app.py` | Interactive Streamlit views using calculation modules |

Other top-level project areas:

```text
DeepSpaceCommAI/
├── .github/copilot-instructions.md
├── app.py
├── config/simulation_config.yaml
├── data/
│   ├── real/              # incoming user files, processed copies, provenance
│   └── simulated/         # generated datasets and simulation-only results
├── docs/                 # architecture, assumptions, equations, methodology,
│                         # limitations, progress, validation, handoffs
├── experiments/          # seeded runnable experiment entry points
├── models/               # model/output location
├── notebooks/            # reserved for optional exploration
├── requirements.txt
├── results/              # preserved legacy CSV/PNG outputs
├── src/                  # modular simulation implementation
└── tests/                # subsystem, integration, and data-source tests
```

### Real/simulation data policy

The sidebar starts in **AUTO**. CSV or JSON files in `data/real/incoming/`
are checked against the `channel_quality_packet_outcomes` schema described
in [../data/README.md](../data/README.md). That labeled table is currently
consumed only by the AI/ML channel-quality trainer/evaluator. At least three
`profile_id` groups and both binary `packet_success` classes in fit,
calibration, and held-out groups are required. Real inputs are normalized
into `data/real/processed/`; user originals remain untouched. Provenance and
validation manifests are recorded under `data/real/metadata/`.

Adaptive and delayed-feedback simulations may use a model trained on the
selected real dataset in AUTO, but their channels, packet outcomes, and
reported results are simulation data. Link-budget, acquisition, BER,
waveform/receiver, Doppler/PLL/Kalman, and experiment-result pages remain
simulation-only. REAL DATA ONLY blocks a page without a compatible adapter;
SIMULATION ONLY ignores real files. New simulation datasets and experiment
outputs are stored under `data/simulated/`; existing `results/` files are
retained and remain viewable. No external datasets are downloaded. The
automatic-selection path was tested using temporary fixtures, not a
user-supplied or externally validated real dataset.

Experiment entry points are `run_baseline`, `run_acquisition`,
`run_tracking_comparison`, `run_tracking_scenarios`, `run_ber_sweep`,
`run_ml_evaluation`, `run_adaptive_comparison`, and `run_full_system`, all
under `experiments/`.

## 3. Mathematical models implemented

### Modulation and coherent AWGN

Unit-energy BPSK maps a bit as
\[
s_k=1-2b_k.
\]
Gray-coded QPSK maps a bit pair as
\[
s_k=\frac{(1-2b_I)+j(1-2b_Q)}{\sqrt{2}}.
\]
For coherent uncoded BPSK and Gray-coded QPSK in AWGN,
\[
P_b=Q\!\left(\sqrt{2E_b/N_0}\right)
   =\frac12\operatorname{erfc}\!\left(\sqrt{E_b/N_0}\right).
\]
At equal symbol energy and symbol rate, QPSK carries twice the bit rate and
has 3.0103 dB less \(E_b/N_0\) than BPSK.

For complex AWGN, \(E[|n|^2]=P_s10^{-\mathrm{SNR}_{dB}/10}\); independent I
and Q components each receive half the total noise power.

### Link budget and Doppler

For range \(R\), carrier frequency \(f_c\), and speed of light \(c\):
\[
L_{\mathrm{FS,dB}}=20\log_{10}\!\left(\frac{4\pi Rf_c}{c}\right).
\]
Received power includes transmit power, antenna gains, free-space loss,
pointing loss, and other explicit losses:
\[
P_{r,\mathrm{dBW}}=P_{t,\mathrm{dBW}}+G_t+G_r-L_{\mathrm{FS,dB}}
-L_{\mathrm{pointing}}-L_{\mathrm{other}}.
\]
Thermal noise is \(P_n=kT_{\mathrm{sys}}B_n\), giving
\[
\mathrm{SNR}=\frac{P_r}{kT_{\mathrm{sys}}B_n},\qquad
E_b/N_0=\frac{P_r}{kT_{\mathrm{sys}}R_b}.
\]
For positive receding radial velocity and acceleration, the first-order
one-way convention is \(f_D=-f_cv_r/c\) and
\(\dot f_D=-f_ca_r/c\).

### Acquisition, frequency estimation, and tracking

Normalized squared correlation is
\[
\rho^2=\frac{|\sum_n r_ns_n^*|^2}
 {(\sum_n|r_n|^2)(\sum_n|s_n|^2)}.
\]
The detector searches a finite timing/frequency grid. For the known sequence
under independent complex AWGN, the single-cell noise-only statistic follows
\(\mathrm{Beta}(1,N-1)\); a Bonferroni allocation provides a conservative
family-wise false-alarm threshold.

Pilot residual phase is fit by
\[
\phi_n=\phi_0+2\pi f_Dn/f_s+\epsilon_n,\qquad
\hat f_D=(f_s/2\pi)\hat{\mathrm{slope}}.
\]
Correction multiplies by \(\exp(-j2\pi\hat f_Dn/f_s)\).

The Kalman state is \([f,\dot f]^T\), with transition
\[
F=\begin{bmatrix}1&\Delta t\\0&1\end{bmatrix},\quad
z_k=[1\;0]x_k+v_k.
\]
For continuous white-acceleration spectral density \(q_a\),
\[
Q=q_a\begin{bmatrix}\Delta t^3/3&\Delta t^2/2\\
\Delta t^2/2&\Delta t\end{bmatrix}.
\]

### Metrics

BER is erroneous bits divided by transmitted bits; PER is the fraction of
packets with at least one payload-bit error. Delivered payload throughput is
\[
R_{\mathrm{payload}}=
\frac{N_{\mathrm{successful}}L_{\mathrm{payload}}}
{N_{\mathrm{total}}T_{\mathrm{packet}}}.
\]
The project distinguishes packet reliability (success probability) from
availability (one minus its packet-time-weighted simulated outage fraction).

Full derivations and unit conventions are in [equations.md](equations.md).

## 4. Actual measured results

These are outputs of the fixed-seed experiments, not hardcoded dashboard
values. Full commands, counts, and caveats are in [validation.md](validation.md).

### Link and acquisition

- Configured example: FSPL **277.977 dB**, received power **-160.967 dBW**,
  Eb/N0 **23.653 dB**.
- Link-budget-backed packet: acquired, BER **0**, packet success **true**.
- Acquisition probability: **0.050** at -8 dB, **0.542** at -4 dB,
  **0.983** at 0 dB, and **1.000** at 4 dB and above (120 signal trials per
  point).
- Noise-only false-alarm estimate: **0.010** (3/300 trials).
- The preamble is a 31-chip order-5 maximum-length sequence with bipolar
  periodic autocorrelation 31 at zero shift and -1 elsewhere. It is not
  called a Barker sequence.

### BER curve

With 100,000 bits per modulation/Eb/N0 point, measured BPSK/QPSK BER at 0 dB
was **0.07786 / 0.07994**, versus theory **0.07865 / 0.07865**. At 8 dB,
the measured values were **0.00014 / 0.00018**, versus theory **0.000191**.
At 10 and 12 dB, the finite runs observed zero errors; this only means the
sample BER was below the experiment's resolution.

### Frequency tracking

On the seeded changing-acceleration comparison:

| Estimator | RMSE |
| --- | ---: |
| Raw pilot | 0.190940 Hz |
| Costas | 0.191462 Hz |
| Kalman | 0.108165 Hz |

Costas did not outperform the raw measurements in this test. The additional
step/drift stress sweep is in `results/tracking_scenarios.csv`. At 12 dB
constant offset, Costas lock fraction was **0.9897** and RMSE **1.359 Hz**.
At 8 dB across constant, drift, and changing-acceleration cases, lock
fractions were **0.8634**, **0.8986**, and **0.8616**. For a 100 Hz step, mean
post-step recovery was **0.0439 s at 8 dB**; at 12 dB it was **0 s** because
the loop was already locked at the step.

### ML results

The dataset has **10,080 rows** (5,843 failures; 4,237 successes). Estimator
training used 8,960 rows, calibration 560 rows from a separate training
profile, and test 560 rows from one unseen combined
35 Hz-Doppler/0.30 Hz/s-drift/Rayleigh profile.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Random Forest | 0.8446 | 0.8071 | 0.7644 | 0.7852 |
| Histogram Gradient Boosting | 0.8250 | 0.7723 | 0.7500 | 0.7610 |

The RF top feature importances were prior packet success **0.3080**, estimated
SNR **0.2446**, prior BER **0.1680**, and tracking confidence **0.1371**.
Profile/scenario identifiers, true SNR, current target, and current packet
index are excluded from predictors. History features only use earlier
packets. This is one held-out profile from a simulator, not evidence of
mission-domain generalization.

### Adaptive comparison

The paired experiment compared 560 attempts per policy using identical
packet/channel realizations, symbol energy/rate, and delayed-feedback
conditions:

| Strategy | BER | PER | Throughput (bit/s) | Reliability |
| --- | ---: | ---: | ---: | ---: |
| Fixed BPSK | 0.0960 | 0.5893 | 366.35 | 0.4107 |
| Fixed QPSK | 0.1333 | 0.6946 | 542.86 | 0.3054 |
| Rule-based | 0.0986 | 0.6339 | 388.80 | 0.3661 |
| ML-based | 0.1161 | 0.6518 | 461.81 | 0.3482 |

Fixed QPSK had the highest measured throughput; fixed BPSK had the highest
measured reliability. ML exceeded rule-based and fixed BPSK throughput in
this run, but not fixed QPSK throughput, and its reliability was below
rule-based and fixed BPSK. None reached the **0.90** reliability target. No
general ML superiority claim is justified.

### Integrated receiver

The seeded full-system SNR sweep used eight packets per point. BPSK succeeded
0/8 at 0 and 4 dB, 8/8 at 8 and 12 dB. QPSK succeeded 0/8 at 0 and 4 dB,
7/8 at 8 dB, and 8/8 at 12 dB. These low trial counts are demonstrations of
the integrated path, not confidence-grade performance estimates.

## 5. Experiments and reproduction

From the project root on Windows with Python 3.12:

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

Each experiment creates a unique run directory under
`data/simulated/experiment_results/`; generated ML datasets are also retained
under `data/simulated/datasets/`. Repeated runs use the same seeded
calculations without overwriting prior outputs. Legacy artifacts in `results/`
remain unchanged. To start the UI:

```powershell
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Install dependencies with `python -m pip install -r requirements.txt`.
`.venv312` used Python 3.12.10; the pre-existing Python 3.15 `.venv` was
preserved but is not certified by these test results.

## 6. Tests and validation

Final validation executed:

- `python -m pytest -q`: **48 passed in 11.07 s**, including data-source,
  dashboard, and mode-transition regression coverage.
- `python -m compileall -q src tests experiments app.py`: passed.
- `python -m pip check`: no broken requirements.
- Seeded baseline: BPSK/QPSK both recovered all 1,024 bits with BER/SER 0;
  output was saved under `data/simulated/experiment_results/`.
- Data-source checks used temporary CSV/JSON fixtures to verify AUTO,
  simulation-only, strict real-only, invalid/unsupported fallback, file
  immutability, provenance, and separated output storage.
- Streamlit AppTest rendered all 19 routes and exercised acquisition,
  link-budget recalculation, real ML evaluation, source-mode switching,
  removal detection, invalid-file fallback, and strict-mode errors.
- Streamlit health endpoint: HTTP **200**; overview and Link Budget UI
  rendered calculated metrics.

See [validation.md](validation.md) for detailed commands, output values, and
interpretation.

## 7. Scientific audit and limitations

Implemented scientific controls include seeded generators; explicit SI units
and Doppler sign convention; BPSK/QPSK unit energy; complex-noise variance
normalization; m-sequence autocorrelation verification; a family-wise
acquisition threshold; separate equal-Eb/N0 BER and equal-symbol-energy
adaptation comparisons; profile-grouped ML evaluation; isolated probability
calibration; and finite-sample caveats.

Important limitations:

- Normalized complex baseband only: no pulse shaping, matched filter,
  oversampling, timing recovery, channel coding, interleaving, or soft
  decoding.
- No antenna patterns, atmospheric/solar plasma, polarization, detailed
  propagation delay, phase noise, or flight dynamics.
- Flat Rayleigh is packet/block-wise and assumes perfect packet-level
  equalization.
- Acquisition searches a finite grid; reported acquisition time is modeled
  dwell time, not measured CPU latency.
- Pilot CFO estimation assumes known pilots, nearly constant residual offset,
  and phase-unwrapping range.
- Costas lock is a chosen rolling decision-error threshold. It can toggle
  under noise and does not guarantee successful payload decoding.
- Kalman process-noise tuning is trajectory-specific.
- ML testing uses one held-out profile; rows are correlated within simulation
  scenarios and there are no confidence intervals or broad
  distribution-shift calibration guarantees.
- Adaptation results are from a finite seed/profile set; uncoded-AWGN
  rule thresholds and calibrated model probabilities do not ensure reliability
  under fading.

These limitations and future extensions are described in
[limitations.md](limitations.md).

## 8. Remaining work

The data-source layer is implemented and validated for its documented
channel-quality CSV/JSON schema. Future engineering work—not represented as
completed here—
includes channel coding/rate adaptation, timing recovery and pulse shaping,
imperfect fading estimation, time-correlated fading, broader scenario
coverage, calibration diagnostics, confidence intervals, richer spacecraft
trajectory/oscillator models, and external domain review.

## 9. Recommended study topics

1. Complex baseband, constellation energy, coherent BPSK/QPSK decisions.
2. \(E_b/N_0\), \(E_s/N_0\), AWGN normalization, and Monte Carlo uncertainty.
3. Friis/free-space loss, thermal noise \(kTB\), link margin, Doppler sign.
4. PN/m-sequences, autocorrelation, normalized correlation, false alarms.
5. Phase unwrapping, pilot-aided CFO estimation, Costas-loop dynamics and
   lock ambiguity.
6. State-space models, Kalman prediction/update, process-noise tuning, RMSE.
7. BER/SER/PER distinctions, throughput, outage, availability, reliability.
8. Grouped train/test splits, leakage, calibration, confusion matrices,
   class imbalance, and distribution shift.
9. Paired simulation design, equal-energy fairness, seed control, and
   confidence intervals.
10. Software structure, test design, configuration, and reproducible
    experiment pipelines.
