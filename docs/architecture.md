# Architecture

## End-to-end data path

`src/transmitter/bits.py` produces seeded payloads. `packet.py` adds the known
sync preamble, and `modulation.py` maps the frame to unit-energy BPSK/QPSK.
`src/channel/link_budget.py` calculates received power, thermal-noise power,
SNR, Eb/N0, free-space loss, and one-way Doppler. `noise.py` and `fading.py`
apply stochastic complex-baseband channel impairments.

`src/acquisition/sequences.py` generates the documented m-sequence.
`detector.py` searches sample timing and frequency using normalized
correlation. `src/synchronization/frequency.py` estimates/corrects residual
carrier offset from known symbols. `costas.py` tracks phase and residual
frequency and reports lock state. `src/tracking/kalman.py` smooths frequency
measurements with a two-state frequency/drift model.

`src/receiver/pipeline.py` connects link-derived noise, optional flat fading,
frequency offset, acquisition, frequency correction, preamble phase
resolution, Costas tracking, Kalman tracking, demodulation, and payload
metrics. Acquisition failure is represented explicitly as an unavailable
payload/BER rather than successful recovery.

`src/ai/dataset.py` creates simulator-labelled packet outcomes and a
channel-profile holdout split. `training.py` fits and compares random forest
and histogram gradient boosting, uses separate profile-level probability
calibration, and evaluates on unseen profile groups. `src/adaptation/`
implements fixed, rule-based, and probability-aware policies plus paired
packet-level channel comparisons. `src/simulation/closed_loop.py` feeds
previous receiver telemetry to a controller for the next packet.

## Data source and provenance layer

`src/utils/data_sources.py` owns separate `data/real/` and
`data/simulated/` storage, inventory, schema validation, selection, and
provenance. **AUTO** selects a validated `channel_quality_packet_outcomes`
CSV/JSON table only for the existing AI/ML trainer. Its input columns match
`src/ai/dataset.py::FEATURE_COLUMNS`, plus `profile_id` and the observed
binary `packet_success` label. The adapter requires at least three profile
groups and both classes in fit, calibration, and held-out groups. It
normalizes a derived copy under `data/real/processed/` and leaves the supplied
file untouched. Metadata and provenance are recorded under `data/real/metadata/`.

The receiver, link budget, raw packet simulation, acquisition, BER,
Doppler/PLL/Kalman, and performance comparisons still require simulator
signals/scenarios and therefore remain simulation outputs. In AUTO, adaptive
and delayed-feedback experiments may train their controller from the selected
real ML table, but their channel trials, packet outcomes, and metrics are
simulated and labeled as such. REAL DATA ONLY stops on subsystems without a
compatible real-data adapter. Unsupported/invalid incoming files are reported
and AUTO displays the reason when falling back.

## Experiment and UI layers

`experiments/` contains independent commands for the baseline, acquisition,
Doppler/PLL/Kalman comparison, BER curve, ML evaluation, adaptive strategies,
and integrated closed-loop system. New experiment runs are written into
unique directories under `data/simulated/experiment_results/`; generated
channel datasets are stored under `data/simulated/datasets/`. Existing
`results/` outputs were retained and remain browsable for backward
compatibility. `app.py` provides interactive Streamlit pages, source-mode
controls, provenance indicators, and invokes calculation modules instead of
embedding result values.

## Module boundaries and known simplifications

Stochastic functions receive a `numpy.random.Generator`; experiments own their
seeds. Metrics are independent of plotting/UI. The integrated receiver uses
normalized baseband samples, a finite frequency search, known pilots, and
perfect per-packet equalization when flat fading is enabled. Detailed
assumptions are in [assumptions.md](assumptions.md) and [limitations.md](limitations.md).
