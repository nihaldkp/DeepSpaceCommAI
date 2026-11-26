# Limitations and future work

## Current simplifications

- The project is a normalized complex-baseband simulation, not an RF link,
  flight dynamics model, or hardware demonstration.
- Free-space path loss and \(kTB\) thermal noise are modeled, but not antenna
  patterns, atmospheric/solar plasma effects, polarization, pointing dynamics,
  detailed oscillator phase noise, or time-varying propagation delay.
- Flat Rayleigh fading is packet/block-wise. Equalization assumes a perfect
  per-packet channel estimate; fading-estimation error is not modeled.
- There is no channel coding, interleaving, pulse shaping, matched filtering,
  oversampling, symbol timing recovery, or soft-decision decoding.
- Acquisition assumes a known sample rate and searches a finite frequency grid.
  Its reported time is the observation-buffer duration plus one preamble dwell
  per serial frequency hypothesis, not measured CPU execution time.
- Frequency estimation assumes known pilot symbols, approximately constant
  frequency over a pilot, and residual CFO below its phase-unwrapping limit.
- Costas loop lock is a chosen rolling error threshold and can report loss under
  noise even while hard decisions remain correct. BPSK/QPSK phase ambiguities
  are resolved by the known preamble.
- The Kalman process-noise spectral density is tuned for the documented
  synthetic trajectory; it is not a universal estimator configuration.
- ML labels are simulator packet outcomes. The held-out test contains one
  deliberately unseen combined Doppler/drift/fading profile, not a broad
  mission-domain validation. Dataset rows are correlated within scenarios.
- RF classifier probabilities are calibrated on a separate training-profile
  group but are not guaranteed calibrated under every distribution shift.
- Rule-based thresholds assume uncoded coherent AWGN. The adaptive experiments
  include Rayleigh fading, so the rule may miss the target reliability.
- Adaptation comparisons use a finite seed/profile set and do not establish
  statistical superiority. ML results may be worse than fixed modulation.
- The dashboard is interactive but runs experiments locally; the ML and
  adaptive runs can take tens of seconds on a desktop.

## Future work

Add coding/rate adaptation, timing recovery and pulse shaping, realistic
time-correlated fading and imperfect channel estimation, richer spacecraft
trajectory/oscillator models, more held-out profiles and confidence intervals,
probability-calibration diagnostics, and hardware-independent mission
parameter validation.
