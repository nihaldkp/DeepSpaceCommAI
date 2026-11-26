# Assumptions

- The project is a normalized complex-baseband simulation only; no RF hardware,
  pulse-shaped waveform, or real transmission is present.
- BPSK/QPSK have unit symbol energy, coherent hard decisions, and ideal symbol
  timing. A known preamble resolves the carrier-phase ambiguity.
- The link budget uses free-space Friis loss, isotropic thermal noise
  temperature, and explicit pointing/other losses. All range/frequency/power/
  temperature/bandwidth/rate inputs use SI units.
- Positive radial velocity means increasing range (receding), so the adopted
  one-way Doppler sign is negative for a receding spacecraft.
- The link-budget Eb/N0 sets complex AWGN for normalized baseband. Real AWGN
  helper inputs use real sample variance; complex baseband noise splits total
  noise power equally between I/Q.
- The m-sequence uses order 5 and polynomial \(x^5+x^2+1\); no Barker-code
  property is claimed.
- Acquisition assumes a finite configured frequency grid and a captured
  sample buffer. Its false-alarm threshold uses a conservative Bonferroni
  allocation over searched cells.
- Pilot-based CFO estimates assume residual CFO below the phase-unwrapping
  ambiguity and nearly constant frequency over the pilot.
- The Costas detector lock flag is a rolling RMS error threshold, not a
  hardware lock indication. BPSK/QPSK have their inherent phase ambiguities.
- The Kalman filter uses state [frequency in Hz, drift in Hz/s] and a
  continuous white acceleration model. Its process noise is tuned for the
  supplied synthetic trajectory.
- Flat Rayleigh fading is packet/block-wise. The integrated receiver and
  adaptive experiments assume a perfect packet-level channel estimate for
  equalization.
- ML labels are simulator packet outcomes. One combined high-Doppler,
  high-drift, Rayleigh profile is held out. A separate training-profile
  group calibrates probabilities. These results do not establish mission-domain
  generalization.
- Adaptive tests hold symbol energy/rate and per-packet channel realizations
  constant. QPSK therefore trades 3.0103 dB of Eb/N0 for twice the payload rate.
- Rule thresholds use uncoded AWGN analysis; Rayleigh fading and limited
  channel profiles can prevent the requested reliability target from being
  met. Model probabilities can also be miscalibrated after distribution shift.
