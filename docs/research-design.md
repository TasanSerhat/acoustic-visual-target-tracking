# Research Design

This document is the source of truth for the project's research questions,
experimental strategies, calibration and evaluation separation, metrics, and
research claims. Technical design v1.2 remains the source of truth for system
and hardware architecture.

## Research Focus

The research focus is whether calibrated, per-observation acoustic direction of
arrival (DOA) uncertainty can usefully determine the visual search extent of a
physical active camera.

The project does not claim that acoustic-to-camera cueing or audio-visual UAV
tracking is novel. It also makes no first-ever claim. The intended contribution
is the design and evaluation of an uncertainty-adaptive search policy against
clearly defined fixed and vision-only alternatives.

The relationship to the closest reviewed work is summarized in
[the literature review](literature.md).

## Research Questions

1. How does acoustic-cued fixed-width search compare with vision-only systematic
   search for visual target acquisition?
2. Can acoustic diagnostics be calibrated into useful per-observation DOA
   uncertainty estimates on data that were not used to fit the mapping?
3. Does uncertainty-adaptive acoustic-cued search improve the acquisition
   success, time, or camera-motion trade-off compared with a development-selected
   fixed-width acoustic search?

Performance under different recording conditions may be reported as secondary
analysis. These conditions must be measured or deliberately controlled rather
than inferred.

## Experimental Strategies

All three strategies use the same eligible physical search region, visual
detector, target-acquisition rule, pan-tilt limits, and trial timeout unless a
documented experimental reason requires otherwise.

Each attempted acquisition is a trial. Strategies should be compared under
matched or blocked target and recording conditions, with execution order
randomized or counterbalanced where practical. Exclusion rules must be fixed
before held-out evaluation, and excluded-trial counts and reasons must be
reported.

### A — Vision-only systematic search

The camera follows a predefined systematic search pattern without an acoustic
direction cue.

### B — Acoustic-cued fixed-width search

The acoustic DOA sets the search-sector center. One global half-width is used
for every observation. Candidate widths and the selection criterion must be
declared before selecting the width on development data. The selected width is
then frozen before the held-out UAV evaluation.

The earlier ±15° setting is an engineering simulation value, not the final
research baseline.

### C — Acoustic-cued uncertainty-adaptive search

The acoustic DOA sets the search-sector center. The sector half-width is chosen
per observation from a frozen, empirically calibrated DOA uncertainty mapping.
Any additional margin, bounds, fallback, or invalid-cue rule is part of the
policy and must also be selected on development data and frozen before final
evaluation.

The earlier `uncertainty + 3°` expression is an initial engineering idea. It is
not a validated or frozen research formula.

## Calibration and Evaluation Separation

Development and calibration data may be used to:

- fit and validate the acoustic quality-to-uncertainty mapping;
- select the one global width for strategy B;
- select margins, bounds, validity thresholds, and fallback behavior;
- debug the implementation and finalize the analysis procedure.

An estimate of calibration quality from the development pool must use
observations that did not fit the evaluated mapping, through a held-out
calibration subset or a predeclared resampling procedure. This internal check
does not replace the untouched final evaluation set.

Held-out final UAV evaluation data must not be used for any of those decisions.
Before final evaluation, record and freeze at least:

- the uncertainty mapping and its inputs;
- the fixed width for strategy B;
- the complete A, B, and C search policies;
- cue-validity and target-acquisition rules;
- timeouts, limits, model versions, and relevant configuration;
- the planned trial-level metrics and statistical comparisons.

M4 may implement the interfaces, data collection, and calibration workflow. It
must not invent a real quality-to-uncertainty mapping. Supplied or simulated
uncertainty values may be used for software validation only when they are
clearly labelled as assumptions and are not reported as calibration results.

## Quantities and Metrics

### Acoustic quantities

- **Raw DOA error:** the circular angular difference between estimated and
  ground-truth source direction.
- **Predicted uncertainty:** the frozen mapping's per-observation error bound or
  interval, with its intended coverage level stated.
- **Calibration coverage:** the fraction of observations whose raw DOA error is
  contained by the predicted uncertainty interval.
- **Calibration sharpness:** the distribution of predicted interval widths;
  coverage should not be achieved merely by making every interval very wide.
- **Sector miss:** whether the ground-truth direction falls outside the initial
  physical camera search sector.

Raw DOA error and sector miss are distinct. A DOA estimate can have non-zero
error while its search sector still contains the target, and sector width can
change the miss result without changing the DOA error.

### Active-search outcomes

- target-acquisition success and failure counts;
- acquisition time;
- timeout count;
- cumulative pan-tilt motion or another recorded camera-effort measure;
- initial search-sector width and sector-miss rate;
- fallback or invalid-cue outcome, where applicable.

All attempted trials remain visible in the analysis. Failed and timed-out trials
must not disappear from averages. Success-only timing summaries must be labelled
as conditional, and success/failure rates must be reported alongside them. Any
timeout scoring or censored-time treatment must be specified before examining
the held-out evaluation results.

## Interpretation and Claims

Strategy C should be judged against the frozen strategy B, not against an
arbitrary fixed width chosen after evaluation. A negative or null C-versus-B
result is scientifically valid and must be reported. It may show that the
calibration, the adaptive policy, or observation conditions do not provide a
useful advantage.

Claims must be limited to the tested hardware, data, conditions, and metrics.
Synthetic and simulated validation establishes software behavior only. It is
not evidence of real UMA-8 accuracy, real servo behavior, or UAV acquisition
performance.
