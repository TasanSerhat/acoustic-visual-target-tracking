# Research Design (Technical Design v1.4.3 & TÜBİTAK 2209-A)

This document defines the project's research questions, hypotheses, Mode A/B
experimental methodology, data separation rules, metrics, statistical analysis,
and claim boundaries, aligned with
[Technical Design v1.4.3](akustik_gorsel_takip_teknik_tasarim_v1_4_3.docx)
and the **TÜBİTAK 2209-A Research Proposal**.

Both documents share the same RQ numbering: **RQ1 (main)** evaluates active
acoustic-guided search (Mode B vs Mode A), and **RQ2 (supporting)** evaluates
feature-level knowledge distillation for the visual drone detector.

## Research Focus and Contribution Boundary

Multi-sensor audio-visual drone detection systems exist in prior art (see
[literature review](literature.md)). Multi-sensor fusion alone is not claimed as
novel, and no "first-ever" claim is made.

The contribution is quantitatively evaluating, on a single local laptop with a
four-microphone planar array (Seeed ReSpeaker Mic Array v2.0) and one active
pan-tilt webcam (A4Tech PK-925H + 2× ST3215), whether combining drone audio
classification and validity-gated 6-pair GCC-PHAT horizontal azimuth estimation
with active visual search reduces initial target acquisition time and camera pan
motion compared with an otherwise identical vision-only baseline.

**Explicitly out of scope:** Mode C / quality-to-uncertainty adaptive search
sector sizing, multi-source audio separation, 3D range/elevation acoustic
localization, thermal/night operation, automatic post-loss reacquisition, cloud
backends, and military anti-drone range guarantees.

## Research Questions and Hypotheses

### Main Research Question — RQ1: Acoustic Guidance vs Vision-Only Search

Does acoustic-guided visual search (**Mode B: `AUDIO_GUIDED`**) reduce initial
target acquisition time and total pan travel compared with systematic vision-only
scanning (**Mode A: `VISION_ONLY`**), and does the acquisition success rate within
the shared 15 s timeout change?

- **H1a:** In paired trials, the acquisition-time difference `(Mode B − Mode A)` is negative.
- **H1b:** In paired trials, the pan-travel difference `(Mode B − Mode A)` is negative.
- **H0:** No difference between Mode B and Mode A. Null or negative results are
  valid scientific outcomes and will be reported honestly.

### Supporting Research Question — RQ2: Feature-Level Knowledge Distillation

On the same session-split drone detection dataset and identical training settings,
does feature-level knowledge distillation from a **YOLO11m teacher** to a
**YOLO11n student** improve held-out test detection accuracy (**`mAP50-95`**
primary; `mAP50`, `precision`, `recall` supporting) compared with a standard
fine-tuned **YOLO11n baseline**?

- **H2:** Across 3 random seeds (mean ± std), the distilled YOLO11n student
  achieves higher held-out `mAP50-95` than the standard fine-tuned YOLO11n baseline.
- Deployment metrics (**latency ms, FPS, model size MB**) are measured separately
  from detection accuracy. If distillation shows no gain, that result is reported
  honestly and does not invalidate the multimodal A/B study.

## Experimental Modes (Mode A vs Mode B Only)

| Mode | Strategy Name | Behavior | Controlled Shared Variables |
| --- | --- | --- | --- |
| **Mode A** | `VISION_ONLY` | Acoustic guidance disabled; scans the full test sector using FOV-overlapping stops (`step <= 0.7 * HFOV`). | Same camera, model weights, full-frame `imgsz=960`, confidence, exposure, measured HFOV/VFOV, dwell time, P control gains/limits, `<=1.5°` step cap, start pose, test sector (> HFOV), recording load, and **15 s shared timeout**. |
| **Mode B** | `AUDIO_GUIDED` | Waits for consecutive fresh overlapping audio windows (`drone_prob >= 0.70`, valid 4-mic DOA within sector). Slews toward cue center while running live visual detection; searches fixed `h=15°` local sector; falls back to remaining unobserved full sector if needed (logged separately). | Identical shared settings and 15 s timer (including audio wait, slew, settle, local search, and fallback). |

## Paired A/B Experimental Protocol

- **Controlled proxy setup (primary statistical test):** A speaker plays recorded
  drone audio while a stationary visible drone target (unpowered real drone
  airframe on a stand if available, or verifiable proxy target) sits at the same
  azimuth, outside the initial camera FOV. Conducted outdoors or in a large hall
  to minimize small-room reverberation.
- **No data leakage:** Scenes, days, and frames from the final A/B evaluation
  sessions NEVER enter the detector's train or validation sets. Standalone
  detector visibility on the proxy target is measured and reported in a pilot first.
- **Sample size and randomization:** At least **15 matched A/B pairs** (5 target
  azimuths × 3 repeats), with randomized/counterbalanced Mode A/B execution order
  and identical azimuth, speaker audio/level, start pose, and lighting within each
  pair. If early variance is high, pair count is increased as schedule permits.
- **Real drone flight (optional second-stage validation):** A small exploratory
  flight check is run ONLY if institutional permission, qualified operator, safe
  site, and current SHGM SHT-İHA compliance are verified. Proxy results are NEVER
  presented as end-to-end flying-drone performance proof.

## Data Separation and Freezing

- Audio and visual model splits (`train / val / eval` or `train / val / test`)
  are partitioned strictly by **recording session / video ID** using
  `scripts/prepare_dataset.py` (enforcing zero session overlap).
- Data augmentation is applied ONLY to training splits.
- Before final A/B evaluation, freeze configuration, model checkpoints,
  `configs/calibration.yaml`, dwell time, and thresholds (`src/experiments/protocol.py`).

## Metrics and Statistical Analysis (`scripts/analyze_ab.py`)

- **Primary RQ1 metric:** Paired `acquisition_time` difference `(Mode B − Mode A)`.
  Timeouts and failures are NEVER dropped; timed-out trials are censored at the
  shared 15 s timeout and explicitly flagged. Conditional success-only medians are
  reported separately.
- **Secondary RQ1 metrics:** Paired `pan_travel_deg` (from encoder feedback), 15 s
  acquisition hit rate, Mode B `cue_hit` rate (target found during cue-centered
  slew/search before fallback), timeout count, fallback count, and post-acquisition
  `target_track_coverage`.
- **Statistical tests:**
  - Median paired difference + 95% percentile bootstrap CI + **Wilcoxon signed-rank test** ($\alpha = 0.05$) for acquisition time and pan travel.
  - **Exact McNemar test** for paired 15 s acquisition success rates.
- **Diagnostic acoustic metrics (reported separately):** Known-azimuth DOA valid
  rate (design target $\ge 80\%$) and median absolute angular error (design target
  $\le 15^\circ$), audio classifier session-split F1 (design target $\ge 0.80$),
  false positives, and false negatives. Note: design targets are engineering
  planning goals, not official pass/fail thresholds.
- **Tracking target:** Continuous single-target angle-space tracking $\ge 20$ s
  in controlled tracking validation.
