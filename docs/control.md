# M3 — Active cue-to-camera control simulation

M3 implements the local control/integration path specified by the
[approved technical design v1.2](akustik_gorsel_takip_teknik_tasarim_v1_2.docx),
especially sections 5, 6 and 16. It uses existing M2 `AcousticCue` and M1
`TargetObservation` records. The control logic is reusable; the motor and camera
fixtures are explicitly idealized. No physical acquisition/tracking performance,
servo dynamics or calibration is established here.

M4 extends this same coordinator with explicit A/B/C sector policies and a
prepared-pose experiment trigger. The historical M3 runner below retains its
development defaults. See [the M4 guide](experimental-prototype.md) for research
protocols, shared cue validity, logging and freezing; its fixed-width setting
supersedes the demo's ±15° when running experiments.

## Boundaries and ownership

- `src/control/pantilt.py`: `PanTiltTarget(t, pan_deg, tilt_deg, mode)`,
  `JointState(t, pan_deg, tilt_deg, connected)`, the three-method `PanTilt` protocol,
  and `SimulatedPanTilt`. Only a `MotionController` writes to its adapter.
- `src/control/centering.py`: rate-limited position references and visual P
  centering. Actual feedback and commanded reference remain distinct.
- `src/integration/coordinator.py`: the synchronous `Coordinator` state machine,
  input freshness/identity checks, acquisition/loss timers and `SystemSnapshot`.
- `src/integration/search.py`: a small development scan using a supplied HFOV,
  with overlapping stops and already-observed view exclusion.
- `src/integration/strategies.py`: shared A/B/C initial-sector selection; the
  existing scan and controller execute all policies.
- `src/integration/simulate.py`: deterministic scenarios using the real M2
  estimator and M1 `TargetSelector`. It produces JSON/CSV evidence, not media.

The core owns no sensor capture, detector model, GUI, background thread or disk
writer. The caller supplies the current time and latest observations. This keeps
the control loop independent of the choice of adapter and input scheduling.
No M1/M2 algorithm or public interface was changed for M3.

## State behavior

```mermaid
stateDiagram-v2
    [*] --> STOPPED
    STOPPED --> HOMING: explicit start
    HOMING --> LISTEN: pose settled
    LISTEN --> SLEW: consistent cue or listen timeout
    SLEW --> SEARCH: pose settled
    SEARCH --> SLEW: next view or full-sector fallback
    SEARCH --> TRACK: M1 confirms target
    SEARCH --> LOST: exhausted / acquisition timeout
    TRACK --> LOST: no fresh locked target for 1 s
    LOST --> HOMING: explicit restart
    FAULT --> HOMING: explicit restart with healthy feedback
```

Manual stop leads to `STOPPED` from any state. Feedback/command failure, a stuck
motor or an excessive control-loop gap leads to latched `FAULT`. Both `LOST` and
`FAULT` require an explicit restart; a new cue or a new target ID cannot resume
motion. Shutdown calls `stop()` in a `finally` block.

`HOMING` returns to the configured zero/initial tilt with bounded steps. It does
not discover encoder zero or perform mechanical calibration. In these development
runs the 15 s total acquisition budget begins at `start()`, includes this return
to zero, and is not reset for cue waiting, slewing or fallback. This is not the
final A/B/C experiment-start protocol.

`LISTEN` accepts three distinct published M2 cues whose directions differ by at
most 15°, all no older than 300 ms, with valid finite fields and development
quality ≥0.5. M2 already smooths its own raw history; this is integration's
additional consistency gate over published cues. An explicit invalid new cue
clears the candidate history. Duplicate/old publications cannot build history.
The default sign +1 and offset 0° are **simulation alignment assumptions**:
`pan_cue = wrap180(sign * azimuth + offset)`, without adding current camera pan.
Cues outside the software/test sector are rejected rather than silently clamped.
No usable cue within 1 s starts a full-sector search.

The accepted cue is fixed for that acquisition attempt. Later audio does not
retarget `SLEW`, `SEARCH` or `TRACK`, even when the accepted cue's timestamp ages.
This is a bounded search plan, not repeated use of stale audio as a new command.
Development cueing permits `uncertainty_deg=None`; no uncertainty is inferred,
and this must not be used as the final evaluation cue-validity policy.

`SLEW` moves at the configured command rate/speed, waits until feedback is within
3° on both axes for 200 ms, then opens a search view. Motion timeout is initial
maximum axis distance / slew speed + 1 s. `SEARCH` starts at the cue centre with
a clipped ±15° sector, or at the current view after cue timeout. Stops use an
explicit HFOV with adjacent planned grid spacing ≤0.7 HFOV. One FOV covering the
sector needs no extra view. Remaining stops are selected nearest first, with a
left tie-break; already-covered views are skipped. After a failed local sector,
the full configured sector is searched within the same budget, without a new cue.
This development scanner is not the complete optimized final A/B/C planner.

Each settled search view resets M1 tracking/selection and drops pre-settle
observations, so M1's three-frame confirmation comes from that view. Integration
does not add another three-frame visual confirmation. Default dwell is 1 s.
During acquisition, a camera stream older than 300 ms causes a stop and `FAULT`;
a view with no current frames is not recorded as observed. Fresh frames with
`valid=False` are legitimate empty detections and permit searching.

In `TRACK`, only the locked M1 ID can drive centering. An explicitly missing,
malformed or wrong-ID observation stops immediately at measured position. With no
new observation, the cached box can be used only while its **frame time** is ≤300
ms old; refreshing `t_result` or resending the same frame never refreshes its age.
A short loss retains the ID and resumes from measured position when that ID
returns. At 1 s since the last valid target frame, the system enters `LOST`.
There is no automatic acoustic reacquisition after tracking loss.

## P control and time

For the observation's own `(width, height)`:

```text
ex = (bbox_cx - width/2) / (width/2)
ey = (height/2 - bbox_cy) / (height/2)
w_pan  = clip(20 * ex, -10, +10) degrees/second
w_tilt = clip(15 * ey, -8, +8) degrees/second
q_reference_next = clip(q_reference + w * actual_dt, axis_limits)
```

Errors smaller than 0.08 use zero velocity. Right pan/up tilt are positive.
References initialize from feedback on tracking entry and after any stop.
Slew/search commands use 30°/s; references are sent at most 20 Hz and constrained
to pan −80°…+80°, tilt −20°…+35°. No integral/derivative term is introduced.
A control tick gap greater than 300 ms causes a stop/fault rather than a large
catch-up step. Stops bypass motion-command rate limiting.

All timestamps must use one time axis. Live callers use host-monotonic time;
simulation uses virtual seconds from zero. Tick times strictly increase; packet
timestamps cannot be in the future. Cue time is M2's audio window end, observation
age uses M1's `t_frame`, and joint time is the actual feedback sample time.
Duplicates, reordered packets and data captured before the current run/view are
rejected. Timing decisions occur at control ticks: with a 50 ms period, an age
just over 300 ms can be detected up to one tick later. No camera exposure-time
accuracy is claimed by using host timestamps.

## Reusable API

`Coordinator(motion, policy, hfov_deg=..., reset_vision=..., reset_audio=...)`
requires explicit reset callbacks. Use `VisionProcessor.reset` and
`AudioProcessor.reset`, wrapped to also flush the application's pending input
buffers when those exist. These callbacks and `tick()` must run sequentially with
their processors; M3 does not add threaded ownership or queues.

```python
# Start once, then produce NEW M1/M2 results on the same time axis:
coordinator.start(start_time)  # Also used for explicit restart after LOST/FAULT.
# On each subsequent control tick, pass the latest results and their frame size:
snapshot = coordinator.tick(
    now,
    cue=audio_result.cue,           # None means no new M2 publication.
    observation=vision_result.target,
    frame_size=(frame.shape[1], frame.shape[0]),
)
# Keep ticking even when no new cue or observation arrives, so timeouts work.
coordinator.stop(shutdown_time)     # Put this in the application's finally block.
```

`SystemSnapshot` reports state/reason, feedback, last motion command, accepted
cue, latest input observation, locked target ID, observation age, stop status and
events generated during that tick. The latest input can be stale/invalid; display
its age and state rather than treating it as a new observation. M4 also reports
the strategy, sector/grid plan, current viewpoint goal and search-step number. Use
these to distinguish planned views from views actually reached. `command=None`
after a stop means the old motion reference has been discarded. A successful
adapter `stop()` confirms its stop operation; this is not a measured zero-velocity
certificate. Failure sets `stop_confirmed=False` and latches a fault.
This also applies at cue acceptance, listen fallback and the visual-loss deadline:
a failed hold cannot be overwritten by a search or loss transition in that tick.

A runnable in-memory example without external fixtures:

```python
from src.integration.config import load_config
from src.integration.simulate import run_scenario

summary, trace = run_scenario("cue_track", load_config())
assert summary["passed"]
print(summary["transitions"])
```

## Simulation assumptions and evidence

[control_simulation.yaml](../configs/control_simulation.yaml) records all defaults.
The motor moves each axis at at most **60°/s**, with no inertia, acceleration,
backlash, quantization or communication delay. Its assumed local 0.5 s watchdog
holds position after command silence. Fault injection can disconnect or stall it.
These are configurable simulation values, not ST3215 measurements; 60°/s is the
simulator's capacity, while the controller's initial slew reference is 30°/s.

The ideal camera uses assumed 40° horizontal / 30° vertical FOV, 640×480 frames,
10 captures/s, and 50 ms result latency. It independently projects horizontal and
vertical angle errors through tangent functions; this is not a complete 3D camera
or lens model. Visible targets get fixture confidence 0.9 and stable track ID 7,
then pass through the existing M1 selector. YOLO detection and BoT-SORT identity
association are not simulated or reimplemented. Default timing lies exactly on
the control grid; other result delays are delivered on the next tick. Camera FPS
must divide control Hz for exact capture scheduling.

The audio fixture runs the real M2 estimator on 1.3 s of synthetic multichannel
audio, using the existing hypothetical geometry, 10 dB noise and fixed seed.
The invalid-cue scenario replaces it with silence. The visual target starts at
45° azimuth / 6° elevation, moves right at an assumed 3°/s during t=2…5 s, then
remains at 54°. The wrong-cue scenario instead has a stationary visual target at
−40° and acoustic source at +45°, deliberately testing misleading cueing.
These scripted situations do not model UAV sound or motion characteristics.

The [experiment record](experiments.md#m3--active-cue-to-camera-control-simulation)
lists all 12 scenarios, exact conditions and observed transitions. Correctness
tests also cover reset, alternate IDs, reordered/invalid timestamps, limits,
actual-dt control, failed stops, feedback age and the shared acquisition deadline.
Changing the assumed motor to 5°/s correctly produces a motion-timeout fault;
passing the default scenarios is not a claim about all dynamics or real hardware.

## Replacing the simulated adapter

Implement the same `set_angles(PanTiltTarget)`, `read_state(now) -> JointState` and
`stop(now)` methods in a future Waveshare adapter, with one serial owner. Map the
firmware's real fields, units, angle signs and timestamps truthfully; never return
the commanded position as measured feedback or retimestamp a cached reply.
`stop()` must cancel the old distant goal and hold current measured angles. Serial
errors must raise `OSError`, and unavailable feedback must remain disconnected or
stale. The coordinator and P controller need no hardware-specific branches.

Before physical use, verify encoder zero/sign and mounting offset, loaded angle
limits/cable clearance, motion response, SPD/ACC semantics, stop delivery and the
actual firmware watchdog. The simulated watchdog is not evidence that firmware
already has one. Measure HFOV/VFOV and camera timing; check that image size and
capture timestamps remain attached to each M1 observation. Retune the experimental
P gains, speed limits, deadband, settle and fault thresholds using those results.
Real UMA-8 capture, empirical uncertainty calibration and final A/B/C evaluation
remain separate milestones; no such adapters or mappings are added here.
