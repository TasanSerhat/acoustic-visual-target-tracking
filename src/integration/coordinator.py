"""Mode A / Mode B cue-to-camera state machine (Technical Design v1.4.3).

Key v1.4.3 properties:
  - Only Mode A (VISION_ONLY) and Mode B (AUDIO_GUIDED); no Mode C or quality score.
  - Camera capture and angle-space visual tracking remain active DURING SLEW:
    3 fresh detections interrupt motion immediately and hand off to TRACK.
  - Mode B cue gate requires overlapping drone_prob >= threshold, valid GCC-PHAT
    DOA (rank/condition/residual/min_pairs), direction consistency, and within limits.
  - Pan-tilt motion/settling exposes `is_moving_or_settling` so audio suppresses DOA.
  - Tracking uses angle-space bearing P control referenced from current encoder pose,
    updating target bearing only on new frames.
  - Stale camera stream (frame_stale_timeout_s) and missing target box (loss_timeout)
    are tracked as distinct conditions.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations

from src.audio.processor import AcousticCue, angular_error_deg
from src.control.centering import MotionController, check_servo_safety
from src.control.config import clip, finite
from src.control.pantilt import JointState, PanTiltTarget
from src.vision.target import TargetObservation, wrap180

from .config import IntegrationConfig
from .search import next_scan_position
from .strategies import SearchPlan, SearchPolicy, SearchStrategy, make_plan


class State(StrEnum):
    IDLE = "IDLE"
    STOPPED = "STOPPED"
    HOMING = "HOMING"
    LISTEN = "LISTEN"
    SLEW = "SLEW"
    SEARCH = "SEARCH"
    TRACK = "TRACK"
    LOST = "LOST"
    FAULT = "FAULT"


@dataclass(frozen=True)
class SystemSnapshot:
    t: float
    state: State
    reason: str
    search_strategy: SearchStrategy
    acoustic_cue: AcousticCue | None
    accepted_cue: AcousticCue | None
    target: TargetObservation | None
    joints: JointState | None
    command: PanTiltTarget | None
    capture_fps: float
    inference_fps: float
    record_state: bool
    locked_target_id: int | None
    observation_age: float | None
    stop_confirmed: bool
    events: tuple[str, ...]
    search_plan: SearchPlan | None
    search_goal: tuple[float, float] | None
    search_step: int
    cue_hit: bool | None
    in_fallback: bool


class Coordinator:
    """Sequential state machine on one monotonic/virtual clock; tick at ~20 Hz."""

    def __init__(
        self,
        motion: MotionController,
        config: IntegrationConfig,
        *,
        hfov_deg: float,
        vfov_deg: float = 43.0,
        reset_vision: Callable[[], None],
        reset_audio: Callable[[], None],
        strategy: SearchStrategy = SearchStrategy.AUDIO_GUIDED,
        search_policy: SearchPolicy | None = None,
    ):
        limits = motion.config
        if (not finite(hfov_deg) or not 0 < hfov_deg < 180
                or not finite(vfov_deg) or not 0 < vfov_deg < 180
                or not limits.pan_limits[0] <= config.search_limits[0] < config.search_limits[1] <= limits.pan_limits[1]
                or not config.search_limits[0] <= 0 <= config.search_limits[1]
                or not limits.tilt_limits[0] <= config.initial_tilt_deg <= limits.tilt_limits[1]):
            raise ValueError("Invalid supplied FOV, search sector or initial pose")
        if not callable(reset_vision) or not callable(reset_audio):
            raise ValueError("Explicit vision/audio reset callbacks are required")
        self.motion = motion
        self.config = config
        self.hfov_deg = float(hfov_deg)
        self.vfov_deg = float(vfov_deg)
        self.strategy = SearchStrategy(strategy)
        self.search_policy = search_policy or SearchPolicy(cue_half_width_deg=config.cue_half_width_deg)
        self.reset_vision = reset_vision
        self.reset_audio = reset_audio
        self.state = State.IDLE
        self.reason = "not_started"
        self.stop_confirmed = False
        self._last_tick: float | None = None
        self._events: list[str] = []
        self._joints: JointState | None = None
        self._clear_inputs(0.0)

    @property
    def is_moving_or_settling(self) -> bool:
        """True while pan-tilt is slewing/homing/settling so audio suppresses DOA cues."""
        return self.state in (State.HOMING, State.SLEW)

    def _clear_inputs(self, now: float) -> None:
        self._epoch = self._vision_epoch = now
        self._cue_history: deque[AcousticCue] = deque(maxlen=self.config.cue_confirm_count)
        self._last_cue_t: float | None = None
        self._latest_cue: AcousticCue | None = None
        self.accepted_cue: AcousticCue | None = None
        self._observation: TargetObservation | None = None
        self._last_frame_id: int | None = None
        self._last_frame_t: float | None = None
        self._camera_frame_t: float | None = None
        self._locked_id: int | None = None
        self._last_valid_t: float | None = None
        self._target_bearing_deg: float | None = None
        self._target_elevation_deg: float | None = None
        self._observed: list[tuple[float, float]] = []
        self._sector = self.config.search_limits
        self._full_search = (self.strategy == SearchStrategy.VISION_ONLY)
        self._in_fallback = False
        self._cue_hit: bool | None = None if self.strategy == SearchStrategy.VISION_ONLY else False
        self._plan: SearchPlan | None = None
        self._goal: tuple[float, float] | None = None
        self._search_step = 0
        self._settled_since: float | None = None
        self._dwell_until = now

    def _transition(self, state: State, reason: str) -> None:
        if state != self.state:
            self._events.append(f"{self.state}->{state}: {reason}")
        self.state, self.reason = state, reason

    def _hold(self, now: float) -> None:
        self.stop_confirmed = False
        try:
            self.motion.stop(now)
            self.stop_confirmed = True
        except (OSError, ValueError) as error:
            self._events.append(f"stop_not_confirmed: {error}")
            self._transition(State.FAULT, "stop_not_confirmed")

    def _fault(self, now: float, reason: str) -> None:
        self._transition(State.FAULT, reason)
        self._hold(now)

    def _feedback(self, now: float) -> JointState:
        joints = self.motion.read_state(now)
        self._joints = joints
        cfg, limits = self.config, self.motion.config
        if (not all(finite(x) for x in (joints.t, joints.pan_deg, joints.tilt_deg))
                or not joints.connected or joints.t < 0 or joints.t > now + 1e-9
                or now - joints.t > cfg.feedback_max_age + 1e-9
                or not limits.pan_limits[0] <= joints.pan_deg <= limits.pan_limits[1]
                or not limits.tilt_limits[0] <= joints.tilt_deg <= limits.tilt_limits[1]):
            raise ValueError("Disconnected, stale or invalid joint feedback")
        for warning in check_servo_safety(joints, limits):
            self._events.append(f"servo_warning: {warning}")
        return joints

    def start(self, now: float, *, prepared: bool = False) -> None:
        """Explicit start/restart; reset inputs, verify healthy stop, open acquisition budget."""
        if not finite(now) or now < 0 or (self._last_tick is not None and now < self._last_tick):
            raise ValueError("Start time must be finite and not precede the last tick")
        if self.state not in (State.IDLE, State.STOPPED, State.LOST, State.FAULT):
            raise ValueError("Stop the current run before restarting")
        self._events = []
        self._hold(now)
        try:
            joints = self._feedback(now)
            if not self.stop_confirmed:
                raise ValueError("Cannot start without a confirmed stop")
            if prepared and max(abs(joints.pan_deg), abs(joints.tilt_deg - self.config.initial_tilt_deg)) > self.config.settle_tolerance_deg:
                raise ValueError("Experimental trigger requires the common prepared initial pose")
            self.reset_vision()
            self.reset_audio()
        except (OSError, ValueError) as error:
            self._fault(now, f"start_failed: {error}")
            return
        except Exception:
            self._fault(now, "input_reset_failed")
            raise
        self._clear_inputs(now)
        self._started_t = now
        self._last_tick = None
        if prepared:
            self._start_acquisition(now, joints)
        else:
            self._begin_move(now, joints, (0.0, self.config.initial_tilt_deg), homing=True)

    def _start_acquisition(self, now: float, joints: JointState) -> None:
        self.reset_vision()
        self._observation = None
        self._vision_epoch = now
        self._last_frame_id = self._last_frame_t = None
        if self.strategy == SearchStrategy.VISION_ONLY:
            self._set_plan(fallback=False)
            self._begin_move(now, joints, (clip(joints.pan_deg, self._sector), self.config.initial_tilt_deg))
        else:
            self._listen_started = now
            self._transition(State.LISTEN, "ready_for_cue")
            self._hold(now)

    def _set_plan(self, *, fallback: bool, center_deg: float = 0.0) -> None:
        self._plan = make_plan(
            self.strategy, self.search_policy, self.config.search_limits,
            self.hfov_deg, cue=self.accepted_cue, center_deg=center_deg, fallback=fallback,
        )
        self._sector = self._plan.sector
        self._full_search = fallback or self.strategy == SearchStrategy.VISION_ONLY
        if fallback:
            self._in_fallback = True

    def stop(self, now: float) -> None:
        if not finite(now) or now < 0 or (self._last_tick is not None and now < self._last_tick):
            raise ValueError("Stop time must not precede the last tick")
        self._transition(State.STOPPED, "manual_stop")
        self._hold(now)
        if not self.stop_confirmed:
            self._transition(State.FAULT, "manual_stop_not_confirmed")

    def _begin_move(self, now: float, joints: JointState, goal: tuple[float, float], *, homing: bool = False) -> None:
        self._goal = goal
        if not homing:
            self._search_step += 1
        distance = max(abs(goal[0] - joints.pan_deg), abs(goal[1] - joints.tilt_deg))
        effective_speed = min(self.motion.config.slew_speed, self.motion.config.max_step_deg * self.motion.config.control_hz)
        self._motion_deadline = now + distance / effective_speed + self.config.motion_timeout_slack
        self._settled_since = None
        if homing:
            self._observation = None
        self._transition(State.HOMING if homing else State.SLEW, "home" if homing else "orient_to_search_view")

    def _receive_observation(self, now: float, observation: TargetObservation | None) -> bool:
        """Validate and ingest a new observation; returns True if a brand-new frame arrived."""
        if observation is None:
            return False
        if (type(observation.frame_id) is not int or observation.frame_id < 0
                or not all(finite(x) for x in (observation.t_frame, observation.t_result,
                                               observation.pan_at_frame_deg, observation.tilt_at_frame_deg))
                or not 0.0 <= observation.t_frame <= observation.t_result <= now + 1e-9):
            self._observation = None
            self._events.append("observation_rejected: invalid_identity_or_time")
            return False
        if (observation.t_frame <= self._vision_epoch
                or (self._last_frame_id is not None and observation.frame_id <= self._last_frame_id)
                or (self._last_frame_t is not None and observation.t_frame <= self._last_frame_t)):
            self._events.append("observation_rejected: duplicate_or_old")
            return False
        self._last_frame_id, self._last_frame_t = observation.frame_id, observation.t_frame
        self._camera_frame_t = observation.t_frame
        if observation.valid:
            if (observation.target_bearing_deg is None or observation.target_elevation_deg is None
                    or not all(finite(v) for v in (observation.target_bearing_deg, observation.target_elevation_deg))
                    or type(observation.target_id) is not int or observation.target_id < 0
                    or observation.confidence is None or not finite(observation.confidence)
                    or not 0.0 <= observation.confidence <= 1.0):
                self._observation = None
                self._events.append("observation_rejected: malformed_target")
                return False
        self._observation = observation
        return True

    def _fresh_target(self, now: float) -> bool:
        target = self._observation
        return (target is not None and target.valid
                and now - target.t_frame <= self.config.frame_stale_timeout_s + 1e-9
                and (self._locked_id is None or target.target_id == self._locked_id))

    def _enter_track(self, now: float, joints: JointState, reason: str) -> None:
        assert self._observation is not None
        self._locked_id = self._observation.target_id
        self._last_valid_t = self._observation.t_frame
        self._target_bearing_deg = self._observation.target_bearing_deg
        self._target_elevation_deg = self._observation.target_elevation_deg
        if self.strategy == SearchStrategy.AUDIO_GUIDED:
            self._cue_hit = bool(self.accepted_cue is not None and not self._in_fallback)
        self._transition(State.TRACK, reason)
        self.motion.track_bearing(
            now, joints, self._target_bearing_deg, self._target_elevation_deg,
            hfov_deg=self.hfov_deg, vfov_deg=self.vfov_deg,
        )
        self.stop_confirmed = False

    def _receive_cue(self, now: float, cue: AcousticCue | None) -> float | None:
        cfg = self.config
        while self._cue_history and now - self._cue_history[0].t_end > cfg.cue_max_age + 1e-9:
            self._cue_history.popleft()
        if cue is None:
            return None
        self._latest_cue = cue
        if (not all(finite(v) for v in (cue.t_start, cue.t_end))
                or cue.t_start < 0 or cue.t_start >= cue.t_end
                or cue.t_end > now + 1e-9 or cue.t_end <= self._epoch):
            self._cue_history.clear()
            self._events.append("cue_rejected: invalid_or_prestart_time")
            return None
        if self._last_cue_t is not None and cue.t_end <= self._last_cue_t:
            self._events.append("cue_rejected: duplicate_or_old")
            return None
        self._last_cue_t = cue.t_end
        if (not cue.valid or cue.azimuth_deg is None or not finite(cue.azimuth_deg)
                or now - cue.t_end > cfg.cue_max_age + 1e-9):
            self._cue_history.clear()
            self._events.append("cue_rejected: invalid_or_stale_doa")
            return None
        if (cue.drone_prob is None or not finite(cue.drone_prob)
                or not cfg.drone_prob_threshold <= cue.drone_prob <= 1.0):
            self._cue_history.clear()
            self._events.append("cue_rejected: low_or_missing_drone_prob")
            return None
        pan = wrap180(cfg.audio_sign * cue.azimuth_deg + cfg.audio_offset_deg)
        if not cfg.search_limits[0] <= pan <= cfg.search_limits[1]:
            self._cue_history.clear()
            self._events.append("cue_rejected: outside_search_sector")
            return None
        self._cue_history.append(cue)
        if len(self._cue_history) < cfg.cue_confirm_count:
            return None
        if any(angular_error_deg(a.azimuth_deg, b.azimuth_deg) > cfg.cue_consistency_deg
               for a, b in combinations(self._cue_history, 2)):
            self._events.append("cue_rejected: inconsistent_directions")
            return None
        self.accepted_cue = cue
        self._events.append("cue_accepted: mode_b_audio_gate")
        return pan  # Fixed array base-frame azimuth: NEVER add current camera pan.

    def _move(self, now: float, joints: JointState) -> None:
        # Technical Design v1.4.3: vision stays active during SLEW; 3 fresh detections brake into TRACK.
        if self.state == State.SLEW and self._fresh_target(now):
            self._enter_track(now, joints, "target_acquired_during_slew")
            return
        self.motion.slew(now, joints, self._goal)
        self.stop_confirmed = False
        if max(abs(joints.pan_deg - self._goal[0]), abs(joints.tilt_deg - self._goal[1])) <= self.config.settle_tolerance_deg:
            if self._settled_since is None:
                self._settled_since = now
            if now - self._settled_since >= self.config.settle_seconds - 1e-9:
                if self.state == State.HOMING:
                    self._start_acquisition(now, joints)
                else:
                    self._dwell_until = now + self.config.dwell_seconds
                    self._transition(State.SEARCH, "view_settled")
                return
        else:
            self._settled_since = None
        if now >= self._motion_deadline - 1e-9:
            self._fault(now, "motion_timeout")

    def _search(self, now: float, joints: JointState) -> None:
        if self._fresh_target(now):
            self._enter_track(now, joints, "target_confirmed_in_search")
            return
        self.motion.slew(now, joints, self._goal)
        self.stop_confirmed = False
        if now < self._dwell_until - 1e-9:
            return
        self._observed.append((joints.pan_deg - self.hfov_deg / 2.0, joints.pan_deg + self.hfov_deg / 2.0))
        pan = next_scan_position(self._sector, self.hfov_deg, self._observed, joints.pan_deg)
        if pan is None and not self._full_search:
            self._set_plan(fallback=True)
            self._events.append("fallback: remaining_full_sector")
            pan = next_scan_position(self._sector, self.hfov_deg, self._observed, joints.pan_deg)
        if pan is None:
            self._transition(State.LOST, "search_exhausted")
            self._hold(now)
        else:
            self._begin_move(now, joints, (pan, self.config.initial_tilt_deg))

    def tick(
        self,
        now: float,
        *,
        cue: AcousticCue | None = None,
        observation: TargetObservation | None = None,
        capture_fps: float = 0.0,
        inference_fps: float = 0.0,
        record_state: bool = False,
    ) -> SystemSnapshot:
        if not finite(now) or now < self._epoch or (self._last_tick is not None and now <= self._last_tick):
            self._fault(self._last_tick if self._last_tick is not None else self._epoch, "invalid_control_time")
            raise ValueError("Tick time must be finite, nonnegative and strictly increasing")
        gap = now - self._last_tick if self._last_tick is not None else 0.0
        self._last_tick = now
        try:
            joints = self._feedback(now)
            if self.state not in (State.IDLE, State.STOPPED, State.LOST, State.FAULT) and gap > self.motion.config.max_tick_gap + 1e-9:
                self._fault(now, "control_loop_gap")
            if self.state in (State.IDLE, State.STOPPED, State.LOST, State.FAULT):
                self._hold(now)
            else:
                new_frame = self._receive_observation(now, observation)
                if cue is not None:
                    self._latest_cue = cue
                    if self.state != State.LISTEN:
                        self._events.append(
                            "cue_ignored: vision_only" if self.strategy == SearchStrategy.VISION_ONLY
                            else "cue_ignored: not_listening"
                        )
                camera_age = now - (self._camera_frame_t if self._camera_frame_t is not None else self._epoch)
                if self.state != State.TRACK and camera_age > self.config.frame_stale_timeout_s + 1e-9:
                    self._fault(now, "camera_stream_stale")
                elif self.state != State.TRACK and now - self._started_t >= self.config.acquisition_timeout - 1e-9:
                    self._transition(State.LOST, "acquisition_timeout")
                    self._hold(now)
                elif self.state in (State.HOMING, State.SLEW):
                    self._move(now, joints)
                elif self.state == State.LISTEN:
                    self._hold(now)
                    if self.stop_confirmed:
                        pan = self._receive_cue(now, cue)
                        if pan is not None:
                            self._set_plan(fallback=False, center_deg=pan)
                            self._begin_move(now, joints, (pan, self.config.initial_tilt_deg))
                        elif now - self._listen_started >= self.config.listen_timeout - 1e-9:
                            self._events.append("fallback: no_usable_cue")
                            self._set_plan(fallback=True)
                            self._begin_move(
                                now, joints,
                                (clip(joints.pan_deg, self.config.search_limits), self.config.initial_tilt_deg),
                            )
                elif self.state == State.SEARCH:
                    self._search(now, joints)
                elif self.state == State.TRACK:
                    if camera_age > self.config.frame_stale_timeout_s + 1e-9:
                        # Separate stale camera stream from target disappearance (v1.4.3 Section 4/5).
                        self._hold(now)
                        if self.stop_confirmed:
                            self._transition(State.LOST, "frame_stale_timeout")
                    elif self._fresh_target(now):
                        if new_frame and self._observation is not None:
                            # Target bearing updates ONLY on a new frame (v1.4.3 Section 4).
                            self._target_bearing_deg = self._observation.target_bearing_deg
                            self._target_elevation_deg = self._observation.target_elevation_deg
                        self._last_valid_t = self._observation.t_frame
                        self.reason = "tracking"
                        self.motion.track_bearing(
                            now, joints, self._target_bearing_deg, self._target_elevation_deg,
                            hfov_deg=self.hfov_deg, vfov_deg=self.vfov_deg,
                        )
                        self.stop_confirmed = False
                    else:
                        self.reason = "target_missing_in_frame"
                        self._hold(now)
                        if self.stop_confirmed and now - self._last_valid_t >= self.config.loss_timeout - 1e-9:
                            self._transition(State.LOST, "visual_loss_timeout")
        except (OSError, ValueError) as error:
            self._fault(now, f"control_fault: {error}")
        except Exception:
            self._fault(now, "unexpected_control_error")
            raise
        snapshot = SystemSnapshot(
            t=float(now),
            state=self.state,
            reason=self.reason,
            search_strategy=self.strategy,
            acoustic_cue=self._latest_cue,
            accepted_cue=self.accepted_cue,
            target=self._observation,
            joints=self._joints,
            command=self.motion.last_command,
            capture_fps=float(capture_fps),
            inference_fps=float(inference_fps),
            record_state=bool(record_state),
            locked_target_id=self._locked_id,
            observation_age=(now - self._observation.t_frame) if self._observation is not None else None,
            stop_confirmed=self.stop_confirmed,
            events=tuple(self._events),
            search_plan=self._plan,
            search_goal=self._goal,
            search_step=self._search_step,
            cue_hit=self._cue_hit,
            in_fallback=self._in_fallback,
        )
        self._events.clear()
        return snapshot
