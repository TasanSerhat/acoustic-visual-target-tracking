"""Shared A/B/C cue-to-camera state machine; no capture, inference or serial I/O.

The caller supplies time and latest M1/M2 outputs. One MotionController owns the
adapter. Trial recording and protocol freezing belong to src.experiments.
"""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations

from src.audio.processor import AcousticCue, angular_error_deg
from src.control.centering import MotionController, normalized_error
from src.control.config import clip, finite
from src.control.pantilt import JointState, PanTiltTarget
from src.vision.target import TargetObservation

from .config import IntegrationConfig
from .search import next_scan_position
from .strategies import SearchPlan, SearchPolicy, SearchStrategy, make_plan


class State(StrEnum):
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
    joints: JointState | None
    command: PanTiltTarget | None
    accepted_cue: AcousticCue | None
    target: TargetObservation | None
    locked_target_id: int | None
    observation_age: float | None
    stop_confirmed: bool
    events: tuple[str, ...]
    search_strategy: SearchStrategy
    search_plan: SearchPlan | None
    search_goal: tuple[float, float] | None
    search_step: int


class Coordinator:
    """Sequential use on a single clock; call tick regularly (normally 20 Hz).

    Reset callbacks clear the actual M1 tracker/selector and M2 history/queued
    cues. M1 already requires three frames: integration does not confirm again.
    The visual stream is reset at each settled search stop, so confirmation uses
    new frames from that view. Existing standalone M1/M2 APIs stay unchanged.
    """

    def __init__(self, motion: MotionController, config: IntegrationConfig, *, hfov_deg: float,
                 reset_vision: Callable[[], None], reset_audio: Callable[[], None],
                 strategy: SearchStrategy = SearchStrategy.AUDIO_FIXED,
                 search_policy: SearchPolicy | None = None):
        limits = motion.config
        if (not finite(hfov_deg) or not 0 < hfov_deg < 180
                or not limits.pan_limits[0] <= config.search_limits[0] < config.search_limits[1] <= limits.pan_limits[1]
                or not config.search_limits[0] <= 0 <= config.search_limits[1]
                or not limits.tilt_limits[0] <= config.initial_tilt_deg <= limits.tilt_limits[1]):
            raise ValueError("Invalid supplied FOV, search sector or initial pose")
        if not callable(reset_vision) or not callable(reset_audio):
            raise ValueError("Explicit vision/audio reset callbacks are required")
        self.motion, self.config, self.hfov_deg = motion, config, hfov_deg
        self.strategy = SearchStrategy(strategy)
        # Preserve M3 standalone development behavior; experiments always supply
        # an explicit policy and use the same uncertainty gate for B and C.
        self.search_policy = search_policy or SearchPolicy(config.cue_half_width_deg, require_uncertainty=False)
        if self.strategy == SearchStrategy.AUDIO_ADAPTIVE and not self.search_policy.require_uncertainty:
            raise ValueError("Adaptive search requires supplied uncertainty")
        self.reset_vision, self.reset_audio = reset_vision, reset_audio
        self.state, self.reason = State.STOPPED, "not_started"
        self.stop_confirmed = False
        self._last_tick = None
        self._events = []
        self._joints = None
        self._clear_inputs(0.0)

    def _clear_inputs(self, now):
        self._epoch = self._vision_epoch = now
        self._cue_history = deque(maxlen=3)
        self._last_cue_t = None
        self.accepted_cue = None
        self._observation = self._frame_size = None
        self._last_frame_id = self._last_frame_t = None
        self._camera_frame_t = None
        self._locked_id = self._last_valid_t = None
        self._observed = []
        self._sector = self.config.search_limits
        self._full_search = True
        self._plan = None
        self._goal = None
        self._search_step = 0

    def _transition(self, state, reason):
        if state != self.state:
            self._events.append(f"{self.state}->{state}: {reason}")
        self.state, self.reason = state, reason

    def _hold(self, now):
        self.stop_confirmed = False
        try:
            self.motion.stop(now)
            self.stop_confirmed = True
        except (OSError, ValueError) as error:
            self._events.append(f"stop_not_confirmed: {error}")
            self._transition(State.FAULT, "stop_not_confirmed")

    def _fault(self, now, reason):
        self._transition(State.FAULT, reason)
        self._hold(now)

    def _feedback(self, now):
        joints = self.motion.read_state(now)
        self._joints = joints
        cfg, limits = self.config, self.motion.config
        if (not all(finite(x) for x in (joints.t, joints.pan_deg, joints.tilt_deg))
                or not joints.connected or joints.t < 0 or joints.t > now + 1e-9
                or now - joints.t > cfg.feedback_max_age + 1e-9
                or not limits.pan_limits[0] <= joints.pan_deg <= limits.pan_limits[1]
                or not limits.tilt_limits[0] <= joints.tilt_deg <= limits.tilt_limits[1]):
            raise ValueError("Disconnected, stale or invalid joint feedback")
        return joints

    def start(self, now: float, *, prepared: bool = False) -> None:
        """Explicit start/restart; safely home, clear inputs and open a new budget.

        Legacy runs home within the budget. Experimental trials use prepared=True:
        a caller has already settled at the common initial pose before triggering
        all modes. This checks feedback; it never teleports or calibrates hardware.
        """
        if not finite(now) or now < 0 or (self._last_tick is not None and now < self._last_tick):
            raise ValueError("Start time must be finite and not precede the last tick")
        if self.state not in (State.STOPPED, State.LOST, State.FAULT):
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

    def _start_acquisition(self, now, joints):
        if self.strategy == SearchStrategy.VISION_ONLY:
            self._set_plan(fallback=False)
            self._begin_move(now, joints, (clip(joints.pan_deg, self._sector), self.config.initial_tilt_deg))
        else:
            self._listen_started = now
            self._transition(State.LISTEN, "ready_for_cue")
            self._hold(now)

    def _set_plan(self, *, fallback, center_deg=0.0):
        self._plan = make_plan(self.strategy, self.search_policy, self.config.search_limits,
                               self.hfov_deg, cue=self.accepted_cue,
                               center_deg=center_deg, fallback=fallback)
        self._sector = self._plan.sector
        self._full_search = fallback or self.strategy == SearchStrategy.VISION_ONLY

    def stop(self, now: float) -> None:
        if not finite(now) or now < 0 or (self._last_tick is not None and now < self._last_tick):
            raise ValueError("Stop time must not precede the last tick")
        self._transition(State.STOPPED, "manual_stop")
        self._hold(now)
        if not self.stop_confirmed:
            self._transition(State.FAULT, "manual_stop_not_confirmed")

    def _begin_move(self, now, joints, goal, *, homing=False):
        self._goal = goal
        if not homing:
            self._search_step += 1
        distance = max(abs(goal[0] - joints.pan_deg), abs(goal[1] - joints.tilt_deg))
        self._motion_deadline = now + distance / self.motion.config.slew_speed + self.config.motion_timeout_slack
        self._settled_since = None
        self._observation = None
        self._transition(State.HOMING if homing else State.SLEW, "home" if homing else "orient_to_search_view")

    def _receive_observation(self, now, observation, frame_size):
        if observation is None:
            return
        if (type(observation.frame_id) is not int or observation.frame_id < 0
                or not all(finite(x) for x in (observation.t_frame, observation.t_result))
                or not 0 <= observation.t_frame <= observation.t_result <= now + 1e-9):
            self._observation = None
            self._events.append("observation_rejected: invalid_identity_or_time")
            return
        if (observation.t_frame <= self._vision_epoch
                or (self._last_frame_id is not None and observation.frame_id <= self._last_frame_id)
                or (self._last_frame_t is not None and observation.t_frame <= self._last_frame_t)):
            self._events.append("observation_rejected: duplicate_or_old")
            return
        self._last_frame_id, self._last_frame_t = observation.frame_id, observation.t_frame
        self._camera_frame_t = observation.t_frame
        if observation.valid:
            try:
                normalized_error(observation, frame_size)
                if (type(observation.target_id) is not int or observation.target_id < 0
                        or not finite(observation.confidence) or not 0 <= observation.confidence <= 1):
                    raise ValueError("Invalid target identity or confidence")
            except (TypeError, ValueError):
                self._observation = None
                self._events.append("observation_rejected: malformed_target")
                return
        self._observation, self._frame_size = observation, frame_size

    def _fresh_target(self, now):
        target = self._observation
        return (target is not None and target.valid
                and now - target.t_frame <= self.config.observation_max_age + 1e-9
                and (self._locked_id is None or target.target_id == self._locked_id))

    def _receive_cue(self, now, cue):
        cfg = self.config
        while self._cue_history and now - self._cue_history[0].t > cfg.cue_max_age + 1e-9:
            self._cue_history.popleft()
        if cue is None:
            return None
        if not finite(cue.t) or cue.t > now + 1e-9 or cue.t <= self._epoch:
            self._cue_history.clear()
            self._events.append("cue_rejected: invalid_or_prestart_time")
            return None
        if self._last_cue_t is not None and cue.t <= self._last_cue_t:
            self._events.append("cue_rejected: duplicate_or_old")
            return None
        self._last_cue_t = cue.t
        if (not cue.valid or not finite(cue.azimuth_deg) or not finite(cue.quality)
                or not cfg.min_cue_quality <= cue.quality <= 1
                or now - cue.t > cfg.cue_max_age + 1e-9):
            self._cue_history.clear()
            self._events.append("cue_rejected: invalid_stale_or_low_quality")
            return None
        if not self.search_policy.accepts_uncertainty(cue):
            self._cue_history.clear()
            self._events.append("cue_rejected: missing_invalid_or_excessive_uncertainty")
            return None
        pan = (cfg.audio_sign * cue.azimuth_deg + cfg.audio_offset_deg + 180) % 360 - 180
        if not cfg.search_limits[0] <= pan <= cfg.search_limits[1]:
            self._cue_history.clear()
            self._events.append("cue_rejected: outside_search_sector")
            return None
        self._cue_history.append(cue)
        if len(self._cue_history) < 3:
            return None
        if any(angular_error_deg(a.azimuth_deg, b.azimuth_deg) > cfg.cue_consistency_deg
               for a, b in combinations(self._cue_history, 2)):
            self._events.append("cue_rejected: inconsistent_directions")
            return None
        self.accepted_cue = cue
        self._events.append("cue_accepted: shared_audio_gate")
        return pan  # Base-frame direction: NEVER add the current camera pan.

    def _move(self, now, joints):
        self.motion.slew(now, joints, self._goal)
        self.stop_confirmed = False
        if max(abs(joints.pan_deg - self._goal[0]), abs(joints.tilt_deg - self._goal[1])) <= self.config.settle_tolerance_deg:
            if self._settled_since is None:
                self._settled_since = now
            if now - self._settled_since >= self.config.settle_seconds - 1e-9:
                if self.state == State.HOMING:
                    self._start_acquisition(now, joints)
                else:
                    self.reset_vision()
                    self._observation = None
                    self._vision_epoch = now
                    self._last_frame_id = self._last_frame_t = None
                    self._dwell_until = now + self.config.dwell_seconds
                    self._transition(State.SEARCH, "view_settled")
                return
        else:
            self._settled_since = None
        if now >= self._motion_deadline - 1e-9:
            self._fault(now, "motion_timeout")

    def _search(self, now, joints):
        if self._fresh_target(now):
            self._locked_id = self._observation.target_id
            self._last_valid_t = self._observation.t_frame
            self._transition(State.TRACK, "m1_target_confirmed")
            self.motion.track(now, joints, self._observation, self._frame_size)
            self.stop_confirmed = False
            return
        self.motion.slew(now, joints, self._goal)
        self.stop_confirmed = False
        if now < self._dwell_until - 1e-9:
            return
        self._observed.append((joints.pan_deg - self.hfov_deg / 2, joints.pan_deg + self.hfov_deg / 2))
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

    def tick(self, now: float, *, cue: AcousticCue | None = None,
             observation: TargetObservation | None = None,
             frame_size: tuple[int, int] | None = None) -> SystemSnapshot:
        if not finite(now) or now < self._epoch or (self._last_tick is not None and now <= self._last_tick):
            self._fault(self._last_tick if self._last_tick is not None else self._epoch, "invalid_control_time")
            raise ValueError("Tick time must be finite, nonnegative and strictly increasing")
        gap = now - self._last_tick if self._last_tick is not None else 0.0
        self._last_tick = now
        try:
            joints = self._feedback(now)
            if self.state not in (State.STOPPED, State.LOST, State.FAULT) and gap > self.motion.config.max_tick_gap + 1e-9:
                self._fault(now, "control_loop_gap")
            if self.state in (State.STOPPED, State.LOST, State.FAULT):
                self._hold(now)
            else:
                self._receive_observation(now, observation, frame_size)
                if cue is not None and self.state != State.LISTEN:
                    self._events.append("cue_ignored: vision_only" if self.strategy == SearchStrategy.VISION_ONLY
                                        else "cue_ignored: not_listening")
                camera_age = now - (self._camera_frame_t if self._camera_frame_t is not None else self._epoch)
                if self.state != State.TRACK and camera_age > self.config.observation_max_age + 1e-9:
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
                            self._begin_move(now, joints, (clip(joints.pan_deg, self.config.search_limits), self.config.initial_tilt_deg))
                elif self.state == State.SEARCH:
                    self._search(now, joints)
                elif self.state == State.TRACK:
                    if self._fresh_target(now):
                        self._last_valid_t = self._observation.t_frame
                        self.reason = "tracking"
                        self.motion.track(now, joints, self._observation, self._frame_size)
                        self.stop_confirmed = False
                    else:
                        self.reason = "visual_missing_stale_or_wrong_id"
                        self._hold(now)
                        if self.stop_confirmed and now - self._last_valid_t >= self.config.loss_timeout - 1e-9:
                            self._transition(State.LOST, "visual_loss_timeout")
        except (OSError, ValueError) as error:
            self._fault(now, f"control_fault: {error}")
        except Exception:
            self._fault(now, "unexpected_control_error")
            raise
        snapshot = SystemSnapshot(float(now), self.state, self.reason, self._joints, self.motion.last_command,
                                  self.accepted_cue, self._observation, self._locked_id,
                                  now - self._observation.t_frame if self._observation else None,
                                  self.stop_confirmed, tuple(self._events), self.strategy,
                                  self._plan, self._goal, self._search_step)
        self._events.clear()
        return snapshot
