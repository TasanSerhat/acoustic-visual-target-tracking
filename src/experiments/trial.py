"""Reusable acquisition trial around the existing M1/M2/control contracts."""

from dataclasses import asdict

from src.audio.processor import AcousticCue, angular_error_deg
from src.control.centering import MotionController
from src.control.config import finite
from src.control.pantilt import PanTilt
from src.integration.coordinator import Coordinator, State
from src.integration.strategies import SearchStrategy
from src.vision.target import TargetObservation

from .recording import ExperimentRun


class Trial:
    """Use as a context manager so success, timeout, errors and stop are recorded.

    Inputs and truth use the same clock. cue_truth_azimuth_deg is ground truth
    at cue.t in the base frame; truth_azimuth_deg is at the current tick. Supplying
    these separately avoids comparing a delayed cue against a moved target.
    Raw diagnostics may be asdict(AudioResult.estimate) plus stability; they are
    never interpreted as calibrated uncertainty here.
    """

    def __init__(self, run: ExperimentRun, trial_id: str, strategy: SearchStrategy, *,
                 adapter: PanTilt, reset_vision, reset_audio, condition_id: str,
                 start_time: float = 0.0, condition: dict | None = None):
        if not finite(start_time) or start_time < 0:
            raise ValueError("A finite, nonnegative common start time is required")
        if not isinstance(condition_id, str) or not condition_id:
            raise ValueError("condition_id must identify the matched experimental condition")
        self.run, self.trial_id, self.strategy = run, trial_id, SearchStrategy(strategy)
        self.condition_id, self.condition = condition_id, condition
        self.start_time = self.now = start_time
        p = run.protocol
        self.coordinator = Coordinator(MotionController(adapter, p.control), p.integration,
                                       hfov_deg=p.hfov_deg, reset_vision=reset_vision, reset_audio=reset_audio,
                                       strategy=self.strategy, search_policy=p.search)
        self.snapshot = None
        self.acquired_at = self.ended_at = None
        self.pan_travel = 0.0
        self.acquisition_pan_travel = None
        self._last_pan = self._last_feedback_t = None
        self.initial_plan = self.accepted_cue = None
        self.doa_error = self.sector_miss = None
        self.fallbacks = self.rejections = self.steps = 0
        self.initial_steps = 0
        self.missing_feedback = 0
        self.finished = False
        self.summary = None

    def _emit(self, kind, **fields):
        self.run.emit({"type": kind, "trial_id": self.trial_id, "strategy": str(self.strategy),
                       "condition_id": self.condition_id, "t": self.now, **fields})

    def _measure_pan(self, joints):
        p = self.run.protocol
        if (joints is None or not joints.connected
                or not all(finite(x) for x in (joints.pan_deg, joints.tilt_deg, joints.t))
                or not 0 <= joints.t <= self.now + 1e-9
                or self.now - joints.t > p.integration.feedback_max_age + 1e-9
                or not p.control.pan_limits[0] <= joints.pan_deg <= p.control.pan_limits[1]
                or not p.control.tilt_limits[0] <= joints.tilt_deg <= p.control.tilt_limits[1]):
            self.missing_feedback += 1
            return
        if self._last_feedback_t is not None and joints.t <= self._last_feedback_t:
            return
        if self._last_pan is not None:
            self.pan_travel += abs(joints.pan_deg - self._last_pan)
        self._last_pan, self._last_feedback_t = joints.pan_deg, joints.t

    def __enter__(self):
        self.run.begin(self.trial_id)
        try:
            self._emit("trial_start", condition=self.condition, acquisition_timeout=self.run.protocol.integration.acquisition_timeout)
            joints = self.coordinator.motion.read_state(self.now)
            self._measure_pan(joints)
            self._emit("initial_feedback", joints=joints)
            self.coordinator.start(self.now, prepared=True)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def tick(self, now: float, *, cue: AcousticCue | None = None,
             observation: TargetObservation | None = None, frame_size=None,
             acoustic_diagnostics: dict | None = None,
             truth_azimuth_deg: float | None = None, cue_truth_azimuth_deg: float | None = None):
        if self.finished:
            raise ValueError("Trial is finished")
        if not finite(now) or now < self.now:
            raise ValueError("Trial clock must be finite and nondecreasing")
        for truth in (truth_azimuth_deg, cue_truth_azimuth_deg):
            if truth is not None and not finite(truth):
                raise ValueError("Available ground truth must be finite")
        self.now = now
        input_doa_error = None
        if cue is not None and finite(cue.azimuth_deg) and cue_truth_azimuth_deg is not None:
            cfg = self.run.protocol.integration
            input_doa_error = angular_error_deg(cfg.audio_sign * cue.azimuth_deg + cfg.audio_offset_deg,
                                               cue_truth_azimuth_deg)
        # Write the packet before processing it; malformed/rejected input remains visible.
        self._emit("input", cue=cue, acoustic_diagnostics=acoustic_diagnostics,
                   observation=observation, frame_size=frame_size,
                   truth_azimuth_deg=truth_azimuth_deg, cue_truth_azimuth_deg=cue_truth_azimuth_deg,
                   absolute_doa_error_deg=input_doa_error)
        snapshot = self.coordinator.tick(now, cue=cue, observation=observation, frame_size=frame_size)
        self.snapshot = snapshot
        self._measure_pan(snapshot.joints)
        self.fallbacks += sum(e.startswith("fallback:") for e in snapshot.events)
        self.rejections += sum(e.startswith("cue_rejected:") for e in snapshot.events)
        self.steps = snapshot.search_step
        if snapshot.search_plan is not None and snapshot.search_plan.kind == "initial":
            self.initial_steps = snapshot.search_step
        if self.initial_plan is None and snapshot.search_plan is not None:
            self.initial_plan = snapshot.search_plan
            if truth_azimuth_deg is not None:
                truth = (truth_azimuth_deg + 180) % 360 - 180
                self.sector_miss = not self.initial_plan.sector[0] <= truth <= self.initial_plan.sector[1]
        if self.accepted_cue is None and snapshot.accepted_cue is not None:
            self.accepted_cue = snapshot.accepted_cue
            if cue_truth_azimuth_deg is not None and cue is not None and cue.t == self.accepted_cue.t:
                self.doa_error = input_doa_error
        if self.acquired_at is None and snapshot.state == State.TRACK:
            self.acquired_at = now
            self.acquisition_pan_travel = self.pan_travel
        if self.ended_at is None and snapshot.state in (State.TRACK, State.LOST, State.FAULT, State.STOPPED):
            self.ended_at = now
        self._emit("tick", snapshot=asdict(snapshot), cumulative_pan_travel_deg=self.pan_travel)
        return snapshot

    def finish(self, *, error: str | None = None):
        if self.finished:
            return self.summary
        state = self.coordinator.state
        reason = self.coordinator.reason
        self.coordinator.stop(self.now)
        self._emit("trial_stop", stop_confirmed=self.coordinator.stop_confirmed,
                   final_state=str(self.coordinator.state))
        timeout = self.acquired_at is None and reason == "acquisition_timeout"
        success = self.acquired_at is not None
        aborted = not success and state not in (State.LOST, State.FAULT)
        elapsed = (self.ended_at if self.ended_at is not None else self.now) - self.start_time
        acquisition_time = self.acquired_at - self.start_time if success else None
        cue, plan = self.accepted_cue, self.initial_plan
        self.summary = {
            "trial_id": self.trial_id, "condition_id": self.condition_id, "strategy": str(self.strategy),
            "start_t": self.start_time, "end_t": self.now,
            "acquisition_success": success, "timeout": timeout,
            "outcome": "error" if error else "success" if success else "timeout" if timeout else "aborted" if aborted else "failure",
            "failure_reason": error or (None if success else f"caller_ended_trial: {reason}" if aborted else reason),
            "acquisition_time_seconds": acquisition_time, "acquisition_elapsed_seconds": elapsed,
            "acquisition_timeout_seconds": self.run.protocol.integration.acquisition_timeout,
            # Explicit failure-at-budget cost; raw outcome/elapsed remain available
            # for a later predeclared censoring/exclusion/statistical procedure.
            "budget_penalized_cost_seconds": (acquisition_time if success else self.run.protocol.integration.acquisition_timeout),
            "acquisition_pan_travel_deg": self.acquisition_pan_travel if success else self.pan_travel,
            "total_pan_travel_deg": self.pan_travel,
            "acoustic_azimuth_deg": cue.azimuth_deg if cue else None,
            "acoustic_quality": cue.quality if cue else None,
            "supplied_uncertainty_deg": cue.uncertainty_deg if cue else None,
            "search_half_width_deg": plan.half_width_deg if plan else None,
            "sector_low_deg": plan.sector[0] if plan else None,
            "sector_high_deg": plan.sector[1] if plan else None,
            "initial_plan_kind": plan.kind if plan else None,
            "absolute_doa_error_deg": self.doa_error, "sector_miss": self.sector_miss,
            "search_steps": self.steps, "fallback_count": self.fallbacks, "retry_count": 0,
            "initial_search_steps": self.initial_steps,
            "rejected_cue_count": self.rejections, "missing_feedback_samples": self.missing_feedback,
            "pan_travel_complete": self.missing_feedback == 0,
            "terminal_state": str(state), "terminal_reason": reason,
            "exit_stop_confirmed": self.coordinator.stop_confirmed,
        }
        self.run.complete(self.summary)
        self.finished = True
        return self.summary

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.finish(error=f"{exc_type.__name__}: {exc_value}" if exc_type else None)
        except BaseException as cleanup_error:
            if exc_value is None:
                raise
            exc_value.add_note(f"Trial cleanup also failed: {cleanup_error}")
