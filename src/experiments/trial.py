"""Reusable Mode A / Mode B acquisition trial producing v1.4.3 trials.csv records."""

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
    """Use as a context manager so success, timeout, errors and stop are always recorded."""

    def __init__(
        self,
        run: ExperimentRun,
        trial_id: str,
        strategy: SearchStrategy,
        *,
        adapter: PanTilt,
        reset_vision,
        reset_audio,
        condition_id: str,
        start_time: float = 0.0,
        condition: dict | None = None,
    ):
        if not finite(start_time) or start_time < 0:
            raise ValueError("A finite, nonnegative common start time is required")
        if not isinstance(condition_id, str) or not condition_id:
            raise ValueError("condition_id must identify the matched experimental condition")
        self.run = run
        self.trial_id = trial_id
        self.strategy = SearchStrategy(strategy)
        self.condition_id = condition_id
        self.condition = condition
        self.start_time = self.now = float(start_time)
        p = run.protocol
        self.coordinator = Coordinator(
            MotionController(adapter, p.control),
            p.integration,
            hfov_deg=p.hfov_deg,
            vfov_deg=p.vfov_deg,
            reset_vision=reset_vision,
            reset_audio=reset_audio,
            strategy=self.strategy,
            search_policy=p.search,
        )
        self.snapshot = None
        self.acquired_at: float | None = None
        self.ended_at: float | None = None
        self.pan_travel = 0.0
        self.acquisition_pan_travel: float | None = None
        self._last_pan: float | None = None
        self._last_feedback_t: float | None = None
        self.initial_plan = None
        self.accepted_cue: AcousticCue | None = None
        self.cue_error_deg: float | None = None
        self.cue_hit: int | None = None if self.strategy == SearchStrategy.VISION_ONLY else 0
        self.fallbacks = 0
        self.rejections = 0
        self.steps = 0
        self.missing_feedback = 0
        self._track_ticks = 0
        self._track_valid_ticks = 0
        self.finished = False
        self.summary: dict | None = None

    def _emit(self, kind: str, **fields) -> None:
        self.run.emit({
            "type": kind,
            "trial_id": self.trial_id,
            "search_strategy": str(self.strategy),
            "condition_id": self.condition_id,
            "t": self.now,
            **fields,
        })

    def _measure_pan(self, joints) -> None:
        p = self.run.protocol
        if (joints is None or not joints.connected
                or not all(finite(x) for x in (joints.pan_deg, joints.tilt_deg, joints.t))
                or not 0.0 <= joints.t <= self.now + 1e-9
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

    def __enter__(self) -> "Trial":
        self.run.begin(self.trial_id)
        try:
            self._emit("trial_start", condition=self.condition,
                       acquisition_timeout=self.run.protocol.integration.acquisition_timeout)
            joints = self.coordinator.motion.read_state(self.now)
            self._measure_pan(joints)
            self._emit("initial_feedback", joints=joints)
            self.coordinator.start(self.now, prepared=True)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def tick(
        self,
        now: float,
        *,
        cue: AcousticCue | None = None,
        observation: TargetObservation | None = None,
        acoustic_diagnostics: dict | None = None,
        truth_azimuth_deg: float | None = None,
        cue_truth_azimuth_deg: float | None = None,
    ):
        if self.finished:
            raise ValueError("Trial is finished")
        if not finite(now) or now < self.now:
            raise ValueError("Trial clock must be finite and nondecreasing")
        for truth in (truth_azimuth_deg, cue_truth_azimuth_deg):
            if truth is not None and not finite(truth):
                raise ValueError("Available ground truth must be finite")
        self.now = float(now)
        input_doa_error = None
        if cue is not None and cue.azimuth_deg is not None and finite(cue.azimuth_deg) and cue_truth_azimuth_deg is not None:
            cfg = self.run.protocol.integration
            input_doa_error = angular_error_deg(
                cfg.audio_sign * cue.azimuth_deg + cfg.audio_offset_deg,
                cue_truth_azimuth_deg,
            )
        self._emit(
            "input",
            cue=cue,
            acoustic_diagnostics=acoustic_diagnostics,
            observation=observation,
            truth_azimuth_deg=truth_azimuth_deg,
            cue_truth_azimuth_deg=cue_truth_azimuth_deg,
            cue_error_deg=input_doa_error,
        )
        snapshot = self.coordinator.tick(now, cue=cue, observation=observation)
        self.snapshot = snapshot
        self._measure_pan(snapshot.joints)
        self.fallbacks += sum(e.startswith("fallback:") for e in snapshot.events)
        self.rejections += sum(e.startswith("cue_rejected:") for e in snapshot.events)
        self.steps = snapshot.search_step
        if self.initial_plan is None and snapshot.search_plan is not None:
            self.initial_plan = snapshot.search_plan
        if self.accepted_cue is None and snapshot.accepted_cue is not None:
            self.accepted_cue = snapshot.accepted_cue
            if cue_truth_azimuth_deg is not None and cue is not None and cue.t_end == self.accepted_cue.t_end:
                self.cue_error_deg = input_doa_error
        if self.acquired_at is None and snapshot.state == State.TRACK:
            self.acquired_at = now
            self.acquisition_pan_travel = self.pan_travel
            if self.strategy == SearchStrategy.AUDIO_GUIDED:
                self.cue_hit = 1 if snapshot.cue_hit else 0
        if snapshot.state == State.TRACK:
            self._track_ticks += 1
            if snapshot.target is not None and snapshot.target.valid:
                self._track_valid_ticks += 1
        if self.ended_at is None and snapshot.state in (State.TRACK, State.LOST, State.FAULT, State.STOPPED):
            self.ended_at = now
        self._emit("tick", snapshot=asdict(snapshot), cumulative_pan_travel_deg=self.pan_travel)
        return snapshot

    def finish(self, *, error: str | None = None) -> dict:
        if self.finished:
            assert self.summary is not None
            return self.summary
        state = self.coordinator.state
        reason = self.coordinator.reason
        self.coordinator.stop(self.now)
        self._emit("trial_stop", stop_confirmed=self.coordinator.stop_confirmed,
                   final_state=str(self.coordinator.state))
        timeout = self.acquired_at is None and reason == "acquisition_timeout"
        success = self.acquired_at is not None
        aborted = not success and state not in (State.LOST, State.FAULT)
        acquisition_time = (self.acquired_at - self.start_time) if success else None
        timeout_budget = self.run.protocol.integration.acquisition_timeout
        cue = self.accepted_cue if self.strategy == SearchStrategy.AUDIO_GUIDED else None
        track_coverage = (self._track_valid_ticks / self._track_ticks) if self._track_ticks > 0 else None

        # Exact Technical Design v1.4.3 trials.csv columns (Mode A leaves cue fields null).
        self.summary = {
            "trial_id": self.trial_id,
            "condition_id": self.condition_id,
            "search_strategy": str(self.strategy),
            "t_start": cue.t_start if cue else None,
            "t_end": cue.t_end if cue else None,
            "drone_prob": cue.drone_prob if cue else None,
            "azimuth_deg": cue.azimuth_deg if cue else None,
            "valid_pairs": cue.valid_pairs if cue else None,
            "rank": cue.rank if cue else None,
            "condition": cue.condition if cue else None,
            "residual_samples": cue.residual_samples if cue else None,
            "cue_hit": self.cue_hit if self.strategy == SearchStrategy.AUDIO_GUIDED else None,
            "acquisition_start": self.start_time,
            "acquisition_end": self.acquired_at,
            "acquisition_time": acquisition_time,
            "pan_travel_deg": self.acquisition_pan_travel if success else self.pan_travel,
            "total_pan_travel_deg": self.pan_travel,
            "measured_hfov_deg": self.run.protocol.hfov_deg,
            "outcome": "error" if error else "success" if success else "timeout" if timeout else "aborted" if aborted else "failure",
            "failure_reason": error or (None if success else f"caller_ended_trial: {reason}" if aborted else reason),
            "cue_error_deg": self.cue_error_deg if self.strategy == SearchStrategy.AUDIO_GUIDED else None,
            "fallback_count": self.fallbacks,
            "search_point_count": self.steps,
            "target_track_coverage": track_coverage,
            "timeout": timeout,
            "acquisition_timeout_seconds": timeout_budget,
            "censored_acquisition_time": acquisition_time if success else timeout_budget,
            "rejected_cue_count": self.rejections,
            "missing_feedback_samples": self.missing_feedback,
            "pan_travel_complete": self.missing_feedback == 0,
            "terminal_state": str(state),
            "terminal_reason": reason,
            "exit_stop_confirmed": self.coordinator.stop_confirmed,
        }
        self.run.complete(self.summary)
        self.finished = True
        return self.summary

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            self.finish(error=f"{exc_type.__name__}: {exc_value}" if exc_type else None)
        except BaseException as cleanup_error:
            if exc_value is None:
                raise
            exc_value.add_note(f"Trial cleanup also failed: {cleanup_error}")
