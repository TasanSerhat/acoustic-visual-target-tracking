"""A/B/C differ only in cue use and initial sector extent, not control behavior."""

from dataclasses import dataclass, field
from enum import StrEnum

from src.audio.processor import AcousticCue
from src.control.config import clip, finite

from .search import scan_positions


class SearchStrategy(StrEnum):
    VISION_ONLY = "VISION_ONLY"
    AUDIO_FIXED = "AUDIO_FIXED"
    AUDIO_ADAPTIVE = "AUDIO_ADAPTIVE"


@dataclass(frozen=True)
class ExtentRule:
    """Explicit engineering policy, NOT a quality-to-uncertainty calibration.

    This small callable is the replacement boundary for a later extent policy.
    A supplied uncertainty is already in degrees; quality is never converted.
    """

    scale: float = 1.0
    margin_deg: float = 0.0
    minimum_deg: float = 0.0
    maximum_deg: float = 60.0

    def __post_init__(self):
        if (not all(finite(x) for x in (self.scale, self.margin_deg, self.minimum_deg, self.maximum_deg))
                or self.scale <= 0 or self.margin_deg < 0
                or not 0 <= self.minimum_deg <= self.maximum_deg <= 180):
            raise ValueError("Invalid uncertainty-to-extent rule")

    def __call__(self, uncertainty_deg: float) -> float:
        if not finite(uncertainty_deg) or not 0 <= uncertainty_deg <= 180:
            raise ValueError("Supplied uncertainty must be finite and in [0, 180] degrees")
        return clip(self.scale * uncertainty_deg + self.margin_deg,
                    (self.minimum_deg, self.maximum_deg))


@dataclass(frozen=True)
class SearchPolicy:
    # Deliberately required: there is no hard-coded scientific fixed baseline.
    fixed_half_width_deg: float
    adaptive_extent: ExtentRule = field(default_factory=ExtentRule)
    require_uncertainty: bool = True
    max_uncertainty_deg: float = 180.0

    def __post_init__(self):
        if not finite(self.fixed_half_width_deg) or not 0 < self.fixed_half_width_deg <= 180:
            raise ValueError("fixed_half_width_deg must be in (0, 180]")
        if type(self.require_uncertainty) is not bool:
            raise ValueError("require_uncertainty must be boolean")
        if not finite(self.max_uncertainty_deg) or not 0 <= self.max_uncertainty_deg <= 180:
            raise ValueError("max_uncertainty_deg must be in [0, 180]")
        if not isinstance(self.adaptive_extent, ExtentRule):
            raise ValueError("An explicit ExtentRule is required")

    def accepts_uncertainty(self, cue: AcousticCue) -> bool:
        if cue.uncertainty_deg is None:
            return not self.require_uncertainty
        return finite(cue.uncertainty_deg) and 0 <= cue.uncertainty_deg <= self.max_uncertainty_deg


@dataclass(frozen=True)
class SearchPlan:
    kind: str
    center_deg: float
    half_width_deg: float
    sector: tuple[float, float]
    grid_deg: tuple[float, ...]


def make_plan(strategy: SearchStrategy, policy: SearchPolicy, limits: tuple[float, float],
              hfov_deg: float, *, cue: AcousticCue | None = None,
              center_deg: float = 0.0, fallback: bool = False) -> SearchPlan:
    """Nominal sector/grid; actual chosen viewpoints are reported by the coordinator.

    FOV can extend outside the sector. Sector miss therefore does not imply that
    acquisition must fail. Clipping changes sector endpoints, not the requested h.
    """
    strategy = SearchStrategy(strategy)
    if fallback or strategy == SearchStrategy.VISION_ONLY:
        sector = limits
        half_width = (limits[1] - limits[0]) / 2
        center_deg = (limits[0] + limits[1]) / 2
    else:
        if cue is None or not policy.accepts_uncertainty(cue):
            raise ValueError("Audio search requires a usable cue with the shared uncertainty policy")
        half_width = (policy.fixed_half_width_deg if strategy == SearchStrategy.AUDIO_FIXED
                      else policy.adaptive_extent(cue.uncertainty_deg))
        if not finite(center_deg) or not limits[0] <= center_deg <= limits[1]:
            raise ValueError("Cue center must lie inside search limits")
        sector = (max(limits[0], center_deg - half_width), min(limits[1], center_deg + half_width))
    return SearchPlan("fallback" if fallback else "initial", center_deg, half_width,
                      sector, scan_positions(sector, hfov_deg))
