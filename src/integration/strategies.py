"""Two-mode search strategy (Mode A: VISION_ONLY, Mode B: AUDIO_GUIDED) per v1.4.3.

Mode C / adaptive uncertainty-driven sector sizing and acoustic quality scores
are intentionally absent per Technical Design v1.4.3 and TÜBİTAK 2209-A scope.
"""

from dataclasses import dataclass
from enum import StrEnum

from src.audio.processor import AcousticCue
from src.control.config import finite

from .search import scan_positions


class SearchStrategy(StrEnum):
    VISION_ONLY = "VISION_ONLY"      # Mode A: systematic full-sector visual scan
    AUDIO_GUIDED = "AUDIO_GUIDED"    # Mode B: CNN + GCC-PHAT cue + fixed h local search


@dataclass(frozen=True)
class SearchPolicy:
    """Fixed local search half-width h for Mode B (never adapted by quality)."""

    cue_half_width_deg: float = 15.0

    def __post_init__(self) -> None:
        if not finite(self.cue_half_width_deg) or not 0.0 < self.cue_half_width_deg <= 180.0:
            raise ValueError("cue_half_width_deg must be finite and in (0, 180]")


@dataclass(frozen=True)
class SearchPlan:
    kind: str  # "initial" or "fallback"
    center_deg: float
    half_width_deg: float
    sector: tuple[float, float]
    grid_deg: tuple[float, ...]


def make_plan(
    strategy: SearchStrategy,
    policy: SearchPolicy,
    limits: tuple[float, float],
    hfov_deg: float,
    *,
    cue: AcousticCue | None = None,
    center_deg: float = 0.0,
    fallback: bool = False,
) -> SearchPlan:
    """Produce a nominal search sector and FOV-aware stop grid."""
    strategy = SearchStrategy(strategy)
    if fallback or strategy == SearchStrategy.VISION_ONLY:
        sector = limits
        half_width = (limits[1] - limits[0]) / 2.0
        center_deg = (limits[0] + limits[1]) / 2.0
    else:
        if cue is None or not cue.valid:
            raise ValueError("Mode B initial search requires a valid AcousticCue")
        half_width = policy.cue_half_width_deg
        if not finite(center_deg) or not limits[0] <= center_deg <= limits[1]:
            raise ValueError("Cue center must lie inside search limits")
        sector = (max(limits[0], center_deg - half_width), min(limits[1], center_deg + half_width))
    return SearchPlan(
        kind="fallback" if fallback else "initial",
        center_deg=float(center_deg),
        half_width_deg=float(half_width),
        sector=(float(sector[0]), float(sector[1])),
        grid_deg=scan_positions(sector, hfov_deg),
    )
