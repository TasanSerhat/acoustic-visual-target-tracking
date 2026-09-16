"""A small FOV-aware development scan, not the final A/B/C evaluation planner."""

from math import ceil


def scan_positions(sector: tuple[float, float], hfov_deg: float) -> tuple[float, ...]:
    """Cover a sector with uniform stops spaced at most 0.7 HFOV apart.

    One FOV needs one stop. HFOV is explicitly supplied: simulated now, measured
    later. Centres stay inside the sector; no assumed camera specification.
    """
    low, high = sector
    if hfov_deg >= high - low:
        return ((low + high) / 2,)
    left, right = low + hfov_deg / 2, high - hfov_deg / 2
    count = ceil((right - left) / (0.7 * hfov_deg)) + 1
    return tuple(left + i * (right - left) / (count - 1) for i in range(count))


def view_covered(pan: float, sector: tuple[float, float], hfov_deg: float,
                 observed: list[tuple[float, float]]) -> bool:
    low, high = max(sector[0], pan - hfov_deg / 2), min(sector[1], pan + hfov_deg / 2)
    cursor = low
    for start, end in sorted(observed):
        if end < cursor:
            continue
        if start > cursor + 1e-9:
            break
        cursor = max(cursor, end)
        if cursor >= high - 1e-9:
            return True
    return False


def next_scan_position(sector, hfov_deg, observed, current_pan):
    remaining = [p for p in scan_positions(sector, hfov_deg)
                 if not view_covered(p, sector, hfov_deg, observed)]
    if not remaining:
        return None
    nearest = min(abs(p - current_pan) for p in remaining)
    return min(p for p in remaining if abs(p - current_pan) <= nearest + 1e-9)
