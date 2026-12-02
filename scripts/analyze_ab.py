#!/usr/bin/env python3
"""Paired Mode A (VISION_ONLY) vs Mode B (AUDIO_GUIDED) statistical analysis (v1.4.3 / 2209-A).

Implements the exact analysis plan from TÜBİTAK 2209-A Section 2.6 & Technical Design v1.4.3 Section 7:
  - Pairs trials by `condition_id` containing both VISION_ONLY (Mode A) and AUDIO_GUIDED (Mode B).
  - Retains ALL timed-out and failed trials (timeouts censored at shared budget, e.g. 15 s, and flagged).
  - Primary comparison: paired difference (Mode B - Mode A) in acquisition_time and pan_travel_deg:
      * median paired difference
      * 95% bootstrap confidence interval (deterministic seed)
      * Wilcoxon signed-rank test (alpha = 0.05)
  - Paired 15 s acquisition success rate: exact McNemar test.
  - Secondary / diagnostic metrics: Mode B cue_hit rate, fallback count, timeout counts,
    conditional success-only times, and DOA cue_error_deg summary.

Run:
  python scripts/analyze_ab.py runs/experiments/<run>/trials.csv
"""

import argparse
import csv
import json
from math import comb
from pathlib import Path
import sys

import numpy as np
from scipy.stats import wilcoxon


def _float_or_none(val) -> float | None:
    if val is None or str(val).strip() == "":
        return None
    return float(val)


def _int_or_none(val) -> int | None:
    if val is None or str(val).strip() == "":
        return None
    return int(float(val))


def bootstrap_median_ci(values: np.ndarray, *, n_resamples: int = 5000, alpha: float = 0.05, seed: int = 20261105) -> tuple[float, float]:
    """Deterministic percentile bootstrap CI for the median."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        raise ValueError("Cannot bootstrap an empty array")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    medians = np.median(arr[idx], axis=1)
    low, high = np.percentile(medians, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(low), float(high)


def exact_mcnemar_test(only_a: int, only_b: int) -> dict:
    """Two-sided exact McNemar test on discordant pairs (preferred for small N such as 15 pairs)."""
    n = only_a + only_b
    if n == 0:
        return {"discordant_pairs": 0, "only_a_success": 0, "only_b_success": 0, "p_value": 1.0}
    k = min(only_a, only_b)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    p_value = min(1.0, 2.0 * tail)
    return {
        "discordant_pairs": n,
        "only_a_success": only_a,
        "only_b_success": only_b,
        "p_value": float(p_value),
    }


def paired_wilcoxon_summary(diffs: np.ndarray, *, seed: int = 20261105) -> dict:
    """Compute median, mean, 95% bootstrap CI and Wilcoxon signed-rank p-value."""
    arr = np.asarray(diffs, dtype=float)
    ci_low, ci_high = bootstrap_median_ci(arr, seed=seed)
    nonzero = arr[np.abs(arr) > 1e-12]
    if len(nonzero) == 0:
        stat, p_val = 0.0, 1.0
    else:
        res = wilcoxon(nonzero, alternative="two-sided", zero_method="wilcox")
        stat, p_val = float(res.statistic), float(res.pvalue)
    return {
        "n_pairs": int(len(arr)),
        "median_diff_b_minus_a": float(np.median(arr)),
        "mean_diff_b_minus_a": float(np.mean(arr)),
        "bootstrap_95ci": [ci_low, ci_high],
        "wilcoxon_statistic": stat,
        "wilcoxon_p_value": p_val,
        "significant_alpha_0_05": bool(p_val < 0.05),
    }


def analyze_trials(csv_path: Path, *, default_timeout: float = 15.0, seed: int = 20261105) -> dict:
    """Load trials.csv and compute full paired Mode A vs Mode B statistical summary."""
    with Path(csv_path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("trials.csv contains no trial rows")

    by_condition: dict[str, dict[str, dict]] = {}
    for row in rows:
        cond = row.get("condition_id") or row.get("trial_id")
        strat = row["search_strategy"]
        if strat not in ("VISION_ONLY", "AUDIO_GUIDED"):
            raise ValueError(f"Unsupported strategy in trials.csv: {strat!r}; expected VISION_ONLY or AUDIO_GUIDED")
        by_condition.setdefault(cond, {})[strat] = row

    paired_keys = [k for k, pair in by_condition.items() if "VISION_ONLY" in pair and "AUDIO_GUIDED" in pair]
    unpaired_keys = [k for k in by_condition if k not in paired_keys]
    if not paired_keys:
        raise ValueError("No matched VISION_ONLY + AUDIO_GUIDED condition pairs found")

    time_diffs = []
    pan_diffs = []
    a_times_censored, b_times_censored = [], []
    a_times_success, b_times_success = [], []
    a_pan, b_pan = [], []
    both_ok = only_a = only_b = both_fail = 0
    a_timeouts = b_timeouts = 0
    b_cue_hits = b_fallbacks = 0
    b_cue_errors = []

    for key in sorted(paired_keys):
        row_a = by_condition[key]["VISION_ONLY"]
        row_b = by_condition[key]["AUDIO_GUIDED"]
        timeout_a = _float_or_none(row_a.get("acquisition_timeout_seconds")) or default_timeout
        timeout_b = _float_or_none(row_b.get("acquisition_timeout_seconds")) or default_timeout

        ok_a = row_a["outcome"] == "success"
        ok_b = row_b["outcome"] == "success"
        if ok_a and ok_b:
            both_ok += 1
        elif ok_a:
            only_a += 1
        elif ok_b:
            only_b += 1
        else:
            both_fail += 1

        if row_a["outcome"] == "timeout":
            a_timeouts += 1
        if row_b["outcome"] == "timeout":
            b_timeouts += 1

        t_a = _float_or_none(row_a.get("acquisition_time"))
        t_b = _float_or_none(row_b.get("acquisition_time"))
        ct_a = t_a if ok_a and t_a is not None else timeout_a
        ct_b = t_b if ok_b and t_b is not None else timeout_b
        a_times_censored.append(ct_a)
        b_times_censored.append(ct_b)
        time_diffs.append(ct_b - ct_a)
        if ok_a and t_a is not None:
            a_times_success.append(t_a)
        if ok_b and t_b is not None:
            b_times_success.append(t_b)

        p_a = _float_or_none(row_a.get("pan_travel_deg"))
        p_b = _float_or_none(row_b.get("pan_travel_deg"))
        if p_a is not None and p_b is not None:
            a_pan.append(p_a)
            b_pan.append(p_b)
            pan_diffs.append(p_b - p_a)

        if _int_or_none(row_b.get("cue_hit")) == 1:
            b_cue_hits += 1
        fb = _int_or_none(row_b.get("fallback_count"))
        if fb:
            b_fallbacks += fb
        ce = _float_or_none(row_b.get("cue_error_deg"))
        if ce is not None:
            b_cue_errors.append(ce)

    n = len(paired_keys)
    a_ok = both_ok + only_a
    b_ok = both_ok + only_b
    return {
        "source_csv": str(Path(csv_path).resolve()),
        "paired_conditions": n,
        "unpaired_conditions": unpaired_keys,
        "mode_a_vision_only": {
            "success_count": a_ok,
            "success_rate": a_ok / n,
            "timeout_count": a_timeouts,
            "median_censored_time_s": float(np.median(a_times_censored)),
            "conditional_success_median_time_s": float(np.median(a_times_success)) if a_times_success else None,
            "median_pan_travel_deg": float(np.median(a_pan)) if a_pan else None,
        },
        "mode_b_audio_guided": {
            "success_count": b_ok,
            "success_rate": b_ok / n,
            "timeout_count": b_timeouts,
            "cue_hit_count": b_cue_hits,
            "cue_hit_rate": b_cue_hits / n,
            "total_fallback_events": b_fallbacks,
            "median_censored_time_s": float(np.median(b_times_censored)),
            "conditional_success_median_time_s": float(np.median(b_times_success)) if b_times_success else None,
            "median_pan_travel_deg": float(np.median(b_pan)) if b_pan else None,
            "diagnostic_doa_error_deg": {
                "count": len(b_cue_errors),
                "median": float(np.median(b_cue_errors)) if b_cue_errors else None,
                "p90": float(np.percentile(b_cue_errors, 90)) if b_cue_errors else None,
                "max": float(np.max(b_cue_errors)) if b_cue_errors else None,
            },
        },
        "paired_acquisition_time_b_minus_a": paired_wilcoxon_summary(np.array(time_diffs), seed=seed),
        "paired_pan_travel_b_minus_a": paired_wilcoxon_summary(np.array(pan_diffs), seed=seed) if pan_diffs else None,
        "paired_success_mcnemar": {
            "both_success": both_ok,
            "both_fail": both_fail,
            **exact_mcnemar_test(only_a, only_b),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials_csv", type=Path, help="Path to trials.csv (or run directory containing trials.csv)")
    parser.add_argument("--output", type=Path, help="Optional JSON output file")
    parser.add_argument("--seed", type=int, default=20261105)
    args = parser.parse_args()
    try:
        target = args.trials_csv / "trials.csv" if args.trials_csv.is_dir() else args.trials_csv
        result = analyze_trials(target, seed=args.seed)
        text = json.dumps(result, indent=2) + "\n"
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(text)
        print(text)
        return 0
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
