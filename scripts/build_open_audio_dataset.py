#!/usr/bin/env python3
"""Build a clean, deduplicated, session-grouped raw_metadata.csv from open audio datasets.

Combines three complementary open datasets stored under `data/raw/audio/`:
  1. Al-Emadi DroneAudioDataset (`al_emadi/`):
     - Uses ONLY original unmixed Bebop & Mambo drone clips (excludes `mixed_*` copies
       to avoid duplicate-source leakage; clean train-only noise/background mixing is
       performed inside `scripts/train_audio.py`).
     - Excludes the 10,000 ESC-50 slices in `unknown/` to avoid cross-dataset leakage
       with official ESC-50, keeping only Speech-Commands indoor/broadband noises
       (`white_noise`, `pink_noise`, `running_tap`, `exercise_bike`, `doing_the_dishes`,
       and a capped subset of `silence`).
  2. Svanstrom DroneDetectionThesis (`svanstrom/Data/Audio/`):
     - Outdoor real drone clips (`DRONE_*.wav`), outdoor background (`BACKGROUND_*.wav`),
       and outdoor rotorcraft hard negatives (`HELICOPTER_*.wav`) grouped into contiguous
       3-clip session blocks.
  3. Official ESC-50 (`esc50/`):
     - Stratified sample across all 50 categories grouped strictly by Freesound `src_file`
       so multiple takes (`A`, `B`, `C`) from the same source recording never split.
     - Acoustic look-alikes (helicopter, airplane, engine, chainsaw, vacuum_cleaner,
       washing_machine, hand_saw, wind, birds, insects, voices, sirens) are tagged as
       `hard_negative`; remaining classes are tagged as `ambient`.
     - Unselected ESC-50 clips can optionally be saved to a separate unseen-negative CSV
       for zero-shot false-positive stress testing.

Run:
  python scripts/build_open_audio_dataset.py
"""

import argparse
from collections import defaultdict
import csv
from datetime import date
import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]

ESC50_HARD_NEGATIVES = {
    "helicopter", "airplane", "engine", "chainsaw", "vacuum_cleaner",
    "washing_machine", "hand_saw", "wind", "chirping_birds", "insects",
    "siren", "car_horn", "train", "crow", "rain", "thunderstorm",
    "laughing", "coughing", "clapping", "footsteps",
}


def _natural_key(text: str) -> list:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def collect_al_emadi(root: Path, *, max_silence: int = 40, today: str) -> list[dict]:
    """Collect deduplicated original Al-Emadi drone clips + non-ESC-50 indoor/broadband noise."""
    binary = root / "Binary_Drone_Audio"
    yes_dir = binary / "yes_drone"
    unk_dir = binary / "unknown"
    if not yes_dir.is_dir() or not unk_dir.is_dir():
        raise FileNotFoundError(f"Expected Binary_Drone_Audio/{{yes_drone,unknown}} under {root}")

    rows: list[dict] = []
    # 1) Original unmixed Bebop & Mambo drone clips grouped into contiguous blocks
    by_family: dict[str, dict[str, list[Path]]] = defaultdict(lambda: defaultdict(list))
    for wav in sorted(yes_dir.glob("*.wav"), key=lambda p: _natural_key(p.name)):
        base = wav.stem.split("-")[0]
        if base.startswith("mixed_"):
            continue  # Skip pre-mixed copies of the original clips
        if base.startswith("B_"):
            fam = "bebop"
        elif base.startswith("Membo_"):
            fam = "mambo_a"
        elif base.startswith("extra_membo_"):
            fam = "mambo_b"
        else:
            fam = "other"
        by_family[fam][base].append(wav)

    for fam, bases_map in sorted(by_family.items()):
        ordered_bases = sorted(bases_map, key=_natural_key)
        block_size = 5 if fam == "bebop" else 6
        for idx, base in enumerate(ordered_bases):
            sess_id = f"al_emadi__{fam}_blk{idx // block_size:02d}"
            for wav in bases_map[base]:
                rows.append({
                    "file_path": str(wav.resolve()),
                    "label": "drone",
                    "session_id": sess_id,
                    "source": "AlEmadi_DroneAudio",
                    "license": "Al-Emadi Academic Research (non-commercial)",
                    "access_date": today,
                    "channel": "0",
                    "notes": f"orig_{fam}",
                })

    # 2) Non-ESC-50 indoor/broadband negatives (Speech Commands background + capped silence)
    non_esc_by_kind: dict[str, list[Path]] = defaultdict(list)
    for wav in sorted(unk_dir.glob("*.wav"), key=lambda p: _natural_key(p.name)):
        if re.match(r"^\d-\d+-[A-Z]-\d+", wav.stem):
            continue  # Exclude ESC-50 slices to prevent overlap with official ESC-50
        kind = re.sub(r"\d+.*$", "", wav.stem).strip("_") or "other"
        non_esc_by_kind[kind].append(wav)

    for kind, files in sorted(non_esc_by_kind.items()):
        if kind == "silence":
            # Take evenly spaced silence samples so silence doesn't overwhelm ambient training
            step = max(1, len(files) // max_silence)
            files = files[::step][:max_silence]
        block_size = max(1, len(files) // 4)
        label = "hard_negative" if kind in {"exercise_bike", "running_tap", "doing_the_dishes"} else "ambient"
        for idx, wav in enumerate(files):
            rows.append({
                "file_path": str(wav.resolve()),
                "label": label,
                "session_id": f"al_emadi_bg__{kind}_blk{idx // block_size:02d}",
                "source": "AlEmadi_IndoorNoise",
                "license": "SpeechCommands CC-BY-4.0 / Al-Emadi Academic",
                "access_date": today,
                "channel": "0",
                "notes": kind,
            })
    return rows


def collect_svanstrom(root: Path, *, today: str) -> list[dict]:
    """Collect Svanstrom outdoor Drone / Background / Helicopter WAVs in 3-clip session blocks."""
    audio_dir = root / "Data/Audio"
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"Expected Data/Audio under {root}")

    rows: list[dict] = []
    specs = (
        ("DRONE_", "drone", "outdoor_drone"),
        ("BACKGROUND_", "ambient", "outdoor_background"),
        ("HELICOPTER_", "hard_negative", "outdoor_helicopter"),
    )
    for prefix, label, note in specs:
        files = sorted(audio_dir.glob(f"{prefix}*.wav"), key=lambda p: _natural_key(p.name))
        if not files:
            raise FileNotFoundError(f"No {prefix}*.wav files found in {audio_dir}")
        for idx, wav in enumerate(files):
            rows.append({
                "file_path": str(wav.resolve()),
                "label": label,
                "session_id": f"svanstrom__{prefix.lower()}blk{idx // 3:02d}",
                "source": "Svanstrom_Outdoor",
                "license": "CC0-1.0",
                "access_date": today,
                "channel": "0",
                "notes": note,
            })
    return rows


def collect_esc50(
    root: Path,
    *,
    per_category: int = 8,
    hard_neg_per_category: int = 16,
    seed: int = 42,
    today: str,
) -> tuple[list[dict], list[dict]]:
    """Select a source-grouped subset of ESC-50 across all 50 classes, returning (selected, unseen)."""
    meta_csv = root / "meta/esc50.csv"
    audio_dir = root / "audio"
    if not meta_csv.is_file() or not audio_dir.is_dir():
        raise FileNotFoundError(f"Expected meta/esc50.csv and audio/ under {root}")

    by_cat_src: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    with meta_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            by_cat_src[row["category"]][row["src_file"]].append(row)

    rng = random.Random(seed)
    selected_rows: list[dict] = []
    unseen_rows: list[dict] = []
    selected_src_files: set[str] = set()

    # First pick whole src_file groups per category so takes of the same Freesound file stay together.
    for cat in sorted(by_cat_src):
        target_n = hard_neg_per_category if cat in ESC50_HARD_NEGATIVES else per_category
        srcs = sorted(by_cat_src[cat])
        rng.shuffle(srcs)
        picked: list[dict] = []
        for src in srcs:
            if len(picked) < target_n:
                picked.extend(by_cat_src[cat][src])
                selected_src_files.add(src)

    # Emit selected vs completely unseen (zero src_file overlap!) rows
    with meta_csv.open(newline="") as stream:
        for row in csv.DictReader(stream):
            wav = (audio_dir / row["filename"]).resolve()
            if not wav.is_file():
                continue
            cat = row["category"]
            label = "hard_negative" if cat in ESC50_HARD_NEGATIVES else "ambient"
            entry = {
                "file_path": str(wav),
                "label": label,
                "session_id": f"esc50__src_{row['src_file']}",
                "source": "ESC50",
                "license": "CC-BY-NC-3.0",
                "access_date": today,
                "channel": "0",
                "notes": cat,
            }
            if row["src_file"] in selected_src_files:
                selected_rows.append(entry)
            else:
                unseen_rows.append(entry)

    return selected_rows, unseen_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data/raw/audio")
    parser.add_argument("--output", type=Path, default=ROOT / "data/drone_audio/raw_metadata.csv")
    parser.add_argument("--unseen-esc50-output", type=Path, default=ROOT / "data/drone_audio/unseen_esc50_stress.csv")
    parser.add_argument("--esc50-per-category", type=int, default=8,
                        help="Target clips per ESC-50 ambient category")
    parser.add_argument("--esc50-hard-neg-per-category", type=int, default=16,
                        help="Target clips per ESC-50 hard-negative category (engines, vacuums, rotorcraft, wind)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        today = date.today().isoformat()
        rows: list[dict] = []
        rows.extend(collect_al_emadi(args.raw_root / "al_emadi", today=today))
        rows.extend(collect_svanstrom(args.raw_root / "svanstrom", today=today))
        esc_sel, esc_unseen = collect_esc50(
            args.raw_root / "esc50",
            per_category=args.esc50_per_category,
            hard_neg_per_category=args.esc50_hard_neg_per_category,
            seed=args.seed,
            today=today,
        )
        rows.extend(esc_sel)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(rows[0].keys())
        with args.output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        if esc_unseen:
            args.unseen_esc50_output.parent.mkdir(parents=True, exist_ok=True)
            with args.unseen_esc50_output.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(esc_unseen)

        by_src_lbl: dict[str, int] = defaultdict(int)
        for r in rows:
            by_src_lbl[f"{r['source']}:{r['label']}"] += 1
        summary = {
            "output": str(args.output.resolve()),
            "total_files": len(rows),
            "unique_sessions": len({r["session_id"] for r in rows}),
            "by_source_label": dict(sorted(by_src_lbl.items())),
            "unseen_esc50_stress_files": len(esc_unseen),
            "unseen_esc50_csv": str(args.unseen_esc50_output.resolve()),
        }
        print(json.dumps(summary, indent=2))
        return 0
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
