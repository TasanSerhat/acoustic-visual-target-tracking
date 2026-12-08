#!/usr/bin/env python3
"""Build a clean, session-disjoint vision metadata CSV from Svanstrom Video_V + pathikg Parquet shards.

Combines two complementary open-source datasets under `data/raw/`:
  1. Svanstrom DroneDetectionThesis (`data/raw/audio/svanstrom/Data/Video_V/`, CC0-1.0):
     - All 114 outdoor DRONE videos decoded via `mcos-decoder` (sampled at stride to avoid
       near-duplicate consecutive frames) -> single-class `0 = drone`.
     - All 171 outdoor BIRD (51), AIRPLANE (59), and HELICOPTER (61) videos sampled on frames
       where the distractor is actually present -> empty-label hard negatives (`label_path=""`).
     - Grouped in contiguous 2-video blocks per class and stratified 70/15/15 across
       `train / val / test` so adjacent clips never leak across splits.
  2. pathikg/drone-detection-dataset (`data/raw/vision/pathikg/*.parquet`, MIT):
     - Diverse multi-model close/mid-range drones (`train-*.parquet` split by contiguous
       100-frame blocks into `train` 85% / `val` 15%; `test-*.parquet` strictly kept in `test`).
     - Subsampled at `--pathikg-stride` (default 3) to avoid redundant consecutive video frames.

Run:
  python scripts/build_open_vision_dataset.py
  python scripts/prepare_dataset.py vision data/drone_vision/raw_metadata.csv --output data/drone_vision/yolo
"""

import argparse
import csv
from datetime import date
import json
from pathlib import Path
import random
import re
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_dataset import assign_session_splits, verify_no_session_leakage


def _natural_key(text: str) -> list:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", text)]


def _coco_box_to_yolo(x: float, y: float, w: float, h: float, img_w: float, img_h: float) -> str | None:
    if w < 2.0 or h < 2.0 or img_w <= 0 or img_h <= 0:
        return None
    x1 = max(0.0, min(img_w, x))
    y1 = max(0.0, min(img_h, y))
    x2 = max(0.0, min(img_w, x + w))
    y2 = max(0.0, min(img_h, y + h))
    bw, bh = x2 - x1, y2 - y1
    if bw < 2.0 or bh < 2.0:
        return None
    xc = (x1 + bw / 2.0) / img_w
    yc = (y1 + bh / 2.0) / img_h
    return f"0 {xc:.6f} {yc:.6f} {bw / img_w:.6f} {bh / img_h:.6f}"


def extract_svanstrom_visible(
    video_dir: Path,
    out_root: Path,
    *,
    drone_stride: int = 12,
    hard_neg_frames_per_video: int = 8,
    seed: int = 42,
    today: str,
) -> list[dict]:
    """Extract frames and YOLO labels from Svanstrom Video_V MP4 + MATLAB .mat files."""
    from mcos_decoder import load_groundtruth

    if not video_dir.is_dir():
        raise FileNotFoundError(f"Svanstrom Video_V directory not found: {video_dir}")

    img_out = out_root / "images"
    lbl_out = out_root / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    specs = (
        ("V_DRONE_", True, "svanstrom_drone"),
        ("V_BIRD_", False, "svanstrom_bird_hardneg"),
        ("V_AIRPLANE_", False, "svanstrom_airplane_hardneg"),
        ("V_HELICOPTER_", False, "svanstrom_helicopter_hardneg"),
    )

    for offset, (prefix, is_drone, note) in enumerate(specs):
        mp4s = sorted(video_dir.glob(f"{prefix}*.mp4"), key=lambda p: _natural_key(p.name))
        if not mp4s:
            raise FileNotFoundError(f"No {prefix}*.mp4 files in {video_dir}")

        # Group contiguous 2-video pairs into one session block for conservative leakage protection
        video_sessions = [f"svanstrom__{prefix.lower()}blk{idx // 2:03d}" for idx in range(len(mp4s))]
        split_map = assign_session_splits(
            video_sessions, train_ratio=0.70, val_ratio=0.15, eval_split_name="test", seed=seed + offset,
        )

        for idx, mp4 in enumerate(mp4s):
            mat = video_dir / f"{mp4.stem}_LABELS.mat"
            if not mat.is_file():
                continue
            boxes = load_groundtruth(str(mat))
            valid_indices = [i for i, b in enumerate(boxes) if b is not None]
            if not valid_indices:
                continue

            if is_drone:
                selected = set(valid_indices[::drone_stride])
            else:
                step = max(1, len(valid_indices) // hard_neg_frames_per_video)
                selected = set(valid_indices[::step][:hard_neg_frames_per_video])

            cap = cv2.VideoCapture(str(mp4))
            img_w = float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            img_h = float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            sess_id = video_sessions[idx]
            split = split_map[sess_id]
            frame_idx = 0
            max_sel = max(selected)
            while frame_idx <= max_sel:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx in selected:
                    stem = f"{mp4.stem}_f{frame_idx:04d}"
                    img_path = img_out / f"{stem}.jpg"
                    lbl_str = ""
                    if is_drone:
                        bx, by, bw, bh = boxes[frame_idx]
                        yolo_line = _coco_box_to_yolo(float(bx), float(by), float(bw), float(bh), img_w, img_h)
                        if yolo_line is None:
                            frame_idx += 1
                            continue
                        lbl_path = lbl_out / f"{stem}.txt"
                        lbl_path.write_text(yolo_line + "\n")
                        lbl_str = str(lbl_path.resolve())
                    if not img_path.is_file():
                        cv2.imwrite(str(img_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    rows.append({
                        "image_path": str(img_path.resolve()),
                        "label_path": lbl_str,
                        "session_id": sess_id,
                        "split": split,
                        "source": "Svanstrom_VideoV",
                        "license": "CC0-1.0",
                        "access_date": today,
                        "notes": note,
                    })
                frame_idx += 1
            cap.release()
    return rows


def extract_pathikg_parquet(
    parquet_dir: Path,
    out_root: Path,
    *,
    stride: int = 3,
    block_size: int = 100,
    val_ratio: float = 0.15,
    seed: int = 42,
    today: str,
) -> list[dict]:
    """Extract images & YOLO labels from downloaded pathikg/drone-detection-dataset Parquet shards."""
    import pyarrow.parquet as pq

    shards = sorted(parquet_dir.glob("*.parquet"))
    if not shards:
        return []

    img_out = out_root / "images"
    lbl_out = out_root / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    train_records: list[tuple[str, dict]] = []
    test_rows: list[dict] = []

    for shard in shards:
        is_test = shard.name.startswith("test-")
        shard_tag = shard.stem.replace("-", "_")
        table = pq.read_table(shard, columns=["width", "height", "objects", "image", "image_id"])
        # Sort rows by natural filename order so contiguous frames stay grouped in blocks
        paths = [table["image"][i].as_py().get("path", f"img_{i}") for i in range(table.num_rows)]
        order = sorted(range(table.num_rows), key=lambda i: _natural_key(paths[i]))

        for pos, row_idx in enumerate(order):
            if pos % stride != 0:
                continue
            img_w = float(table["width"][row_idx].as_py())
            img_h = float(table["height"][row_idx].as_py())
            objs = table["objects"][row_idx].as_py()
            img_struct = table["image"][row_idx].as_py()
            img_bytes = img_struct["bytes"]
            orig_name = Path(img_struct.get("path") or f"row_{row_idx}.jpg").stem

            yolo_lines = []
            for box in objs.get("bbox", ()):
                if len(box) >= 4:
                    line = _coco_box_to_yolo(float(box[0]), float(box[1]), float(box[2]), float(box[3]), img_w, img_h)
                    if line is not None:
                        yolo_lines.append(line)
            if not yolo_lines:
                continue

            stem = f"{shard_tag}_{orig_name}_{row_idx:05d}"
            img_path = img_out / f"{stem}.jpg"
            lbl_path = lbl_out / f"{stem}.txt"
            if not img_path.is_file():
                img_path.write_bytes(img_bytes)
            lbl_path.write_text("\n".join(yolo_lines) + "\n")

            sess_id = f"pathikg__{shard_tag}_blk{pos // block_size:04d}"
            entry = {
                "image_path": str(img_path.resolve()),
                "label_path": str(lbl_path.resolve()),
                "session_id": sess_id,
                "split": "test" if is_test else "",
                "source": "pathikg_DroneDetection",
                "license": "MIT",
                "access_date": today,
                "notes": "maciullo_test" if is_test else "maciullo_train",
            }
            if is_test:
                test_rows.append(entry)
            else:
                train_records.append((sess_id, entry))

    # Split pathikg train blocks cleanly into train (85%) and val (15%)
    train_val_rows: list[dict] = []
    if train_records:
        unique_blocks = sorted({s for s, _ in train_records})
        rng = random.Random(seed + 100)
        shuffled = list(unique_blocks)
        rng.shuffle(shuffled)
        n_val = max(1, round(len(shuffled) * val_ratio))
        val_blocks = set(shuffled[:n_val])
        for sess_id, entry in train_records:
            entry["split"] = "val" if sess_id in val_blocks else "train"
            train_val_rows.append(entry)

    return train_val_rows + test_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svanstrom-dir", type=Path, default=ROOT / "data/raw/audio/svanstrom/Data/Video_V")
    parser.add_argument("--pathikg-dir", type=Path, default=ROOT / "data/raw/vision/pathikg")
    parser.add_argument("--extract-dir", type=Path, default=ROOT / "data/drone_vision/extracted")
    parser.add_argument("--output", type=Path, default=ROOT / "data/drone_vision/raw_metadata.csv")
    parser.add_argument("--svanstrom-drone-stride", type=int, default=12)
    parser.add_argument("--svanstrom-hardneg-per-video", type=int, default=8)
    parser.add_argument("--pathikg-stride", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        today = date.today().isoformat()
        print("1/2 Extracting Svanstrom Video_V (drones + bird/airplane/helicopter hard negatives)...")
        svan_rows = extract_svanstrom_visible(
            args.svanstrom_dir,
            args.extract_dir / "svanstrom",
            drone_stride=args.svanstrom_drone_stride,
            hard_neg_frames_per_video=args.svanstrom_hardneg_per_video,
            seed=args.seed,
            today=today,
        )
        print(f"    -> extracted {len(svan_rows)} Svanstrom frames.")

        print("2/2 Extracting pathikg Parquet shards...")
        pat_rows = extract_pathikg_parquet(
            args.pathikg_dir,
            args.extract_dir / "pathikg",
            stride=args.pathikg_stride,
            seed=args.seed,
            today=today,
        )
        print(f"    -> extracted {len(pat_rows)} pathikg frames.")

        rows = svan_rows + pat_rows
        if not rows:
            raise ValueError("No vision frames extracted")
        leak = verify_no_session_leakage(rows)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        by_split_src: dict[str, int] = {}
        for r in rows:
            kind = "pos" if r["label_path"] else "hard_neg"
            key = f"{r['split']}:{r['source']}:{kind}"
            by_split_src[key] = by_split_src.get(key, 0) + 1

        summary = {
            "output": str(args.output.resolve()),
            "leakage_check": leak,
            "breakdown": dict(sorted(by_split_src.items())),
        }
        print(json.dumps(summary, indent=2))
        return 0
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
