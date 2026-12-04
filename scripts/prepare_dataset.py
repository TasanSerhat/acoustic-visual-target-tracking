#!/usr/bin/env python3
"""Session-based dataset import, splitting, and leakage verification (v1.4.3 / 2209-A).

Guarantees:
  - Train / val / test (eval) splits are performed STRICTLY by recording session_id
    (or video_id). Neighboring frames or audio windows from the same session never
    leak across splits.
  - Records source, license, access_date, class/hard-negative category, and session_id
    in a manifest for reproducibility and TÜBİTAK 2209-A data-license compliance.

Subcommands:
  scan-audio-dir : scan drone / ambient / hard_negative WAV folders into raw_metadata.csv
                   with optional balanced subsampling (e.g. for imbalanced DADS)
  import-yolo    : scan an existing YOLO images+labels directory into session-grouped raw_metadata.csv
  import-coco    : convert COCO JSON annotations into YOLO labels + session-grouped raw_metadata.csv
  audio          : split an audio metadata CSV into session-disjoint train/val/eval manifest.csv
  vision         : split a vision metadata CSV into session-disjoint YOLO train/val/test folders
  verify         : check any split manifest CSV for zero session overlap across splits
"""

import argparse
from collections import defaultdict
import csv
from datetime import date
import json
from pathlib import Path
import random
import re
import shutil
import sys


REQUIRED_AUDIO_COLUMNS = {"file_path", "label", "session_id", "source", "license"}
REQUIRED_VISION_COLUMNS = {"image_path", "session_id", "source", "license"}
VALID_AUDIO_LABELS = {"drone", "ambient", "hard_negative"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
AUDIO_EXTS = {".wav", ".flac", ".ogg"}


def infer_session_id(path: Path, root: Path) -> str:
    """Infer a video/recording session ID by stripping trailing numeric frame/chunk indices.

    Example: `flight01/vidA_frame_0042.jpg` -> `flight01__vidA`
             `clip_03_00012.wav`            -> `clip_03`
    """
    rel = path.relative_to(root)
    stem = path.stem
    cleaned = re.sub(r"(?:[_\-.]?(?:frame|frm|img|chunk|seg|clip))?[_\-.]\d+$", "", stem, flags=re.I)
    if not cleaned:
        cleaned = stem
    parent = "__".join(rel.parent.parts)
    return f"{parent}__{cleaned}" if parent else cleaned


def assign_session_splits(
    sessions: list[str],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    eval_split_name: str = "eval",
    seed: int = 42,
) -> dict[str, str]:
    """Deterministically assign unique session IDs to train/val/eval with zero overlap."""
    unique = sorted(set(sessions))
    if len(unique) < 3:
        raise ValueError(
            f"At least 3 distinct recording sessions are required for train/val/{eval_split_name} split; got {len(unique)}"
        )
    if not (0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio < 1.0):
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1.0")
    rng = random.Random(seed)
    shuffled = list(unique)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = max(1, min(n - 2, round(n * train_ratio)))
    n_val = max(1, min(n - n_train - 1, round(n * val_ratio)))
    mapping: dict[str, str] = {}
    for idx, sess in enumerate(shuffled):
        if idx < n_train:
            mapping[sess] = "train"
        elif idx < n_train + n_val:
            mapping[sess] = "val"
        else:
            mapping[sess] = eval_split_name
    return mapping


def verify_no_session_leakage(rows: list[dict], *, session_col: str = "session_id", split_col: str = "split") -> dict:
    """Verify every session_id belongs to exactly one split; raises ValueError on leakage."""
    seen: dict[str, set[str]] = defaultdict(set)
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        sess = str(row[session_col]).strip()
        split = str(row[split_col]).strip()
        if not sess or not split:
            raise ValueError("Empty session_id or split encountered in manifest")
        seen[sess].add(split)
        counts[split] += 1
    leaked = {sess: sorted(splits) for sess, splits in seen.items() if len(splits) > 1}
    if leaked:
        raise ValueError(f"Session leakage detected across splits: {leaked}")
    return {
        "total_rows": len(rows),
        "unique_sessions": len(seen),
        "rows_per_split": dict(counts),
        "leakage_free": True,
    }


def _safe_token(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", text.strip()).strip("_") or "dataset"


def _write_metadata_csv(output_csv: Path, rows: list[dict], *, append: bool = False) -> int:
    """Write or append rows to a raw_metadata CSV and return total row count."""
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict] = []
    if append and output_csv.is_file():
        with output_csv.open(newline="") as stream:
            existing = list(csv.DictReader(stream))
    combined = existing + rows
    fieldnames = list(combined[0].keys())
    for row in combined[1:]:
        for k in row:
            if k not in fieldnames:
                fieldnames.append(k)
    with output_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(combined)
    return len(combined)


def scan_audio_directory(
    *,
    drone_dirs: list[Path],
    ambient_dirs: list[Path],
    hard_negative_dirs: list[Path],
    output_csv: Path,
    source: str,
    license_name: str,
    channel: int = 0,
    max_per_class: int | None = None,
    seed: int = 42,
    append: bool = False,
) -> dict:
    """Scan folders of audio files into a standardized raw_metadata.csv (with optional balancing)."""
    today = date.today().isoformat()
    src_tok = _safe_token(source)
    buckets: dict[str, list[dict]] = {"drone": [], "non_drone": []}

    def collect(dirs: list[Path], label: str, bucket: str) -> None:
        for base in dirs:
            root = Path(base).expanduser().resolve()
            if not root.is_dir():
                raise FileNotFoundError(f"Audio directory not found: {root}")
            for wav in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS):
                buckets[bucket].append({
                    "file_path": str(wav),
                    "label": label,
                    "session_id": f"{src_tok}__{label}__{infer_session_id(wav, root)}",
                    "source": source,
                    "license": license_name,
                    "access_date": today,
                    "channel": str(channel),
                    "notes": "",
                })

    collect(drone_dirs, "drone", "drone")
    collect(ambient_dirs, "ambient", "non_drone")
    collect(hard_negative_dirs, "hard_negative", "non_drone")

    rng = random.Random(seed)
    rows: list[dict] = []
    counts = {}
    for bucket_name, items in buckets.items():
        if max_per_class is not None and len(items) > max_per_class:
            # Sample whole sessions first so balancing never breaks session integrity.
            by_sess: dict[str, list[dict]] = defaultdict(list)
            for item in items:
                by_sess[item["session_id"]].append(item)
            sess_keys = sorted(by_sess)
            rng.shuffle(sess_keys)
            selected: list[dict] = []
            for key in sess_keys:
                if len(selected) >= max_per_class:
                    break
                selected.extend(by_sess[key])
            items = selected[:max_per_class]
        counts[bucket_name] = len(items)
        rows.extend(items)

    if not rows:
        raise ValueError("No audio files discovered in the supplied directories")
    total_rows = _write_metadata_csv(output_csv, rows, append=append)
    return {
        "output_csv": str(Path(output_csv).resolve()),
        "added_counts": counts,
        "added_files": len(rows),
        "total_rows_in_csv": total_rows,
    }


def import_yolo_directory(
    images_dir: Path,
    labels_dir: Path | None,
    output_csv: Path,
    *,
    source: str,
    license_name: str,
    drone_class_ids: set[int] | None = None,
    normalized_labels_dir: Path | None = None,
    append: bool = False,
) -> dict:
    """Import an existing YOLO dataset directory into session-grouped raw_metadata.csv.

    If `drone_class_ids` is provided, labels are rewritten into `normalized_labels_dir`
    mapping matching IDs to single class `0` (drone) and discarding non-drone boxes.
    Images without boxes become empty-label hard negatives.
    """
    images_root = Path(images_dir).expanduser().resolve()
    if not images_root.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_root}")
    labels_root = Path(labels_dir).expanduser().resolve() if labels_dir else None
    today = date.today().isoformat()
    src_tok = _safe_token(source)
    rows = []
    pos_count = neg_count = 0

    if drone_class_ids is not None:
        if normalized_labels_dir is None:
            raise ValueError("normalized_labels_dir is required when drone_class_ids is set")
        normalized_labels_dir = Path(normalized_labels_dir).expanduser().resolve()
        normalized_labels_dir.mkdir(parents=True, exist_ok=True)

    for img in sorted(p for p in images_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS):
        rel = img.relative_to(images_root)
        lbl_path_str = ""
        if labels_root is not None:
            cand = (labels_root / rel).with_suffix(".txt")
            if not cand.is_file():
                cand = labels_root / f"{img.stem}.txt"
            if cand.is_file():
                lines = [ln.strip() for ln in cand.read_text().splitlines() if ln.strip()]
                if drone_class_ids is not None:
                    kept = []
                    for ln in lines:
                        parts = ln.split()
                        if len(parts) >= 5 and int(float(parts[0])) in drone_class_ids:
                            kept.append("0 " + " ".join(parts[1:5]))
                    if kept:
                        assert normalized_labels_dir is not None
                        out_lbl = normalized_labels_dir / f"{src_tok}__{'__'.join(rel.with_suffix('').parts)}.txt"
                        out_lbl.write_text("\n".join(kept) + "\n")
                        lbl_path_str = str(out_lbl)
                elif lines:
                    lbl_path_str = str(cand)
        if lbl_path_str:
            pos_count += 1
        else:
            neg_count += 1
        rows.append({
            "image_path": str(img),
            "label_path": lbl_path_str,
            "session_id": f"{src_tok}__{infer_session_id(img, images_root)}",
            "source": source,
            "license": license_name,
            "access_date": today,
            "notes": "" if lbl_path_str else "hard_negative_or_empty",
        })

    if not rows:
        raise ValueError(f"No images found under {images_root}")
    total_rows = _write_metadata_csv(output_csv, rows, append=append)
    return {
        "output_csv": str(Path(output_csv).resolve()),
        "added_images": len(rows),
        "positive_images": pos_count,
        "negative_images": neg_count,
        "unique_sessions": len({r["session_id"] for r in rows}),
        "total_rows_in_csv": total_rows,
    }


def import_coco_annotations(
    coco_json: Path,
    images_dir: Path,
    labels_out_dir: Path,
    output_csv: Path,
    *,
    source: str,
    license_name: str,
    drone_category_names: set[str] | None = None,
    append: bool = False,
) -> dict:
    """Convert COCO JSON annotations (e.g. DroneDetectionDataset) to single-class YOLO + metadata CSV."""
    coco = json.loads(Path(coco_json).read_text())
    images_root = Path(images_dir).expanduser().resolve()
    labels_out = Path(labels_out_dir).expanduser().resolve()
    labels_out.mkdir(parents=True, exist_ok=True)
    src_tok = _safe_token(source)

    wanted_names = {n.lower() for n in (drone_category_names or {"drone", "uav", "quadcopter", "multirotor"})}
    drone_cat_ids = {
        cat["id"] for cat in coco.get("categories", [])
        if str(cat.get("name", "")).lower() in wanted_names
    }
    if not drone_cat_ids and len(coco.get("categories", [])) == 1:
        drone_cat_ids = {coco["categories"][0]["id"]}
    if not drone_cat_ids:
        raise ValueError(f"No matching drone category in COCO JSON; found {[c.get('name') for c in coco.get('categories', [])]}")

    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        if ann.get("category_id") in drone_cat_ids and not ann.get("iscrowd", 0):
            anns_by_img[ann["image_id"]].append(ann)

    today = date.today().isoformat()
    rows = []
    pos_count = neg_count = 0
    for img_info in coco.get("images", []):
        img_path = (images_root / img_info["file_name"]).resolve()
        if not img_path.is_file():
            continue
        w, h = float(img_info["width"]), float(img_info["height"])
        if w <= 0 or h <= 0:
            continue
        yolo_lines = []
        for ann in anns_by_img.get(img_info["id"], ()):
            bx, by, bw, bh = map(float, ann["bbox"])
            if bw <= 0 or bh <= 0:
                continue
            xc = min(1.0, max(0.0, (bx + bw / 2.0) / w))
            yc = min(1.0, max(0.0, (by + bh / 2.0) / h))
            wn = min(1.0, max(0.0, bw / w))
            hn = min(1.0, max(0.0, bh / h))
            yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")

        lbl_str = ""
        if yolo_lines:
            lbl_file = labels_out / f"{src_tok}__coco_{img_info['id']}_{img_path.stem}.txt"
            lbl_file.write_text("\n".join(yolo_lines) + "\n")
            lbl_str = str(lbl_file)
            pos_count += 1
        else:
            neg_count += 1
        rows.append({
            "image_path": str(img_path),
            "label_path": lbl_str,
            "session_id": f"{src_tok}__{infer_session_id(img_path, images_root)}",
            "source": source,
            "license": license_name,
            "access_date": today,
            "notes": "" if lbl_str else "hard_negative_or_empty",
        })

    if not rows:
        raise ValueError("No COCO images matched files in images_dir")
    total_rows = _write_metadata_csv(output_csv, rows, append=append)
    return {
        "output_csv": str(Path(output_csv).resolve()),
        "added_images": len(rows),
        "positive_images": pos_count,
        "negative_images": neg_count,
        "unique_sessions": len({r["session_id"] for r in rows}),
        "total_rows_in_csv": total_rows,
    }


def prepare_audio_manifest(
    input_csv: Path,
    output_manifest: Path,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict:
    """Create a session-split audio manifest CSV preserving source/license provenance."""
    with Path(input_csv).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not REQUIRED_AUDIO_COLUMNS <= set(reader.fieldnames):
            raise ValueError(f"Input audio CSV must contain columns: {sorted(REQUIRED_AUDIO_COLUMNS)}")
        raw_rows = list(reader)
    if not raw_rows:
        raise ValueError("Input audio metadata CSV is empty")
    for row in raw_rows:
        if row["label"] not in VALID_AUDIO_LABELS:
            raise ValueError(f"Invalid audio label {row['label']!r}; expected one of {sorted(VALID_AUDIO_LABELS)}")

    has_splits = all(str(r.get("split", "")).strip() for r in raw_rows)
    if has_splits:
        out_rows = [dict(r) for r in raw_rows]
    else:
        def try_stratified(key_fn) -> dict[str, str] | None:
            grouped: dict[tuple, set[str]] = defaultdict(set)
            for row in raw_rows:
                grouped[key_fn(row)].add(row["session_id"])
            # Require disjoint session_ids across strata and >= 3 sessions per stratum.
            all_sets = list(grouped.values())
            if not all(len(s) >= 3 for s in all_sets):
                return None
            seen_s: set[str] = set()
            for s in all_sets:
                if seen_s & s:
                    return None
                seen_s |= s
            mapping: dict[str, str] = {}
            for offset, (_, sess_set) in enumerate(sorted(grouped.items())):
                mapping.update(
                    assign_session_splits(sorted(sess_set), train_ratio=train_ratio, val_ratio=val_ratio,
                                          eval_split_name="eval", seed=seed + offset)
                )
            return mapping

        session_map = (
            try_stratified(lambda r: (str(r.get("source", "")), str(r["label"])))
            or try_stratified(lambda r: (str(r.get("source", "")), "drone" if r["label"] == "drone" else "non_drone"))
            or try_stratified(lambda r: ("drone" if r["label"] == "drone" else "non_drone",))
            or assign_session_splits(
                sorted({r["session_id"] for r in raw_rows}),
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                eval_split_name="eval",
                seed=seed,
            )
        )
        out_rows = [{**row, "split": session_map[row["session_id"]]} for row in raw_rows]

    summary = verify_no_session_leakage(out_rows)
    fieldnames = list(out_rows[0].keys())
    if "split" not in fieldnames:
        fieldnames.append("split")
    output_manifest = Path(output_manifest)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    summary["manifest"] = str(output_manifest.resolve())
    return summary


def prepare_vision_dataset(
    input_csv: Path,
    output_dir: Path,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
    copy_files: bool = False,
) -> dict:
    """Create a session-disjoint YOLO single-class drone dataset directory and dataset.yaml."""
    with Path(input_csv).open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not REQUIRED_VISION_COLUMNS <= set(reader.fieldnames):
            raise ValueError(f"Input vision CSV must contain columns: {sorted(REQUIRED_VISION_COLUMNS)}")
        raw_rows = list(reader)
    if not raw_rows:
        raise ValueError("Input vision metadata CSV is empty")

    has_splits = all(str(r.get("split", "")).strip() for r in raw_rows)
    if has_splits:
        out_rows = [dict(r) for r in raw_rows]
    else:
        session_map = assign_session_splits(
            [r["session_id"] for r in raw_rows],
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            eval_split_name="test",
            seed=seed,
        )
        out_rows = [{**r, "split": session_map[r["session_id"]]} for r in raw_rows]

    summary = verify_no_session_leakage(out_rows)
    output_dir = Path(output_dir).resolve()
    base_csv_dir = Path(input_csv).resolve().parent
    hard_negatives = 0

    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            split_dir = output_dir / kind / split
            if split_dir.exists():
                shutil.rmtree(split_dir)
            split_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(out_rows):
        split = row["split"]
        img_src = Path(row["image_path"])
        if not img_src.is_absolute():
            img_src = (base_csv_dir / img_src).resolve()
        if not img_src.is_file():
            raise FileNotFoundError(f"Missing vision image: {img_src}")
        safe_sess = re.sub(r"[^A-Za-z0-9_-]+", "_", row["session_id"])[:48]
        stem = f"{safe_sess}_{idx:06d}_{img_src.stem}"
        img_dst = output_dir / "images" / split / f"{stem}{img_src.suffix.lower()}"
        lbl_dst = output_dir / "labels" / split / f"{stem}.txt"
        if copy_files:
            shutil.copy2(img_src, img_dst)
        else:
            if img_dst.exists() or img_dst.is_symlink():
                img_dst.unlink()
            img_dst.symlink_to(img_src)
        lbl_raw = str(row.get("label_path", "")).strip()
        if lbl_raw:
            lbl_src = Path(lbl_raw)
            if not lbl_src.is_absolute():
                lbl_src = (base_csv_dir / lbl_src).resolve()
            if not lbl_src.is_file():
                raise FileNotFoundError(f"Missing YOLO label file: {lbl_src}")
            shutil.copy2(lbl_src, lbl_dst)
        else:
            lbl_dst.write_text("")
            hard_negatives += 1

    manifest_csv = output_dir / "manifest.csv"
    with manifest_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    dataset_yaml = output_dir / "dataset.yaml"
    dataset_yaml.write_text(
        f"path: {output_dir}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"test: images/test\n"
        f"nc: 1\n"
        f"names:\n"
        f"  0: drone\n"
    )
    summary["hard_negative_images"] = hard_negatives
    summary["dataset_yaml"] = str(dataset_yaml)
    summary["manifest"] = str(manifest_csv)
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sa = sub.add_parser("scan-audio-dir", help="Scan drone/ambient/hard-negative folders into raw_metadata.csv")
    p_sa.add_argument("--drone-dir", type=Path, action="append", default=[], help="Folder(s) containing drone WAVs")
    p_sa.add_argument("--ambient-dir", type=Path, action="append", default=[], help="Folder(s) containing ambient WAVs")
    p_sa.add_argument("--hard-neg-dir", type=Path, action="append", default=[], help="Folder(s) containing servo/wind/speech WAVs")
    p_sa.add_argument("--output", type=Path, default=Path("data/drone_audio/raw_metadata.csv"))
    p_sa.add_argument("--source", required=True, help="Dataset provenance name (e.g. DADS, Al-Emadi, ReSpeaker)")
    p_sa.add_argument("--license", dest="license_name", required=True, help="License string (e.g. MIT, academic)")
    p_sa.add_argument("--channel", type=int, default=0, help="Mono channel index to extract (use 1 for ReSpeaker 6ch raw)")
    p_sa.add_argument("--max-per-class", type=int, help="Optional balanced cap per class (drone vs non-drone)")
    p_sa.add_argument("--seed", type=int, default=42)
    p_sa.add_argument("--append", action="store_true", help="Append to existing raw_metadata.csv instead of overwriting")

    p_iy = sub.add_parser("import-yolo", help="Scan existing YOLO images/labels directory into raw_metadata.csv")
    p_iy.add_argument("--images-dir", type=Path, required=True)
    p_iy.add_argument("--labels-dir", type=Path)
    p_iy.add_argument("--output", type=Path, default=Path("data/drone_vision/raw_metadata.csv"))
    p_iy.add_argument("--source", required=True)
    p_iy.add_argument("--license", dest="license_name", required=True)
    p_iy.add_argument("--drone-class-ids", type=int, nargs="+", help="Remap only these class IDs to 0 (drone)")
    p_iy.add_argument("--normalized-labels-dir", type=Path, default=Path("data/drone_vision/normalized_labels"))
    p_iy.add_argument("--append", action="store_true", help="Append to existing raw_metadata.csv instead of overwriting")

    p_ic = sub.add_parser("import-coco", help="Convert COCO JSON annotations into YOLO labels + raw_metadata.csv")
    p_ic.add_argument("--coco-json", type=Path, required=True)
    p_ic.add_argument("--images-dir", type=Path, required=True)
    p_ic.add_argument("--labels-out", type=Path, default=Path("data/drone_vision/coco_labels"))
    p_ic.add_argument("--output", type=Path, default=Path("data/drone_vision/raw_metadata.csv"))
    p_ic.add_argument("--source", required=True)
    p_ic.add_argument("--license", dest="license_name", required=True)
    p_ic.add_argument("--drone-names", nargs="+", help="COCO category names mapped to drone")
    p_ic.add_argument("--append", action="store_true", help="Append to existing raw_metadata.csv instead of overwriting")

    p_aud = sub.add_parser("audio", help="Build session-disjoint audio train/val/eval manifest")
    p_aud.add_argument("input_csv", type=Path)
    p_aud.add_argument("--output", type=Path, default=Path("data/drone_audio/splits/manifest.csv"))
    p_aud.add_argument("--train-ratio", type=float, default=0.70)
    p_aud.add_argument("--val-ratio", type=float, default=0.15)
    p_aud.add_argument("--seed", type=int, default=42)

    p_vis = sub.add_parser("vision", help="Build session-disjoint YOLO train/val/test dataset")
    p_vis.add_argument("input_csv", type=Path)
    p_vis.add_argument("--output", type=Path, default=Path("data/drone_vision/yolo"))
    p_vis.add_argument("--train-ratio", type=float, default=0.70)
    p_vis.add_argument("--val-ratio", type=float, default=0.15)
    p_vis.add_argument("--seed", type=int, default=42)
    p_vis.add_argument("--copy", action="store_true", help="Copy image files instead of symlinking")

    p_ver = sub.add_parser("verify", help="Verify zero session leakage in an existing split manifest")
    p_ver.add_argument("manifest_csv", type=Path)

    args = parser.parse_args()
    try:
        if args.cmd == "scan-audio-dir":
            res = scan_audio_directory(
                drone_dirs=args.drone_dir, ambient_dirs=args.ambient_dir, hard_negative_dirs=args.hard_neg_dir,
                output_csv=args.output, source=args.source, license_name=args.license_name,
                channel=args.channel, max_per_class=args.max_per_class, seed=args.seed, append=args.append,
            )
        elif args.cmd == "import-yolo":
            res = import_yolo_directory(
                args.images_dir, args.labels_dir, args.output,
                source=args.source, license_name=args.license_name,
                drone_class_ids=set(args.drone_class_ids) if args.drone_class_ids else None,
                normalized_labels_dir=args.normalized_labels_dir, append=args.append,
            )
        elif args.cmd == "import-coco":
            res = import_coco_annotations(
                args.coco_json, args.images_dir, args.labels_out, args.output,
                source=args.source, license_name=args.license_name,
                drone_category_names=set(args.drone_names) if args.drone_names else None,
                append=args.append,
            )
        elif args.cmd == "audio":
            res = prepare_audio_manifest(args.input_csv, args.output,
                                         train_ratio=args.train_ratio, val_ratio=args.val_ratio, seed=args.seed)
        elif args.cmd == "vision":
            res = prepare_vision_dataset(args.input_csv, args.output,
                                         train_ratio=args.train_ratio, val_ratio=args.val_ratio,
                                         seed=args.seed, copy_files=args.copy)
        else:
            with args.manifest_csv.open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            res = verify_no_session_leakage(rows)
        print(json.dumps(res, indent=2))
        return 0
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
