#!/usr/bin/env python3
"""Build an RGB/SAR/IR manifest index without copying source images.

The verified RGB manifest is referenced rather than duplicated. Infrared rows
are written to a separate TSV using dataset-specific allow rules so visible images,
annotations, masks, visualizations and official val/test splits cannot leak
into pre-training by accident.
"""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
FIELDS = [
    "path", "modality", "domain", "dataset", "rotate90", "sequence",
    "frame_index", "width", "height", "ann_path",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb-manifest", type=Path, required=True)
    parser.add_argument("--infrared-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index-output", type=Path, required=True)
    parser.add_argument("--holdout-output", type=Path, required=True)
    parser.add_argument("--holdout-fraction", type=float, default=0.02)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--min-side", type=int, default=32)
    parser.add_argument("--progress-every", type=int, default=100000)
    return parser.parse_args()


def is_image(path):
    return path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES


def iter_files(root):
    stack = [root]
    while stack:
        current = stack.pop()
        try:
            entries = os.scandir(current)
        except OSError:
            continue
        with entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    stack.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    path = Path(entry.path)
                    if path.suffix.lower() in IMAGE_SUFFIXES:
                        yield path


def infrared_training_path(dataset, relative):
    """Return True only for authoritative infrared training imagery."""
    parts = tuple(part.lower() for part in relative.parts)
    joined = "/".join(parts)
    rules = {
        "AVMS": lambda: len(parts) >= 2 and parts[0] == "ir",
        "Anti-UAV410": lambda: parts and parts[0] == "train",
        "FLIR": lambda: parts[:2] == ("images_thermal_train", "data"),
        "FMB": lambda: parts[:2] == ("train", "infrared"),
        "HDO": lambda: parts[:2] == ("hdo", "ir"),
        "HIT-UAV": lambda: parts[:2] == ("images", "train"),
        "INO": lambda: len(parts) >= 2 and parts[1] == "ir",
        "IR-TD": lambda: parts and parts[0] == "image",
        "IRAir": lambda: parts and parts[0] == "train" and "/img/" in f"/{joined}/",
        "M3SVD": lambda: parts[:2] == ("train", "infrared_enhance"),
        "MVIP": lambda: (
            len(parts) >= 4
            and parts[0] == "irpretraindataset"
            and "vi_images" not in parts
            and "training" in parts
        ),
        "SCUT-Seg": lambda: parts and parts[0] == "image",
        "TIRDroneVSR": lambda: parts[:2] == ("train", "bdx4"),
    }
    rule = rules.get(dataset)
    return bool(rule and rule())


def image_size(path, verify, min_side):
    try:
        with Image.open(path) as image:
            width, height = image.size
            if min(width, height) < min_side:
                raise ValueError(f"side below {min_side}: {width}x{height}")
            if verify:
                image.verify()
        return width, height
    except (OSError, ValueError, UnidentifiedImageError) as error:
        raise ValueError(str(error)) from error


def split_is_holdout(dataset, relative, fraction):
    key = f"{dataset}/{relative.as_posix()}".encode("utf-8")
    value = int.from_bytes(hashlib.sha1(key).digest()[:8], "big") / 2**64
    return value < fraction


def frame_metadata(relative):
    sequence = str(relative.parent)
    digits = "".join(character if character.isdigit() else " " for character in relative.stem)
    tokens = digits.split()
    return sequence, int(tokens[-1]) if tokens else -1


def main():
    args = parse_args()
    rgb_manifest = args.rgb_manifest.resolve()
    infrared_root = args.infrared_root.resolve()
    output = args.output.resolve()
    index_output = args.index_output.resolve()
    holdout_output = args.holdout_output.resolve()
    if not rgb_manifest.is_file():
        raise SystemExit(f"missing RGB manifest: {rgb_manifest}")
    if not infrared_root.is_dir():
        raise SystemExit(f"missing infrared root: {infrared_root}")
    if not 0 <= args.holdout_fraction < 1:
        raise SystemExit("--holdout-fraction must be in [0, 1)")

    output.parent.mkdir(parents=True, exist_ok=True)
    index_output.parent.mkdir(parents=True, exist_ok=True)
    holdout_output.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path = output.with_suffix(output.suffix + ".corrupt.tsv")
    summary_path = output.with_suffix(output.suffix + ".summary.json")
    counts = Counter()
    dataset_counts = Counter()

    with output.open("w", newline="") as train_stream, \
            holdout_output.open("w", newline="") as holdout_stream, \
            corrupt_path.open("w", newline="") as corrupt_stream:
        train_writer = csv.DictWriter(train_stream, delimiter="\t", fieldnames=FIELDS)
        holdout_writer = csv.DictWriter(holdout_stream, delimiter="\t", fieldnames=FIELDS)
        corrupt_writer = csv.writer(corrupt_stream, delimiter="\t")
        train_writer.writeheader()
        holdout_writer.writeheader()
        corrupt_writer.writerow(["path", "error"])

        # Count the existing RGB manifest, but do not duplicate its 214 MiB of
        # text. The JSON index below composes this file with the generated IR
        # manifest when the dataset is opened.
        with rgb_manifest.open("r", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                counts["rgb_train"] += 1
                dataset_counts[f"rgb/{row['dataset']}"] += 1

        scanned = 0
        for dataset_dir in sorted(infrared_root.iterdir()):
            if not dataset_dir.is_dir():
                continue
            dataset = dataset_dir.name
            for path in iter_files(dataset_dir):
                scanned += 1
                relative = path.relative_to(dataset_dir)
                if not infrared_training_path(dataset, relative):
                    counts["ir_excluded"] += 1
                    continue
                try:
                    width, height = image_size(path, args.verify, args.min_side)
                except ValueError as error:
                    corrupt_writer.writerow([path, error])
                    counts["ir_corrupt"] += 1
                    continue
                sequence, frame_index = frame_metadata(relative)
                row = {
                    "path": str(path),
                    "modality": "ir",
                    "domain": "infrared",
                    "dataset": dataset,
                    "rotate90": "1",
                    "sequence": sequence,
                    "frame_index": frame_index,
                    "width": width,
                    "height": height,
                    "ann_path": "",
                }
                if split_is_holdout(dataset, relative, args.holdout_fraction):
                    holdout_writer.writerow(row)
                    counts["ir_holdout"] += 1
                else:
                    train_writer.writerow(row)
                    counts["ir_train"] += 1
                    dataset_counts[f"ir/{dataset}"] += 1
                if args.progress_every and scanned % args.progress_every == 0:
                    print(
                        f"IR scanned={scanned:,} train={counts['ir_train']:,} "
                        f"holdout={counts['ir_holdout']:,}",
                        flush=True,
                    )

    if counts["rgb_train"] == 0 or counts["ir_train"] == 0:
        raise SystemExit(f"manifest must contain RGB and IR training rows: {dict(counts)}")
    summary = {
        "rgb_manifest": str(rgb_manifest),
        "infrared_root": str(infrared_root),
        "output": str(output),
        "holdout_output": str(holdout_output),
        "holdout_fraction": args.holdout_fraction,
        "counts": dict(sorted(counts.items())),
        "datasets": dict(sorted(dataset_counts.items())),
        "modalities": ["rgb", "ir"],
        "sar_interface_reserved": True,
    }
    index = {
        "format": "stripmoe-multimodal-manifest-v1",
        "manifests": [str(rgb_manifest), str(output)],
        "modalities": {"rgb": 0, "sar": 1, "ir": 2},
        "holdout_manifest": str(holdout_output),
    }
    index_output.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")
    summary["index_output"] = str(index_output)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
