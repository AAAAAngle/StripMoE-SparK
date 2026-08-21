#!/usr/bin/env python3
"""Build a read-only, leakage-safe manifest for mixed RGB pre-training."""

import argparse
import csv
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
EXCLUDED_DATASETS = {"aid", "cowc", "dota-v2.0"}
EXCLUDED_DIR_NAMES = {
    ".git",
    "__macosx",
    "annotation",
    "annotations",
    "annfiles",
    "label",
    "labels",
    "labelxml",
    "mask",
    "masks",
    "segmentation",
    "segmentations",
    "preview",
    "previews",
    "thumbnail",
    "thumbnails",
    "cache",
    "caches",
    "pretrained",
    "work_dirs",
    "_source_archives",
}
EXCLUDED_FILE_RE = re.compile(
    r"(^|[_\-.])(mask|label|annotation|segmentation|preview|thumbnail)([_\-.]|$)",
    re.IGNORECASE,
)

AERIAL_VIDEO = {
    "au-air",
    "okutama-action",
    "stanford drone dataset (sdd)",
    "uav-rod",
    "uavdt",
    "visdrone2019-det",
}
ROAD = {"kitti", "ua-detrac"}
GENERAL = {"objects365"}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fair-val-ids", type=Path, required=True)
    parser.add_argument("--verify", action="store_true", help="Decode image headers and dimensions")
    parser.add_argument("--deduplicate", action="store_true", help="SHA256 exact duplicate removal")
    parser.add_argument("--min-side", type=int, default=32)
    parser.add_argument("--progress-every", type=int, default=100000)
    return parser.parse_args()


def classify_domain(dataset):
    key = dataset.lower()
    if key == "fair1m1.0":
        return "target_remote"
    if key in AERIAL_VIDEO:
        return "aerial_video"
    if key in ROAD:
        return "road"
    if key in GENERAL:
        return "general"
    return "static_remote"


def should_prune_dir(name):
    lower = name.lower()
    return lower in EXCLUDED_DIR_NAMES or lower.startswith(".")


def iter_images(root):
    # os.walk materializes every filename in a directory. Objects365 stores
    # hundreds of thousands of files in a few directories, so use streaming
    # scandir recursion to keep manifest construction memory-bounded.
    stack = [Path(root)]
    while stack:
        current = stack.pop()
        try:
            entries = os.scandir(current)
        except OSError:
            continue
        with entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    if not should_prune_dir(entry.name):
                        stack.append(Path(entry.path))
                    continue
                if not entry.is_file(follow_symlinks=False):
                    continue
                path = Path(entry.path)
                if path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                if EXCLUDED_FILE_RE.search(path.stem):
                    continue
                yield path


def fair_split_allowed(relative, fair_val_ids):
    parts = [part.lower() for part in relative.parts]
    if not parts or parts[0] != "fair1m1.0":
        return True
    # Only authoritative original training images are admitted. Generated
    # patches and the official test set are always excluded.
    if len(parts) < 3 or parts[1:3] != ["train", "images"]:
        return False
    return relative.stem not in fair_val_ids


def image_metadata(path, verify, min_side):
    if not verify:
        return 0, 0
    try:
        with Image.open(path) as image:
            width, height = image.size
            if min(width, height) < min_side:
                raise ValueError(f"side below {min_side}: {width}x{height}")
            image.verify()
        return width, height
    except (OSError, ValueError, UnidentifiedImageError) as error:
        raise ValueError(str(error)) from error


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_metadata(dataset, relative):
    if classify_domain(dataset) != "aerial_video":
        return "", -1
    digits = re.findall(r"\d+", relative.stem)
    frame_index = int(digits[-1]) if digits else -1
    return str(relative.parent), frame_index


def annotation_path(root, dataset, relative):
    if dataset.lower() != "fair1m1.0":
        return ""
    candidate = root / dataset / "train" / "annfiles_train" / f"{relative.stem}.txt"
    return str(candidate) if candidate.is_file() else ""


def main():
    args = parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if not root.is_dir():
        raise SystemExit(f"missing root: {root}")
    fair_val_ids = {
        line.strip() for line in args.fair_val_ids.read_text().splitlines() if line.strip()
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path = output.with_suffix(output.suffix + ".corrupt.txt")
    duplicate_path = output.with_suffix(output.suffix + ".duplicates.tsv")
    summary_path = output.with_suffix(output.suffix + ".summary.json")

    counts = Counter()
    dataset_counts = Counter()
    size_first = {}
    hash_first = {}
    seen_candidates = 0

    with output.open("w", newline="") as manifest, \
            corrupt_path.open("w") as corrupt, \
            duplicate_path.open("w", newline="") as duplicates:
        writer = csv.writer(manifest, delimiter="\t", lineterminator="\n")
        duplicate_writer = csv.writer(duplicates, delimiter="\t", lineterminator="\n")
        writer.writerow(["path", "domain", "dataset", "rotate90", "sequence", "frame_index", "width", "height", "ann_path"])
        duplicate_writer.writerow(["duplicate", "kept", "sha256"])

        for path in iter_images(root):
            seen_candidates += 1
            relative = path.relative_to(root)
            dataset = relative.parts[0]
            if dataset.lower() in EXCLUDED_DATASETS:
                counts["excluded_dataset"] += 1
                continue
            if not fair_split_allowed(relative, fair_val_ids):
                counts["excluded_fair_holdout"] += 1
                continue

            try:
                width, height = image_metadata(path, args.verify, args.min_side)
            except ValueError as error:
                corrupt.write(f"{path}\t{error}\n")
                counts["corrupt"] += 1
                continue

            if args.deduplicate:
                file_size = path.stat().st_size
                prior = size_first.get(file_size)
                if prior is None:
                    size_first[file_size] = path
                else:
                    if file_size not in hash_first:
                        prior_hash = sha256(prior)
                        hash_first[file_size] = {prior_hash: prior}
                    digest = sha256(path)
                    kept = hash_first[file_size].get(digest)
                    if kept is not None:
                        duplicate_writer.writerow([path, kept, digest])
                        counts["duplicate"] += 1
                        continue
                    hash_first[file_size][digest] = path

            domain = classify_domain(dataset)
            sequence, frame_index = sequence_metadata(dataset, relative)
            ann_path = annotation_path(root, dataset, relative)
            rotate90 = int(domain in {"target_remote", "static_remote", "aerial_video"})
            writer.writerow([path, domain, dataset, rotate90, sequence, frame_index, width, height, ann_path])
            counts[domain] += 1
            counts["kept"] += 1
            dataset_counts[dataset] += 1

            if args.progress_every and seen_candidates % args.progress_every == 0:
                print(f"scanned={seen_candidates:,} kept={counts['kept']:,}", flush=True)

    if counts["target_remote"] == 0:
        raise SystemExit("leakage guard failed: no FAIR1M training samples were retained")

    summary = {
        "root": str(root),
        "manifest": str(output),
        "verify": args.verify,
        "deduplicate": args.deduplicate,
        "candidates": seen_candidates,
        "counts": dict(sorted(counts.items())),
        "datasets": dict(sorted(dataset_counts.items())),
        "excluded_datasets": sorted(EXCLUDED_DATASETS),
        "fair_val_id_count": len(fair_val_ids),
        "leakage_assertions": {
            "AID": 0,
            "COWC": 0,
            "DOTA-v2.0": 0,
            "FAIR1M_val": 0,
            "FAIR1M_test": 0,
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
