# Copyright (c) ByteDance, Inc. and its affiliates.
# This file retains the ImageNet loader and adds a manifest-backed mixed RGB loader.

import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Callable, Optional

import PIL.Image as PImage
import numpy as np
import torch
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.utils.data import Dataset
from torchvision.datasets.folder import DatasetFolder, IMG_EXTENSIONS
from torchvision.transforms import functional as TF
from torchvision.transforms import transforms

try:
    from torchvision.transforms import InterpolationMode
    interpolation = InterpolationMode.BICUBIC
except ImportError:
    interpolation = PImage.BICUBIC


MODALITY_IDS = {"rgb": 0, "sar": 1, "ir": 2}


def _iter_manifest_rows(path):
    with Path(path).open("r", newline="") as stream:
        yield from csv.DictReader(stream, delimiter="\t")


def pil_loader(path):
    with open(path, "rb") as stream:
        return PImage.open(stream).convert("RGB")


def scalar_loader(path):
    with open(path, "rb") as stream:
        return PImage.open(stream).copy()


class ImageNetDataset(DatasetFolder):
    def __init__(self, imagenet_folder: str, train: bool, transform: Callable,
                 is_valid_file: Optional[Callable[[str], bool]] = None):
        imagenet_folder = os.path.join(imagenet_folder, "train" if train else "val")
        super().__init__(
            imagenet_folder,
            loader=pil_loader,
            extensions=IMG_EXTENSIONS if is_valid_file is None else None,
            transform=transform,
            target_transform=None,
            is_valid_file=is_valid_file,
        )
        self.samples = tuple(image for image, _ in self.samples)
        self.targets = None

    def __getitem__(self, index: int) -> Any:
        return self.transform(self.loader(self.samples[index]))


def _read_dota_centers(ann_path):
    if not ann_path:
        return []
    centers = []
    try:
        with open(ann_path, "r") as stream:
            for line in stream:
                fields = line.split()
                if len(fields) < 8:
                    continue
                try:
                    coords = [float(value) for value in fields[:8]]
                except ValueError:
                    continue
                xs, ys = coords[0::2], coords[1::2]
                centers.append((sum(xs) / 4, sum(ys) / 4, max(max(xs) - min(xs), max(ys) - min(ys))))
    except OSError:
        pass
    return centers


class RemotePretrainTransform:
    """Online scene/object crop without writing resized image copies."""

    def __init__(self, input_size, object_crop_probability=0.5):
        self.input_size = input_size
        self.object_crop_probability = object_crop_probability
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        self.color = transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02)

    def _scene_crop(self, image):
        width, height = image.size
        max_side = min(width, height)
        if max_side <= self.input_size:
            return TF.resize(image, [self.input_size, self.input_size], interpolation=interpolation)
        choices = [side for side in (256, 384, 512, 768, 1024, 1536, 2048) if side <= max_side]
        side = random.choice(choices) if choices else max_side
        left = random.randint(0, width - side)
        top = random.randint(0, height - side)
        return TF.resized_crop(image, top, left, side, side,
                               [self.input_size, self.input_size], interpolation=interpolation)

    def _object_crop(self, image, ann_path):
        centers = _read_dota_centers(ann_path)
        if not centers:
            return None
        center_x, center_y, extent = random.choice(centers)
        width, height = image.size
        max_side = min(width, height)
        side = int(max(self.input_size, extent * random.uniform(2.5, 6.0)))
        side = min(max_side, side)
        jitter = 0.15 * side
        center_x += random.uniform(-jitter, jitter)
        center_y += random.uniform(-jitter, jitter)
        left = round(min(max(0, center_x - side / 2), width - side))
        top = round(min(max(0, center_y - side / 2), height - side))
        return TF.resized_crop(image, top, left, side, side,
                               [self.input_size, self.input_size], interpolation=interpolation)

    def __call__(self, image, rotate90=False, ann_path=""):
        crop = None
        if ann_path and random.random() < self.object_crop_probability:
            crop = self._object_crop(image, ann_path)
        image = crop if crop is not None else self._scene_crop(image)

        if random.random() < 0.5:
            image = TF.hflip(image)
        if rotate90:
            if random.random() < 0.5:
                image = TF.vflip(image)
            turns = random.randrange(4)
            if turns:
                image = image.rotate(90 * turns)
        image = self.color(image)
        return self.normalize(self.to_tensor(image))


class ScalarRemotePretrainTransform:
    """Physics-compatible spatial/intensity augmentation for SAR and IR."""

    def __init__(self, input_size, modality):
        if modality not in {"sar", "ir"}:
            raise ValueError(f"scalar transform does not support {modality}")
        self.input_size = input_size
        self.modality = modality

    def _scene_crop(self, image):
        width, height = image.size
        max_side = min(width, height)
        if max_side <= self.input_size:
            return TF.resize(image, [self.input_size, self.input_size], interpolation=interpolation)
        choices = [side for side in (256, 384, 512, 768, 1024, 1536, 2048) if side <= max_side]
        side = random.choice(choices) if choices else max_side
        left = random.randint(0, width - side)
        top = random.randint(0, height - side)
        return TF.resized_crop(
            image, top, left, side, side,
            [self.input_size, self.input_size], interpolation=interpolation,
        )

    def __call__(self, image, rotate90=True):
        image = self._scene_crop(image)
        if random.random() < 0.5:
            image = TF.hflip(image)
        if rotate90:
            if random.random() < 0.5:
                image = TF.vflip(image)
            turns = random.randrange(4)
            if turns:
                image = image.rotate(90 * turns)

        array = np.asarray(image, dtype=np.float32)
        if array.ndim == 3:
            # Some thermal PNG/JPEG files are stored as three identical or
            # color-mapped channels.  Luminance avoids hue-based augmentation.
            array = 0.299 * array[..., 0] + 0.587 * array[..., 1] + 0.114 * array[..., 2]
        finite = np.isfinite(array)
        if not finite.any():
            raise OSError("scalar image contains no finite values")
        replacement = float(np.median(array[finite]))
        array = np.nan_to_num(array, nan=replacement, posinf=replacement, neginf=replacement)
        if self.modality == "sar":
            array = np.log1p(np.maximum(array - float(array.min()), 0.0))
        low, high = np.percentile(array, (1.0, 99.0))
        if not np.isfinite(low + high) or high <= low:
            low, high = float(array.min()), float(array.max())
        if high <= low:
            normalized = np.zeros_like(array, dtype=np.float32)
        else:
            normalized = np.clip((array - low) / (high - low), 0.0, 1.0)

        # Mild intensity augmentation is meaningful for scalar sensors; hue
        # and saturation jitter are deliberately absent.
        if random.random() < 0.5:
            gamma = random.uniform(0.9, 1.1) if self.modality == "ir" else random.uniform(0.85, 1.15)
            normalized = normalized ** gamma
        if random.random() < 0.5:
            contrast = random.uniform(0.9, 1.1)
            normalized = np.clip((normalized - 0.5) * contrast + 0.5, 0.0, 1.0)

        scalar = torch.from_numpy(np.ascontiguousarray(normalized)).float()
        scalar = (scalar - 0.5) / 0.25
        # Mixed-modality batches require a common tensor shape.  Channel 0 is
        # the physical scalar target; channels 1/2 stay zero and are ignored
        # by the modality-aware reconstruction loss.
        tensor = torch.zeros(3, scalar.shape[0], scalar.shape[1], dtype=scalar.dtype)
        tensor[0] = scalar
        return tensor


class MixedModalDataset(Dataset):
    """Manifest dataset returning a common tensor plus a modality id."""

    def __init__(self, manifest_path, input_size):
        self.manifest_path = str(Path(manifest_path).resolve())
        self.paths = []
        self.modalities = []
        self.modality_ids = []
        self.domains = []
        self.datasets = []
        self.rotate90 = []
        self.sequences = []
        self.ann_paths = []
        manifest_paths = [Path(self.manifest_path)]
        if Path(self.manifest_path).suffix.lower() == ".json":
            index = json.loads(Path(self.manifest_path).read_text())
            if index.get("format") != "stripmoe-multimodal-manifest-v1":
                raise ValueError(f"unsupported manifest index: {manifest_path}")
            manifest_paths = [Path(value) for value in index["manifests"]]
        for current_manifest in manifest_paths:
            for row in _iter_manifest_rows(current_manifest):
                modality = row.get("modality", "rgb").lower()
                if modality not in MODALITY_IDS:
                    raise ValueError(f"unsupported modality {modality!r} in {current_manifest}")
                self.paths.append(row["path"])
                self.modalities.append(modality)
                self.modality_ids.append(MODALITY_IDS[modality])
                self.domains.append(row["domain"])
                self.datasets.append(row["dataset"])
                self.rotate90.append(row["rotate90"] == "1")
                self.sequences.append(row.get("sequence", ""))
                self.ann_paths.append(row.get("ann_path", ""))
        if not self.paths:
            raise ValueError(f"empty manifest: {self.manifest_path}")
        self.transforms = {
            "rgb": RemotePretrainTransform(input_size=input_size),
            "sar": ScalarRemotePretrainTransform(input_size=input_size, modality="sar"),
            "ir": ScalarRemotePretrainTransform(input_size=input_size, modality="ir"),
        }

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        # Verification is performed while building the production manifest.
        # The bounded retry keeps a transient I/O problem from killing DDP.
        for offset in range(5):
            candidate = (index + offset) % len(self.paths)
            try:
                modality = self.modalities[candidate]
                if modality == "rgb":
                    image = pil_loader(self.paths[candidate])
                    tensor = self.transforms[modality](
                        image,
                        rotate90=self.rotate90[candidate],
                        ann_path=self.ann_paths[candidate],
                    )
                else:
                    image = scalar_loader(self.paths[candidate])
                    tensor = self.transforms[modality](
                        image, rotate90=self.rotate90[candidate]
                    )
                return tensor, self.modality_ids[candidate]
            except (OSError, ValueError):
                continue
        raise OSError(f"failed to load five consecutive samples near index {index}")


def build_dataset_to_pretrain(dataset_path, input_size) -> Dataset:
    dataset_path = os.path.abspath(dataset_path)
    if os.path.isfile(dataset_path):
        dataset = MixedModalDataset(dataset_path, input_size=input_size)
        modality_counts = {
            name: dataset.modalities.count(name) for name in sorted(set(dataset.modalities))
        }
        print(f"[mixed modal] manifest={dataset_path}, samples={len(dataset):,}")
        print(f"[mixed modal] modalities={modality_counts}")
        print("[mixed modal] RGB color pipeline; SAR/IR robust scalar pipeline")
        return dataset

    trans_train = transforms.Compose([
        transforms.RandomResizedCrop(input_size, scale=(0.67, 1.0), interpolation=interpolation),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_DEFAULT_MEAN, std=IMAGENET_DEFAULT_STD),
    ])
    for postfix in ("train", "val"):
        if dataset_path.endswith(postfix):
            dataset_path = dataset_path[:-len(postfix)]
    dataset = ImageNetDataset(imagenet_folder=dataset_path, transform=trans_train, train=True)
    print_transform(trans_train, "[pre-train]")
    return dataset


def print_transform(transform, name):
    print(f"Transform {name} = ")
    for item in transform.transforms:
        print(item)
    print("---------------------------\n")
