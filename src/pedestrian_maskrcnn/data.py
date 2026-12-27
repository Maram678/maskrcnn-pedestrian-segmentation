"""Penn-Fudan dataset, the train/val/test split and the training augmentation."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import masks_to_boxes
from torchvision.transforms import ColorJitter
from torchvision.transforms.functional import to_tensor

IMAGE_DIR = "PNGImages"
MASK_DIR = "PedMasks"
SPLIT_NAMES = ("train", "val", "test")


def list_image_names(root):
    """Return the sorted image file names found under <root>/PNGImages."""
    root = Path(root)
    for folder in (root / IMAGE_DIR, root / MASK_DIR):
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}. See 'Dataset' in README.md."
            )
    names = sorted(path.name for path in (root / IMAGE_DIR).glob("*.png"))
    if not names:
        raise FileNotFoundError(f"No PNG images found in {root / IMAGE_DIR}")
    return names


def split_file_names(file_names, val_size, test_size, seed):
    """Shuffle file names with a fixed seed and cut them into train, val and test lists."""
    names = sorted(file_names)
    # A private generator keeps the split independent of any other random calls.
    random.Random(seed).shuffle(names)
    n_val = int(len(names) * val_size)
    n_test = int(len(names) * test_size)
    if n_val < 1 or n_test < 1 or n_val + n_test >= len(names):
        raise ValueError(
            f"Cannot split {len(names)} images with val_size={val_size}, test_size={test_size}"
        )
    return {
        "val": sorted(names[:n_val]),
        "test": sorted(names[n_val : n_val + n_test]),
        "train": sorted(names[n_val + n_test :]),
    }


def save_split(split, path):
    """Write the split to JSON so evaluation can reuse exactly the same files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2), encoding="utf-8")


def load_split(path):
    """Read a split written by save_split."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Split file not found: {path}. It is written by the training script."
        )
    split = json.loads(path.read_text(encoding="utf-8"))
    missing = [name for name in SPLIT_NAMES if name not in split]
    if missing:
        raise ValueError(f"Split file {path} has no {missing} entries")
    return split


def horizontal_flip(image, target):
    """Mirror an image and its boxes and masks left to right."""
    width = image.shape[-1]
    boxes = target["boxes"].clone()
    # Box corners are inclusive pixel indices, so column x moves to width - 1 - x
    # and the left and right edges swap.
    boxes[:, 0] = (width - 1) - target["boxes"][:, 2]
    boxes[:, 2] = (width - 1) - target["boxes"][:, 0]
    flipped = {**target, "boxes": boxes, "masks": target["masks"].flip(-1)}
    return image.flip(-1), flipped


class PennFudanDataset(Dataset):
    """Images with one box, label and binary mask per pedestrian.

    The mask PNG stores 0 for background and a different integer for each person.
    """

    def __init__(self, root, file_names=None, hflip_prob=0.0, color_jitter=0.0):
        self.root = Path(root)
        self.file_names = list(file_names) if file_names is not None else list_image_names(root)
        self.hflip_prob = hflip_prob
        # Random brightness, contrast and saturation changes of up to +-color_jitter;
        # they change pixel values only, so boxes and masks stay as they are.
        self.color_jitter = (
            ColorJitter(brightness=color_jitter, contrast=color_jitter, saturation=color_jitter)
            if color_jitter > 0
            else None
        )

    def __len__(self):
        return len(self.file_names)

    def _paths(self, idx):
        image_path = self.root / IMAGE_DIR / self.file_names[idx]
        # Pairing by name instead of by sorted position cannot silently mismatch files.
        mask_path = self.root / MASK_DIR / f"{image_path.stem}_mask.png"
        for path in (image_path, mask_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing dataset file: {path}")
        return image_path, mask_path

    def __getitem__(self, idx):
        image_path, mask_path = self._paths(idx)
        with Image.open(image_path) as file:
            image = to_tensor(file.convert("RGB"))
        with Image.open(mask_path) as file:
            instance_map = torch.from_numpy(np.array(file))

        instance_ids = instance_map.unique()
        instance_ids = instance_ids[instance_ids != 0]
        masks = instance_map[None] == instance_ids[:, None, None]
        boxes = masks_to_boxes(masks)

        # An instance one pixel wide or tall has a zero-area box, which Mask R-CNN rejects.
        keep = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        target = {
            "boxes": boxes[keep],
            "labels": torch.ones(int(keep.sum()), dtype=torch.int64),
            "masks": masks[keep].to(torch.uint8),
        }
        if self.hflip_prob > 0 and torch.rand(1).item() < self.hflip_prob:
            image, target = horizontal_flip(image, target)
        if self.color_jitter is not None:
            image = self.color_jitter(image)
        return image, target


def collate_fn(batch):
    """Keep images and targets as tuples because images differ in size."""
    return tuple(zip(*batch))


def build_dataloaders(data_cfg, split):
    """Create one loader per split; only the training loader shuffles and augments."""
    loaders = {}
    for name in SPLIT_NAMES:
        is_train = name == "train"
        dataset = PennFudanDataset(
            data_cfg["root"],
            split[name],
            hflip_prob=data_cfg.get("hflip_prob", 0.0) if is_train else 0.0,
            color_jitter=data_cfg.get("color_jitter", 0.0) if is_train else 0.0,
        )
        loaders[name] = DataLoader(
            dataset,
            batch_size=data_cfg["batch_size"],
            shuffle=is_train,
            num_workers=data_cfg["num_workers"],
            collate_fn=collate_fn,
        )
    return loaders
