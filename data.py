"""Dataset loading, transforms and cross-validation splits for INbreast.

The INbreast dataset is licensed and is not redistributed with this
repository. The code here expects the images to have already been converted
from DICOM to PNG and arranged into an `ImageFolder` layout:

    <data_root>/
        train_png/
            0_low_prob/*.png
            1_high_prob/*.png
        val_png/
            0_low_prob/*.png
            1_high_prob/*.png
        test_png/
            0_low_prob/*.png
            1_high_prob/*.png

Class 0 (`0_low_prob`) and class 1 (`1_high_prob`) are the low and high
probability of malignancy groupings of the BI-RADS assessment score.

The `train_png` and `val_png` directories are concatenated into a single
development set, which is then re-split by stratified 5-fold cross
validation. The `test_png` directory is held out and touched only by
`evaluate.py`.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import transforms
from torchvision.datasets import ImageFolder

# Image side length in pixels. Full mammograms are downsampled to this size.
IMAGE_SIZE = 1024

# Channel statistics computed over the development set at IMAGE_SIZE
# resolution by `compute_mean_std` below.
NORM_MEAN = 0.17722449178997995
NORM_STD = 0.2635371229089824

CLASS_NAMES = ("0_low_prob", "1_high_prob")


class TransformWrapper(Dataset):
    """Applies a transform to a `Subset` of an untransformed dataset.

    Cross-validation splits are taken over raw PIL images so that the
    training folds can receive augmentation while the validation fold
    receives only the deterministic evaluation transform.
    """

    def __init__(self, subset: Dataset, transform=None) -> None:
        self.subset = subset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.subset)

    def __getitem__(self, idx: int):
        x, y = self.subset[idx]
        if self.transform is not None:
            x = self.transform(x)
        return x, y


def build_transforms(image_size: int = IMAGE_SIZE):
    """Returns `(train_transform, eval_transform)`.

    Augmentation is deliberately mild. Mammographic lesions are small and
    low contrast, so aggressive affine or photometric jitter risks
    destroying the signal the model is meant to pick up.
    """
    eval_transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[NORM_MEAN], std=[NORM_STD]),
        ]
    )

    train_transform = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((image_size, image_size)),
            transforms.RandomAffine(
                degrees=5,
                translate=(0.02, 0.02),
                scale=(0.97, 1.03),
            ),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.4))],
                p=0.1,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=[NORM_MEAN], std=[NORM_STD]),
        ]
    )

    return train_transform, eval_transform


def load_splits(data_root: str | Path, image_size: int = IMAGE_SIZE):
    """Loads the development set (train + val) and the held-out test set.

    Returns `(dev_dataset, dev_labels, test_dataset, class_to_idx)` where
    `dev_dataset` yields raw PIL images (no transform) and `test_dataset`
    yields tensors under the evaluation transform.
    """
    root = Path(data_root)
    for name in ("train_png", "val_png", "test_png"):
        if not (root / name).is_dir():
            raise FileNotFoundError(
                f"Expected directory {root / name}. See the docstring in "
                f"src/data.py for the required layout."
            )

    _, eval_transform = build_transforms(image_size)

    train_raw = ImageFolder(str(root / "train_png"), transform=None)
    val_raw = ImageFolder(str(root / "val_png"), transform=None)
    test_dataset = ImageFolder(str(root / "test_png"), transform=eval_transform)

    dev_dataset = ConcatDataset([train_raw, val_raw])
    dev_labels = np.array(train_raw.targets + val_raw.targets)

    return dev_dataset, dev_labels, test_dataset, train_raw.class_to_idx


def class_balance(labels) -> dict:
    """Counts of each class label, as a plain dict."""
    return dict(Counter(int(y) for y in labels))


def positive_class_weight(labels: np.ndarray) -> float:
    """`pos_weight` for `BCEWithLogitsLoss`: negatives divided by positives.

    Computed per training fold rather than once over the whole dataset, so
    that the loss reflects the imbalance the model actually sees.
    """
    pos = int((labels == 1).sum())
    neg = int((labels == 0).sum())
    if pos == 0:
        raise ValueError("No positive samples in this fold.")
    return neg / pos


def stratified_folds(labels: np.ndarray, n_splits: int = 5, seed: int = 42):
    """Yields `(fold_index, train_indices, val_indices)`, one per fold.

    The seed is fixed so that every variant (baseline, recursive, weighted,
    ablation) sees identical folds and the comparison between them is
    paired rather than confounded by the split.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    dummy_x = np.zeros(len(labels))
    for fold, (train_idx, val_idx) in enumerate(skf.split(dummy_x, labels), start=1):
        yield fold, train_idx, val_idx


def make_fold_loaders(
    dev_dataset: Dataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    batch_size: int,
    image_size: int = IMAGE_SIZE,
    num_workers: int = 2,
):
    """Builds the train and validation `DataLoader`s for a single fold."""
    train_transform, eval_transform = build_transforms(image_size)

    train_dataset = TransformWrapper(Subset(dev_dataset, train_idx), train_transform)
    val_dataset = TransformWrapper(Subset(dev_dataset, val_idx), eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def compute_mean_std(dataset: Dataset, batch_size: int = 16) -> tuple[float, float]:
    """Single pass mean and standard deviation over a tensor dataset.

    Used once to produce the `NORM_MEAN` and `NORM_STD` constants above.
    The dataset must already emit tensors, for example by wrapping the
    development set in `TransformWrapper` with the evaluation transform.
    """
    loader = DataLoader(dataset, batch_size=batch_size)

    n_pixels = 0
    pixel_sum = 0.0
    pixel_squared_sum = 0.0

    for x, _ in loader:
        x = x.float()
        b, _, h, w = x.shape
        n_pixels += b * h * w
        pixel_sum += x.sum().item()
        pixel_squared_sum += (x * x).sum().item()

    mean = pixel_sum / n_pixels
    var = (pixel_squared_sum / n_pixels) - mean**2
    std = max(var, 1e-12) ** 0.5
    return mean, std


def set_seed(seed: int = 42) -> None:
    """Seeds Python, NumPy and torch RNGs."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
