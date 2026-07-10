"""Metrics, recursive inference, and held-out test evaluation.

Run after `train.py` has produced one checkpoint per fold:

    python -m src.evaluate \
        --data-root /path/to/INbreast_split \
        --checkpoint-dir checkpoints/recursive \
        --variant recursive \
        --out results/recursive
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from torchmetrics.classification import (
    BinaryAUROC,
    BinaryAveragePrecision,
    BinaryF1Score,
)

from src.data import IMAGE_SIZE, load_splits
from src.gradcam import (
    generate_grad_cam,
    replace_heatmap_channel,
    to_two_channel,
    weight_heatmaps_by_confidence,
)
from src.model import build_model

# The four configurations compared in the dissertation.
#
#   num_iterations  optimiser steps per batch (training) / forward passes
#                   per batch (inference)
#   feedback        what gets written into the second input channel between
#                   iterations
#
# `ablation` is the control for `recursive`: same architecture, same number of
# optimiser steps per batch, but the heatmap channel is never populated. Any
# difference between `recursive` and `ablation` is attributable to the
# Grad-CAM feedback. Any difference between `ablation` and `baseline` is
# attributable to the extra optimiser steps alone.
VARIANTS: dict[str, dict] = {
    "baseline": {"num_iterations": 1, "feedback": "none", "batch_size": 32},
    "recursive": {"num_iterations": 3, "feedback": "gradcam", "batch_size": 16},
    "weighted": {"num_iterations": 3, "feedback": "gradcam_weighted", "batch_size": 16},
    "ablation": {"num_iterations": 3, "feedback": "none", "batch_size": 8},
}


def compute_metrics(
    logits: torch.Tensor, labels: torch.Tensor, threshold: float = 0.5
) -> dict:
    """F1, AUROC, PR-AUC and the confusion matrix, from logits and labels.

    PR-AUC (average precision) is the primary model selection metric. With
    roughly a 3:1 negative to positive ratio, AUROC is optimistic and
    accuracy is close to meaningless: a model that predicts the negative
    class everywhere scores about 0.76.
    """
    logits = logits.float().cpu()
    labels = labels.long().cpu()

    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).long()

    cm = confusion_matrix(labels.numpy(), preds.numpy(), labels=[0, 1])
    f1 = BinaryF1Score(threshold=threshold)(probs, labels).item()

    # AUROC and average precision are undefined when only one class is present.
    if torch.unique(labels).numel() == 2:
        auroc = BinaryAUROC()(probs, labels).item()
        prauc = BinaryAveragePrecision()(probs, labels).item()
    else:
        auroc = float("nan")
        prauc = float("nan")

    return {"f1": f1, "auroc": auroc, "prauc": prauc, "cm": cm}


def recursive_inference(
    model,
    images: torch.Tensor,
    num_iterations: int,
    feedback: str,
) -> torch.Tensor:
    """Runs the recursion forward at inference time and returns the final logits.

    On each iteration the model predicts, generates a Grad-CAM map over its own
    input, and writes that map into the second channel. The logits returned are
    those of the final iteration, which is what a deployed model would emit.

    When `feedback` is `"none"` the second channel stays at zeros. In eval mode
    the model is deterministic, so the iterations after the first are exact
    repeats and the loop is a no-op. It is kept for structural symmetry with
    the training path, where the repeated steps do change the weights.
    """
    images = to_two_channel(images)
    logits = None

    for i in range(num_iterations):
        with torch.no_grad():
            logits = model(images).float().squeeze(1)

        if i == num_iterations - 1 or feedback == "none":
            continue

        heatmaps = generate_grad_cam(model, images).detach()
        if feedback == "gradcam_weighted":
            heatmaps = weight_heatmaps_by_confidence(heatmaps, torch.sigmoid(logits))
        images = replace_heatmap_channel(images, heatmaps).detach()

    return logits


@torch.no_grad()
def _collect(
    model, loader: DataLoader, num_iterations: int, feedback: str, device: torch.device
):
    """Runs a loader through the model and returns concatenated logits and labels."""
    model.eval()
    all_logits, all_labels = [], []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device).float()

        # `recursive_inference` internally re-enables grad for Grad-CAM.
        with torch.enable_grad():
            logits = recursive_inference(model, images, num_iterations, feedback)

        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())

    return torch.cat(all_logits), torch.cat(all_labels)


def evaluate_model(
    model,
    loader: DataLoader,
    variant: str,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
    """Evaluates one model on one loader and returns a metrics dict."""
    cfg = VARIANTS[variant]
    logits, labels = _collect(
        model, loader, cfg["num_iterations"], cfg["feedback"], device
    )
    return compute_metrics(logits, labels, threshold=threshold)


def _row_from_metrics(fold: int, metrics: dict) -> dict:
    tn, fp, fn, tp = metrics["cm"].ravel()
    tp, fp, tn, fn = int(tp), int(fp), int(tn), int(fn)

    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    return {
        "fold": fold,
        "F1": metrics["f1"],
        "AUROC": metrics["auroc"],
        "PR_AUC": metrics["prauc"],
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "recall": recall,
        "precision": precision,
        "accuracy": accuracy,
    }


def evaluate_folds(
    data_root: str,
    checkpoint_dir: str,
    variant: str,
    out_dir: str,
    n_folds: int = 5,
    image_size: int = IMAGE_SIZE,
    batch_size: int = 32,
    threshold: float = 0.5,
    hidden: int = 512,
    dropout: float = 0.2,
    device: torch.device | None = None,
) -> pd.DataFrame:
    """Evaluates every fold checkpoint on the held-out test set.

    Writes `results.csv` (one row per fold) and `results_with_summary.csv`
    (the same, plus mean and standard deviation rows) into `out_dir`.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    _, _, test_dataset, _ = load_splits(data_root, image_size=image_size)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    rows = []
    for fold in range(1, n_folds + 1):
        ckpt_path = Path(checkpoint_dir) / f"fold_{fold}" / "best_model.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = build_model(device=device, hidden=hidden, dropout=dropout)
        model.load_state_dict(ckpt["model"])

        metrics = evaluate_model(model, test_loader, variant, device, threshold)
        row = _row_from_metrics(fold, metrics)
        rows.append(row)

        print(
            f"fold {fold}  "
            f"F1 {row['F1']:.4f}  "
            f"AUROC {row['AUROC']:.4f}  "
            f"PR-AUC {row['PR_AUC']:.4f}  "
            f"acc {row['accuracy']:.4f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_path / "results.csv", index=False)

    numeric = df.drop(columns=["fold"])
    summary = pd.concat(
        [
            df,
            pd.DataFrame([{"fold": "mean", **numeric.mean().to_dict()}]),
            pd.DataFrame([{"fold": "std", **numeric.std().to_dict()}]),
        ],
        ignore_index=True,
    )
    summary.to_csv(out_path / "results_with_summary.csv", index=False)

    with open(out_path / "config.json", "w") as f:
        json.dump({"variant": variant, "threshold": threshold, "n_folds": n_folds}, f, indent=2)

    print("\nmean over folds")
    for col in ["F1", "AUROC", "PR_AUC", "accuracy"]:
        print(f"  {col:9} {df[col].mean():.4f} +/- {df[col].std():.4f}")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    args = parser.parse_args()

    evaluate_folds(
        data_root=args.data_root,
        checkpoint_dir=args.checkpoint_dir,
        variant=args.variant,
        out_dir=args.out,
        n_folds=args.n_folds,
        image_size=args.image_size,
        batch_size=args.batch_size,
        threshold=args.threshold,
        hidden=args.hidden,
        dropout=args.dropout,
    )


if __name__ == "__main__":
    main()
