"""Stratified 5-fold cross-validated training for all four variants.

Stage 1 trains the plain classifier from ImageNet weights:

    python -m src.train --data-root /path/to/INbreast_split \
        --variant baseline --out checkpoints/baseline

Stage 2 initialises from the matching Stage 1 fold checkpoint and continues
with the recursive procedure:

    python -m src.train --data-root /path/to/INbreast_split \
        --variant recursive --stage1-dir checkpoints/baseline \
        --out checkpoints/recursive

Swap `--variant recursive` for `weighted` or `ablation` to reproduce the other
two arms. All four share the same fold assignment (seed 42), so the comparison
between them is paired.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src.data import (
    IMAGE_SIZE,
    load_splits,
    make_fold_loaders,
    positive_class_weight,
    set_seed,
    stratified_folds,
)
from src.evaluate import VARIANTS, compute_metrics, recursive_inference
from src.gradcam import (
    generate_grad_cam,
    replace_heatmap_channel,
    to_two_channel,
    weight_heatmaps_by_confidence,
)
from src.model import build_model, freeze_backbone, make_optimizer, make_scheduler


def recursive_train_step(
    model,
    images: torch.Tensor,
    labels: torch.Tensor,
    loss_fn,
    optimizer,
    num_iterations: int,
    feedback: str,
) -> tuple[float, int, int]:
    """One batch, `num_iterations` optimiser steps, with heatmap feedback between.

    The loop body is: predict, compute loss, backpropagate, step, then generate
    a Grad-CAM map from the *updated* weights and write it into the second
    input channel for the next iteration. The heatmap is detached, so no
    gradient flows through the saliency map itself; it is treated purely as an
    input feature.

    Returns the loss sum, correct count and sample count for the final
    iteration only. The final iteration is the one that corresponds to
    inference time behaviour, so it is what gets reported.
    """
    model.train()
    images = to_two_channel(images)

    loss_sum, correct, count = 0.0, 0, 0

    for i in range(num_iterations):
        optimizer.zero_grad(set_to_none=True)

        logits = model(images).float().squeeze(1)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        n = labels.numel()
        preds = (logits.detach() >= 0).float()
        loss_sum = loss.item() * n
        correct = int((preds == labels).sum().item())
        count = n

        if i == num_iterations - 1 or feedback == "none":
            continue

        heatmaps = generate_grad_cam(model, images).detach()
        if feedback == "gradcam_weighted":
            probabilities = torch.sigmoid(logits.detach())
            heatmaps = weight_heatmaps_by_confidence(heatmaps, probabilities)
        images = replace_heatmap_channel(images, heatmaps).detach()

    return loss_sum, correct, count


def train_one_epoch(
    model, loader, loss_fn, optimizer, num_iterations, feedback, device
) -> tuple[float, float]:
    """Returns `(epoch_loss, epoch_accuracy)` over the final recursion step."""
    epoch_loss, epoch_correct, epoch_count = 0.0, 0, 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device).float()  # float for BCEWithLogitsLoss

        loss_sum, correct, count = recursive_train_step(
            model, images, labels, loss_fn, optimizer, num_iterations, feedback
        )

        epoch_loss += loss_sum
        epoch_correct += correct
        epoch_count += count

    return epoch_loss / epoch_count, epoch_correct / epoch_count


def validate(model, loader, loss_fn, num_iterations, feedback, device, threshold=0.5):
    """Returns `(val_loss, val_accuracy, metrics)` over the final recursion step."""
    model.eval()

    all_logits, all_labels = [], []
    loss_sum, count = 0.0, 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device).float()

        with torch.enable_grad():
            logits = recursive_inference(model, images, num_iterations, feedback)

        with torch.no_grad():
            loss = loss_fn(logits, labels)

        n = labels.numel()
        loss_sum += loss.item() * n
        count += n

        all_logits.append(logits.detach().cpu())
        all_labels.append(labels.detach().cpu())

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)

    metrics = compute_metrics(logits, labels, threshold=threshold)
    accuracy = ((logits >= 0).float() == labels).float().mean().item()

    return loss_sum / count, accuracy, metrics


def run_fold(
    fold: int,
    dev_dataset,
    dev_labels: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    args,
    cfg: dict,
    device: torch.device,
) -> dict:
    """Trains a single fold and saves the best checkpoint by validation PR-AUC."""
    print(f"\nFOLD {fold}")
    print("-" * 43)

    fold_dir = Path(args.out) / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    is_recursive = cfg["num_iterations"] > 1

    model = build_model(device=device, hidden=args.hidden, dropout=args.dropout)

    # Stage 2 warm starts from the matching Stage 1 fold.
    if args.stage1_dir is not None:
        ckpt_path = Path(args.stage1_dir) / f"fold_{fold}" / "best_model.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"loaded stage 1 weights from {ckpt_path}")

    # `conv1` must be trainable for the recursive variants, otherwise the
    # zero-initialised heatmap channel can never contribute to the forward pass.
    freeze_backbone(model, unfreeze_conv1=is_recursive)

    # Class imbalance is computed per fold, from the training portion only.
    pos_weight = positive_class_weight(dev_labels[train_idx])
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], device=device)
    )

    train_loader, val_loader = make_fold_loaders(
        dev_dataset,
        train_idx,
        val_idx,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers,
    )

    optimizer = make_optimizer(
        model,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
    )
    scheduler = make_scheduler(optimizer)

    history = {k: [] for k in
               ["train_loss", "train_acc", "val_loss", "val_acc",
                "val_f1", "val_auroc", "val_prauc"]}

    best_prauc = -float("inf")
    best_epoch = -1

    for epoch in range(args.epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, loss_fn, optimizer,
            cfg["num_iterations"], cfg["feedback"], device,
        )
        val_loss, val_acc, val_metrics = validate(
            model, val_loader, loss_fn,
            cfg["num_iterations"], cfg["feedback"], device,
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_metrics["f1"])
        history["val_auroc"].append(val_metrics["auroc"])
        history["val_prauc"].append(val_metrics["prauc"])

        tn, fp, fn, tp = val_metrics["cm"].ravel()
        print(
            f"epoch {epoch + 1}/{args.epochs}  "
            f"train {train_loss:.4f}/{train_acc:.4f}  "
            f"val {val_loss:.4f}/{val_acc:.4f}  "
            f"F1 {val_metrics['f1']:.4f}  "
            f"AUROC {val_metrics['auroc']:.4f}  "
            f"PR-AUC {val_metrics['prauc']:.4f}  "
            f"[TN {tn} FP {fp} FN {fn} TP {tp}]"
        )

        scheduler.step(val_metrics["prauc"])

        # Selection on PR-AUC rather than loss or accuracy: with 15 positives
        # in the test set, accuracy is dominated by the negative class.
        if val_metrics["prauc"] > best_prauc:
            best_prauc = val_metrics["prauc"]
            best_epoch = epoch + 1
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": best_epoch,
                    "variant": args.variant,
                    "best_val_prauc": best_prauc,
                    "val_metrics": val_metrics,
                },
                fold_dir / "best_model.pt",
            )
            print(f"  saved new best (PR-AUC {best_prauc:.4f})")

    history["best_epoch"] = best_epoch
    history["best_val_prauc"] = best_prauc
    return history


def run_cv(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    set_seed(args.seed)
    cfg = VARIANTS[args.variant]

    if args.batch_size is None:
        args.batch_size = cfg["batch_size"]

    if args.variant != "baseline" and args.stage1_dir is None:
        raise SystemExit(
            f"--variant {args.variant} is a Stage 2 run and needs "
            f"--stage1-dir pointing at the baseline checkpoints."
        )

    dev_dataset, dev_labels, _, class_to_idx = load_splits(
        args.data_root, image_size=args.image_size
    )
    print(f"classes: {class_to_idx}")
    print(f"development set: {len(dev_dataset)} images")
    print(f"variant: {args.variant} {cfg}")

    Path(args.out).mkdir(parents=True, exist_ok=True)

    all_folds = []
    for fold, train_idx, val_idx in stratified_folds(
        dev_labels, n_splits=args.n_folds, seed=args.seed
    ):
        all_folds.append(
            run_fold(fold, dev_dataset, dev_labels, train_idx, val_idx, args, cfg, device)
        )

    torch.save({"all_folds_history": all_folds}, Path(args.out) / "all_folds_history.pt")
    print(f"\nsaved history for {len(all_folds)} folds to {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--variant", default="baseline", choices=sorted(VARIANTS))
    parser.add_argument(
        "--stage1-dir",
        default=None,
        help="Baseline checkpoint directory. Required for all Stage 2 variants.",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help=(
            "Defaults to the per-variant value in VARIANTS. Those values were "
            "set by GPU memory at 1024x1024 resolution, not tuned."
        ),
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr-backbone", type=float, default=5e-4)
    parser.add_argument("--lr-head", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-3)

    run_cv(parser.parse_args())


if __name__ == "__main__":
    main()
