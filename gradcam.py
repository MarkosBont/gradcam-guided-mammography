"""Grad-CAM generation and the heatmap feedback channel.

This is the core of the method. After each optimiser step the model produces
a Grad-CAM saliency map over its own input, and that map is written into the
second input channel before the next step. The model therefore sees, on step
k, where it was looking on step k-1.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def normalize_cam(cam: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Rescales each CAM in the batch to [0, 1] independently.

    Raw CAM magnitudes vary by orders of magnitude across samples and across
    training steps. Without per-sample normalisation the second input channel
    would carry an arbitrary scale that the network has to undo, and early in
    training it would swamp the grayscale channel.
    """
    b = cam.size(0)
    flat = cam.view(b, -1)
    cam_min = flat.min(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
    cam_max = flat.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
    return (cam - cam_min) / (cam_max - cam_min + eps)


@torch.enable_grad()
def generate_grad_cam(model, model_input: torch.Tensor) -> torch.Tensor:
    """Grad-CAM over `layer4`, upsampled to the input resolution.

    Returns a tensor of shape `(B, 1, H, W)` with values in [0, 1].

    Two implementation details worth stating.

    First, the class score is `logits.abs().sum()`. The head emits a single
    logit, so a negative logit means the model predicts the negative class.
    Taking the absolute value makes the CAM explain whichever class the model
    actually predicted, rather than always explaining the positive class.

    Second, the sum over the batch is safe. Feature map `i` only influences
    logit `i`, so the gradient of the summed score with respect to feature map
    `i` equals the gradient of score `i` alone. One backward pass therefore
    yields per-sample gradients with no cross-sample contamination.

    The model is switched to eval mode for the duration (batch norm running
    statistics should not be updated by this extra forward pass) and its
    previous mode is restored on exit.
    """
    was_training = model.training
    model.eval()
    model.zero_grad(set_to_none=True)

    logits, feature_maps = model(model_input, return_feature_maps=True)
    logits = logits.squeeze(1)

    score = logits.abs().sum()

    grads = torch.autograd.grad(
        outputs=score,
        inputs=feature_maps,
        retain_graph=False,
        create_graph=False,
    )[0]

    # Global average pool the gradients to get one importance weight per
    # feature map, then take the weighted sum of the feature maps.
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = (weights * feature_maps).sum(dim=1, keepdim=True)

    # Only positive evidence for the predicted class is retained.
    cam = F.relu(cam)

    cam = F.interpolate(
        cam,
        size=(model_input.size(2), model_input.size(3)),
        mode="bilinear",
        align_corners=False,
    )

    cam = normalize_cam(cam)

    if was_training:
        model.train()

    return cam


def to_two_channel(images: torch.Tensor) -> torch.Tensor:
    """Pads a single-channel batch with a zeroed heatmap channel."""
    if images.shape[1] == 2:
        return images
    if images.shape[1] != 1:
        raise ValueError(f"Expected 1 or 2 channels, got {images.shape[1]}.")
    zeros = torch.zeros_like(images)
    return torch.cat([images, zeros], dim=1)


def replace_heatmap_channel(
    two_channel_images: torch.Tensor, new_heatmaps: torch.Tensor
) -> torch.Tensor:
    """Swaps in a new second channel, leaving the grayscale channel untouched."""
    grayscale = two_channel_images[:, 0:1, :, :]
    return torch.cat([grayscale, new_heatmaps], dim=1)


def weight_heatmaps_by_confidence(
    heatmaps: torch.Tensor, probabilities: torch.Tensor
) -> torch.Tensor:
    """Scales each heatmap by the model's confidence in its own prediction.

    Confidence is `max(p, 1 - p)`, so it lies in [0.5, 1]. The intuition is
    that an unconfident model produces an unreliable saliency map, and feeding
    that map back at full strength injects noise. Scaling attenuates the
    channel when the model is unsure.
    """
    confidences = torch.max(probabilities, 1.0 - probabilities)
    return heatmaps * confidences.view(-1, 1, 1, 1)
