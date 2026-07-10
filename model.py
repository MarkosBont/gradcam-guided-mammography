"""Two-channel ResNet-50 backbone with an exposed `layer4` feature map.

The network takes a two-channel input:

    channel 0: the normalised grayscale mammogram
    channel 1: a Grad-CAM heatmap from the previous recursion step,
               or zeros on the first step

`ResNet50Layer4Wrapper.forward` optionally returns the `layer4` activation
alongside the logits. Grad-CAM needs the gradient of the class score with
respect to that activation, and returning it directly avoids the usual
forward and backward hook plumbing.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models

# Best configuration from the random hyperparameter search in
# `Non_Recursive_Model_HyperParameter_Tuning.ipynb` (25 trials, ranked by
# validation PR-AUC).
DEFAULT_HIDDEN = 512
DEFAULT_DROPOUT = 0.2
DEFAULT_LR_BACKBONE = 5e-4
DEFAULT_LR_HEAD = 2e-5
DEFAULT_WEIGHT_DECAY = 1e-3


class ResNet50Layer4Wrapper(nn.Module):
    """Wraps a torchvision ResNet so that `layer4` activations can be returned."""

    def __init__(self, resnet: nn.Module) -> None:
        super().__init__()
        self.resnet = resnet

    def forward(self, x: torch.Tensor, return_feature_maps: bool = False):
        r = self.resnet

        x = r.conv1(x)
        x = r.bn1(x)
        x = r.relu(x)
        x = r.maxpool(x)

        x = r.layer1(x)
        x = r.layer2(x)
        x = r.layer3(x)
        feature_maps = r.layer4(x)

        out = r.avgpool(feature_maps)
        out = torch.flatten(out, 1)
        logits = r.fc(out)  # shape (B, 1): a single logit for binary classification

        if return_feature_maps:
            return logits, feature_maps
        return logits


def build_model(
    device: torch.device | None = None,
    weights=models.ResNet50_Weights.IMAGENET1K_V2,
    hidden: int = DEFAULT_HIDDEN,
    dropout: float = DEFAULT_DROPOUT,
) -> ResNet50Layer4Wrapper:
    """Builds a fresh two-channel ResNet-50 with a binary classification head.

    `conv1` is replaced with a two-channel convolution. Its first channel is
    initialised with the mean of the pretrained RGB filters, which preserves
    the ImageNet edge and texture detectors for grayscale input. Its second
    channel is initialised to zeros, so that at the start of training the
    heatmap contributes nothing and the model is exactly equivalent to a
    grayscale-input ResNet. Whether the heatmap channel becomes useful is
    then something the optimiser decides, not something the initialisation
    forces.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = models.resnet50(weights=weights)

    old_conv1 = backbone.conv1
    new_conv1 = nn.Conv2d(
        in_channels=2,
        out_channels=old_conv1.out_channels,
        kernel_size=old_conv1.kernel_size,
        stride=old_conv1.stride,
        padding=old_conv1.padding,
        bias=(old_conv1.bias is not None),
    )

    with torch.no_grad():
        rgb_mean = old_conv1.weight.mean(dim=1, keepdim=True)
        new_conv1.weight[:, 0:1, :, :] = rgb_mean
        new_conv1.weight[:, 1:2, :, :] = 0.0
        if new_conv1.bias is not None:
            new_conv1.bias.zero_()

    backbone.conv1 = new_conv1

    in_features = backbone.fc.in_features
    backbone.fc = nn.Sequential(
        nn.Linear(in_features, hidden),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, 1),
    )

    return ResNet50Layer4Wrapper(backbone).to(device)


def freeze_backbone(model: ResNet50Layer4Wrapper, unfreeze_conv1: bool = False) -> None:
    """Freezes everything, then unfreezes `layer4`, the head, and optionally `conv1`.

    Only the last residual stage and the classification head are trained. The
    development set is small (347 images), so fine tuning the whole backbone
    overfits quickly.

    `unfreeze_conv1` is required for the recursive variants: the second input
    channel of `conv1` starts at zero, and if it stays frozen the heatmap can
    never influence the forward pass at all.
    """
    for p in model.resnet.parameters():
        p.requires_grad = False

    for p in model.resnet.layer4.parameters():
        p.requires_grad = True
    for p in model.resnet.fc.parameters():
        p.requires_grad = True

    if unfreeze_conv1:
        for p in model.resnet.conv1.parameters():
            p.requires_grad = True


def make_optimizer(
    model: nn.Module,
    lr_backbone: float = DEFAULT_LR_BACKBONE,
    lr_head: float = DEFAULT_LR_HEAD,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
) -> torch.optim.Optimizer:
    """AdamW with separate learning rates for the backbone and the head.

    Note that the search selected a backbone learning rate an order of
    magnitude larger than the head rate, which is the reverse of the usual
    fine tuning heuristic. The head is randomly initialised and small, so it
    fits fast; `layer4` is the part that has to adapt from natural images to
    mammograms.
    """
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if ".fc" in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )


def make_scheduler(optimizer: torch.optim.Optimizer):
    """Halves the learning rate after two epochs without PR-AUC improvement."""
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        threshold=1e-3,
        min_lr=1e-7,
    )
