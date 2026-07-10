# Grad-CAM Guided Recursive Training for Mammography Classification

Code for my BSc dissertation (University of Exeter, 2026). A ResNet-50 is
trained to classify full-field mammograms from the INbreast dataset as low or
high probability of malignancy. The method under test is *recursive Grad-CAM
guidance*: after each optimiser step, the model generates a Grad-CAM saliency
map over its own input and that map is written into a second input channel
before the next step, so the model sees where it was previously looking.

## Headline finding

The recursive procedure improves on the plain classifier. A control experiment
shows that the improvement is not caused by the Grad-CAM feedback.

The control (`ablation`) is identical to the recursive model in every respect,
including the three optimiser steps taken per batch, except that the second
input channel is never populated and stays at zeros. It matches or beats the
full recursive model on every metric. The gain over the baseline therefore
appears to come from taking three gradient steps per batch, not from the
saliency signal.

Given a test set of 62 images containing 15 positives, and fold-to-fold
standard deviations of 0.09 to 0.15, none of the differences between the three
Stage 2 arms are separable from noise in any case. The honest summary is that
this experiment does not provide evidence that Grad-CAM feedback helps, and
does provide evidence that the extra optimiser steps do most of the work that
was initially attributed to it.

## Results

Held-out test set, mean and standard deviation over 5 cross-validation folds.
Each fold's model is selected by best validation PR-AUC.

| Variant | F1 | AUROC | PR-AUC | Accuracy |
|---|---|---|---|---|
| `baseline` (Stage 1, no recursion) | 0.515 ± 0.114 | 0.726 ± 0.051 | 0.581 ± 0.085 | 0.787 ± 0.067 |
| `recursive` (K=3, Grad-CAM channel) | 0.536 ± 0.091 | 0.774 ± 0.058 | 0.626 ± 0.098 | 0.777 ± 0.021 |
| `weighted` (K=3, confidence-scaled) | 0.575 ± 0.094 | 0.717 ± 0.102 | 0.629 ± 0.088 | 0.816 ± 0.037 |
| `ablation` (K=3, zeroed channel) | 0.573 ± 0.140 | 0.778 ± 0.089 | 0.654 ± 0.154 | 0.787 ± 0.064 |

PR-AUC is the primary metric. The dataset is roughly 3:1 negative to positive,
so accuracy is close to uninformative: predicting the negative class everywhere
scores about 0.76.

## Method

**Stage 1.** ResNet-50 pretrained on ImageNet. `conv1` is replaced with a
two-channel convolution whose first channel is initialised to the mean of the
pretrained RGB filters and whose second channel is initialised to zeros. The
classification head is replaced with a 2048 to 512 to 1 MLP. Everything except
`layer4` and the head is frozen. Trained with `BCEWithLogitsLoss`, with
`pos_weight` recomputed per fold from the training portion only.

**Stage 2.** Each fold warm starts from its Stage 1 checkpoint. `conv1` is
additionally unfrozen, since the heatmap channel starts at zero weight and can
otherwise never influence the forward pass. For each batch, the loop runs K
times: predict, backpropagate, step, then generate a Grad-CAM map from the
updated weights and write it into channel 1 for the next pass. K=3 throughout.
The heatmap is detached, so it acts purely as an input feature and no gradient
flows through the saliency map.

**Grad-CAM.** Standard formulation over the `layer4` activations. The class
score is `logits.abs().sum()`. Because the head emits one logit, taking the
absolute value makes the map explain whichever class the model predicted rather
than always explaining the positive class. Maps are ReLU'd, bilinearly
upsampled to 1024x1024, and min-max normalised per sample.

**Weighted variant.** The heatmap is multiplied by the model's confidence in
its own prediction, `max(p, 1-p)`. The intuition is that an unconfident model
produces an unreliable saliency map, and feeding it back at full strength
injects noise.

**Ablation variant.** Identical to `recursive`, but channel 1 is never written
to. This isolates the contribution of the saliency signal from the contribution
of the repeated optimiser steps.

Hyperparameters come from a 25-trial random search over learning rates, weight
decay, head width and dropout, ranked by validation PR-AUC. The winning
configuration uses a backbone learning rate an order of magnitude larger than
the head learning rate, which is the reverse of the usual fine tuning
heuristic.

## Repository layout

```
src/
    data.py       INbreast loading, transforms, stratified CV splits
    model.py      Two-channel ResNet-50, freezing, optimiser, scheduler
    gradcam.py    Grad-CAM, the heatmap channel, confidence weighting
    train.py      Recursive training loop, 5-fold CV driver
    evaluate.py   Metrics, recursive inference, held-out test evaluation
notebooks/
    01_data_exploration.ipynb    Class balance, sample images, normalisation stats
    02_gradcam_walkthrough.ipynb How the heatmap channel evolves across recursion
    03_results.ipynb             Cross-variant comparison and the ablation result
```

## Data

INbreast is a licensed dataset and is not included here. Access is granted by
its authors on request. See the [dataset
page](https://biokeanos.com/source/INBreast) for details.

The code expects the DICOMs to have been converted to PNG and arranged as:

```
<data_root>/
    train_png/{0_low_prob,1_high_prob}/*.png
    val_png/{0_low_prob,1_high_prob}/*.png
    test_png/{0_low_prob,1_high_prob}/*.png
```

Classes are the low and high probability of malignancy groupings of the BI-RADS
assessment score. `train_png` and `val_png` are concatenated into a 347-image
development set and re-split by stratified 5-fold cross validation.
`test_png` holds 62 images (47 negative, 15 positive) and is touched only by
`evaluate.py`.

The DICOM to PNG conversion script is not published.

## Reproducing

```bash
pip install -r requirements.txt

# Stage 1
python -m src.train --data-root $DATA --variant baseline --out checkpoints/baseline

# Stage 2, warm started from the matching Stage 1 fold
python -m src.train --data-root $DATA --variant recursive \
    --stage1-dir checkpoints/baseline --out checkpoints/recursive

python -m src.train --data-root $DATA --variant weighted \
    --stage1-dir checkpoints/baseline --out checkpoints/weighted

python -m src.train --data-root $DATA --variant ablation \
    --stage1-dir checkpoints/baseline --out checkpoints/ablation

# Held-out test set
python -m src.evaluate --data-root $DATA --variant recursive \
    --checkpoint-dir checkpoints/recursive --out results/recursive
```

All variants share fold assignment (seed 42), so the comparison between them is
paired rather than confounded by the split. Per-variant batch sizes (32, 16, 16,
8) were set by GPU memory at 1024x1024 resolution, not tuned.

Training was done on a single Colab GPU. A full 5-fold Stage 2 run takes several
hours, since each batch requires K forward passes, K backward passes and K-1
Grad-CAM computations.

## Limitations

**The split is at image level, not patient level.** INbreast contains roughly
410 images from about 115 patients, typically four views per patient. Because
the split was made over image identifiers, different views of the same breast
can fall on opposite sides of the train and test boundary. The reported test
metrics are therefore optimistic by an unknown amount. Patient identifiers are
recoverable from `INbreast.xls` and from the DICOM filenames, so a
patient-grouped re-split is possible and would be the first thing to fix.

**The test set is very small.** 62 images, 15 of them positive. A single
additional true positive moves recall by about 7 points. Fold-to-fold standard
deviation on F1 reaches 0.14. No claim here should be read as established.

**Model selection used the validation fold, and the test set was evaluated
once per variant.** No multiple-comparison correction was applied across the
four arms.

**Batch normalisation statistics.** Grad-CAM generation switches the model to
eval mode mid-batch and back. Running statistics are not updated by the extra
forward pass, but the recursion does mean the model performs several forward
passes over the same batch per step, with dropout active only on the training
passes.

## License

Code is released under the MIT License. See `LICENSE`.

The INbreast dataset is not covered by this license and is not redistributed.
