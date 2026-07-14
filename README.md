# Breast Cancer FFNN (PyTorch)

A feedforward neural network for benign vs. malignant classification on the
UCI Wisconsin Diagnostic Breast Cancer (WDBC) dataset — baseline architecture,
regularization (BatchNorm + Dropout + Early Stopping), a 2×2 optimizer/loss
comparison matrix, and full clinical evaluation (confusion matrix, ROC-AUC,
sensitivity/specificity).

## Dashboard

![Dashboard](outputs/plots/dashboard.png)

*Top row: training vs. validation loss, unregularized baseline (left, clearly
overfits after ~epoch 210) vs. BatchNorm + Dropout(0.2) + Early Stopping
(right, restores epoch 31). Bottom row: train/val accuracy curves, test-set
confusion matrix, and ROC curve (AUC = 0.9944) for the best model
(Adam + BCELoss).*

## Results

**Part 3 — 2×2 optimizer × loss comparison** (BatchNorm + Dropout 0.2 +
early stopping, patience=10, for all four configs):

| Metric | SGD+MSE | SGD+BCE | Adam+MSE | Adam+BCE |
|---|---|---|---|---|
| Epochs to Converge | 90 | 46 | 33 | 31 |
| Final Training Loss | 0.0193 | 0.0929 | 0.0239 | 0.1140 |
| Final Validation Loss | 0.0160 | 0.0551 | 0.0166 | 0.1038 |
| Final Test Accuracy | 97.37% | 96.49% | 96.49% | **99.12%** |

**Part 4 — best model (Adam + BCELoss) on the held-out test set:**

| Metric | Value |
|---|---|
| Accuracy | 99.12% |
| Precision | 100.0% |
| Recall / Sensitivity | 97.62% |
| Specificity | 100.0% |
| F1-Score | 98.80% |
| AUC-ROC | 0.9944 |

Confusion matrix: TN=72, FP=0, FN=1, TP=41.

Full write-up (architecture math, per-part discussion, and the clinical
AUC-vs-accuracy reflection): [outputs/report.md](outputs/report.md)

## Project layout

```
src/
  data.py                 # load WDBC, select 20 features, scale, stratified 60/20/20 split
  models.py                # BaselineFFNN (Part 1) and RegularizedFFNN (BN + Dropout, Parts 2-4)
  training.py               # full-batch training loop + EarlyStopper
  part1_architecture.py     # layer dims & trainable-parameter count
  part2_regularization.py   # baseline vs. regularized loss-curve comparison
  part3_comparison.py       # 2x2 optimizer x loss-function matrix
  part4_evaluation.py       # accuracy curves, confusion matrix, ROC-AUC, clinical metrics
  dashboard.py               # assembles the composite dashboard image
  run_all.py                 # runs Parts 1-4 end-to-end and regenerates all outputs
outputs/
  plots/                     # individual PNGs + dashboard.png
  report.md                  # analytical report
breast+cancer+wisconsin+diagnostic (1)/
  wdbc.data, wdbc.names      # UCI WDBC source data
```

## Architecture

Input(20) → [Linear(10) → BatchNorm → ReLU → Dropout(0.2)] × 5 → Linear(1) → Sigmoid

The unregularized baseline (`BaselineFFNN`) is the same 20→10×5→1 skeleton
without BatchNorm/Dropout, used in Part 1/2 to demonstrate overfitting.
Baseline has 661 trainable parameters.

Note: the raw WDBC file has 30 features (10 mean / 10 SE / 10 "worst"). To
match the assignment's 20-neuron input layer, this project uses the 10
**mean** + 10 **worst** feature groups and drops the 10 standard-error columns.

## Reproduce

```bash
python3 -m pip install torch scikit-learn pandas numpy matplotlib pillow
python3 src/run_all.py
```

Outputs are written to `outputs/`.
