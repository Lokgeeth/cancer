# Breast Cancer FFNN — Analytical Report

Dataset: UCI Wisconsin Diagnostic Breast Cancer (WDBC), 569 samples. The raw
file has 30 numeric features (10 mean / 10 standard-error / 10 "worst" per
cell-nucleus measurement) plus an ID and a diagnosis label (M = malignant,
B = benign). To match the assignment's 20-feature input layer, the 10 **mean**
and 10 **worst** feature groups are kept and the 10 standard-error columns are
dropped, since mean and worst-case tumor measurements are the more clinically
interpretable summary statistics. Split: 60% train / 20% validation / 20% test,
stratified by class, features standardized using training-set statistics only.
Code: `src/` (`data.py`, `models.py`, `training.py`, `part1..4_*.py`,
`dashboard.py`, `run_all.py`). Run `python3 src/run_all.py` to reproduce
everything below. Plots: `outputs/plots/`, composite: `outputs/plots/dashboard.png`.

## Part 1 — Baseline Architecture

Input(20) → FC1(10) → ReLU → FC2(10) → ReLU → FC3(10) → ReLU → FC4(10) → ReLU
→ FC5(10) → ReLU → FC6(1) → Sigmoid

| Layer | Weight shape | Bias shape | Params |
|---|---|---|---|
| fc1 (In→H1) | (10, 20) | (10,) | 210 |
| fc2 (H1→H2) | (10, 10) | (10,) | 110 |
| fc3 (H2→H3) | (10, 10) | (10,) | 110 |
| fc4 (H3→H4) | (10, 10) | (10,) | 110 |
| fc5 (H4→H5) | (10, 10) | (10,) | 110 |
| fc6 (H5→Out) | (1, 10) | (1,) | 11 |
| **Total** | | | **661** |

Verified against `sum(p.numel() for p in model.parameters())` = 661.

## Part 2 — Regularization & Early Stopping

Two models trained on identical data (`outputs/plots/part2_regularization_loss.png`):

- **Unregularized baseline** (Adam, lr=0.01, 300 fixed epochs, no BN/Dropout/early
  stopping): training loss collapses to ≈0 while validation loss bottoms out
  near epoch 207 (val_loss≈0.0003) then **rebounds to 0.28** by epoch 300 — a
  textbook overfitting signature once the tiny 661-parameter model starts
  memorizing training-set noise.
- **Regularized model** (BatchNorm1d + Dropout p=0.2 after every hidden layer,
  Early Stopping patience=10): validation loss tracks training loss closely
  and stopping fires at epoch 41; the best weights (epoch 31, val_loss=0.1038)
  are restored, discarding the 10 subsequent epochs of drift. BatchNorm
  stabilizes the input distribution to each layer (mitigating internal
  covariate shift) and Dropout prevents co-adapted feature detectors, both
  visibly narrowing the train/val gap versus the baseline.

## Part 3 — Optimizer × Loss Comparative Matrix

All four configurations use the regularized architecture (BatchNorm + Dropout
0.2) with early-stopping patience=10, isolating the optimizer/loss effect:

| Metric | SGD+MSE | SGD+BCE | Adam+MSE | Adam+BCE |
|---|---|---|---|---|
| Epochs to Converge | 90 | 46 | 33 | 31 |
| Final Training Loss | 0.0193 | 0.0929 | 0.0239 | 0.1140 |
| Final Validation Loss | 0.0160 | 0.0551 | 0.0166 | 0.1038 |
| Final Test Accuracy | 97.37% | 96.49% | 96.49% | **99.12%** |

Notes:
- **Adam converges 2-3x faster** than SGD+momentum (31-33 vs. 46-90 epochs) —
  its per-parameter adaptive learning rates handle this small, standardized
  feature space efficiently without manual LR tuning.
- **MSE loss values look numerically smaller than BCE's** for the same model
  quality — this is an artifact of the loss functions' different scales
  (MSE saturates near 0 for confident-correct sigmoid outputs, whereas BCE's
  log penalty keeps punishing residual uncertainty), not evidence that
  MSE-trained models are "better." BCE is the theoretically appropriate loss
  for a Bernoulli (binary) target since its gradient is better-conditioned
  near saturated sigmoid outputs, which is reflected in Adam+BCE's superior
  test accuracy despite a nominally "higher" loss value.
- **Adam+BCE is the best-performing configuration** (99.12% test accuracy) and
  is carried forward as the model for Part 4.

## Part 4 — Advanced Evaluation (Adam + BCELoss, Test Set)

- Accuracy curves: `outputs/plots/part4_accuracy_curves.png` — train/val
  accuracy rise together and plateau around 97-98%, restored at epoch 31,
  showing no train/val gap (low variance) and low bias.
- Confusion matrix (`outputs/plots/part4_confusion_matrix.png`):

|  | Predicted Benign | Predicted Malignant |
|---|---|---|
| **Actual Benign** | TN = 72 | FP = 0 |
| **Actual Malignant** | FN = 1 | TP = 41 |

### Clinical Metrics

| Metric | Formula | Value | Clinical meaning |
|---|---|---|---|
| Accuracy | (TP+TN)/N | 99.12% | Overall fraction correctly classified; can hide class-specific failure. |
| Precision | TP/(TP+FP) | 100.0% | Of all "malignant" predictions, 100% were truly malignant — zero false alarms here, so no unnecessary biopsies from this run. |
| Recall / Sensitivity | TP/(TP+FN) | 97.62% | Of all *actually malignant* cases, 97.62% were caught — the single most important metric in cancer screening, since a missed malignancy (FN) can delay life-saving treatment. |
| Specificity | TN/(TN+FP) | 100.0% | Of all actually benign cases, 100% were correctly cleared — avoids unnecessary patient anxiety/procedures. |
| F1-Score | 2·P·R/(P+R) | 98.80% | Harmonic mean balancing precision and recall into one number. |

- ROC curve: `outputs/plots/part4_roc_curve.png`, **AUC = 0.9944** — the model
  separates the two classes almost perfectly across all decision thresholds,
  not just at the default 0.5 cutoff.

### Reflection: Why AUC-ROC is safer than raw Accuracy for a clinical diagnostic tool

Accuracy is threshold-locked and prevalence-sensitive: with only 43/569
malignant cases (~37% here, and often far rarer in real screening
populations), a model that predicts "benign" for everyone would still score
high accuracy while missing every cancer (FN = all positives) — the single
worst possible clinical outcome. AUC-ROC instead measures the model's ability
to rank a randomly chosen malignant case above a randomly chosen benign case
across **every possible decision threshold**, so it is insensitive to class
imbalance and doesn't depend on having picked the "right" 0.5 cutoff. This
matters clinically because the operating threshold is a policy decision, not
a modeling one — a hospital may deliberately move the threshold to trade a
few more false positives (extra follow-up scans) for near-zero false
negatives (missed cancers), since the cost of FN (delayed cancer treatment)
vastly exceeds the cost of FP (an unnecessary but harmless follow-up test). A
high AUC guarantees good separation is *available* at some threshold; a
single accuracy number at a fixed 0.5 cutoff can look excellent while hiding
a dangerously low sensitivity for the minority (malignant) class — exactly
the failure mode accuracy alone would not reveal here, but the confusion
matrix, recall, and AUC all do.

## Summary of Deliverables

1. **Code**: `src/*.py` — modular, reproducible, run via `python3 src/run_all.py`.
2. **Visual dashboard**: `outputs/plots/dashboard.png` (composite) plus the
   individual panel PNGs in `outputs/plots/`.
3. **This report**: `outputs/report.md`.
