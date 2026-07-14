"""Part 2: Batch Norm + Dropout + Early Stopping vs. an unregularized baseline.

Trains two models on the same data split:
  1. Plain baseline (no BN, no dropout, no early stopping) for a long fixed
     budget, to expose overfitting.
  2. Regularized model (BatchNorm + Dropout p=0.2 + Early Stopping patience=10).

Saves a side-by-side train/val loss plot to outputs/plots/.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import get_splits
from models import BaselineFFNN, RegularizedFFNN
from training import train_model

OUT_DIR = "/Users/mohith/cancer/outputs/plots"


def run():
    torch.manual_seed(42)
    data, _ = get_splits()

    # 1. Unregularized baseline, trained long enough to overfit, no early stopping.
    baseline = BaselineFFNN()
    baseline_result = train_model(
        baseline, data,
        optimizer=torch.optim.Adam(baseline.parameters(), lr=0.01),
        criterion=nn.BCELoss(),
        max_epochs=300,
        early_stopping_patience=None,
    )

    # 2. Regularized: BatchNorm + Dropout(0.2) + Early Stopping(patience=10).
    torch.manual_seed(42)
    reg_model = RegularizedFFNN(use_batchnorm=True, dropout_p=0.2)
    reg_result = train_model(
        reg_model, data,
        optimizer=torch.optim.Adam(reg_model.parameters(), lr=0.01),
        criterion=nn.BCELoss(),
        max_epochs=300,
        early_stopping_patience=10,
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    h = baseline_result["history"]
    axes[0].plot(h["train_loss"], label="Train Loss")
    axes[0].plot(h["val_loss"], label="Validation Loss")
    axes[0].set_title("Baseline (no BatchNorm / Dropout / Early Stopping)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    h2 = reg_result["history"]
    axes[1].plot(h2["train_loss"], label="Train Loss")
    axes[1].plot(h2["val_loss"], label="Validation Loss")
    axes[1].axvline(
        reg_result["best_epoch"] - 1, color="green", linestyle="--",
        label=f"Best epoch (restored) = {reg_result['best_epoch']}",
    )
    axes[1].set_title("BatchNorm + Dropout(0.2) + Early Stopping(patience=10)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("BCE Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle("Part 2: Regularization Impact on Training vs. Validation Loss")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/part2_regularization_loss.png", dpi=150)
    plt.close(fig)

    summary = (
        f"Baseline: ran {baseline_result['epochs_run']} epochs (no early stop), "
        f"final train_loss={h['train_loss'][-1]:.4f}, final val_loss={h['val_loss'][-1]:.4f}, "
        f"min val_loss={min(h['val_loss']):.4f} at epoch {h['val_loss'].index(min(h['val_loss']))+1}\n"
        f"Regularized: stopped_early={reg_result['stopped_early']} at epoch {reg_result['epochs_run']}, "
        f"restored best epoch={reg_result['best_epoch']}, "
        f"best val_loss={reg_result['history']['val_loss'][reg_result['best_epoch']-1]:.4f}"
    )
    print(summary)
    return baseline_result, reg_result, summary


if __name__ == "__main__":
    run()
