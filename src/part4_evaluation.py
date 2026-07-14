"""Part 4: Advanced evaluation of the best model (Adam + BCELoss) on the held-out test set.

Produces: accuracy curves, confusion matrix heatmap, clinical metrics
(precision/recall/sensitivity/specificity/F1), and ROC-AUC curve.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score, f1_score,
    roc_curve, auc,
)

from data import get_splits
from models import RegularizedFFNN
from training import train_model

OUT_DIR = "/Users/mohith/cancer/outputs/plots"


def get_best_model_result(data):
    """Re-trains the Adam+BCE configuration (best of the Part 3 matrix)."""
    torch.manual_seed(42)
    model = RegularizedFFNN(use_batchnorm=True, dropout_p=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.BCELoss()
    return train_model(model, data, optimizer, criterion, max_epochs=300, early_stopping_patience=10)


def plot_accuracy_curves(history, best_epoch):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(history["train_acc"], label="Training Accuracy")
    ax.plot(history["val_acc"], label="Validation Accuracy")
    ax.axvline(best_epoch - 1, color="green", linestyle="--", label=f"Restored epoch = {best_epoch}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Part 4: Training vs. Validation Accuracy (Adam + BCELoss)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/part4_accuracy_curves.png", dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cm, cmap="Blues")
    labels = ["Benign (0)", "Malignant (1)"]
    ax.set_xticks([0, 1]); ax.set_xticklabels(labels)
    ax.set_yticks([0, 1]); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Part 4: Confusion Matrix (Test Set)")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=16)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/part4_confusion_matrix.png", dpi=150)
    plt.close(fig)


def plot_roc(y_true, y_probs):
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.4f})", color="darkorange")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance (AUC = 0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Part 4: ROC Curve — Test Set")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/part4_roc_curve.png", dpi=150)
    plt.close(fig)
    return roc_auc


def run():
    data, _ = get_splits()
    result = get_best_model_result(data)
    model, history, best_epoch = result["model"], result["history"], result["best_epoch"]

    model.eval()
    with torch.no_grad():
        test_probs = model(data["X_test"]).squeeze(1).numpy()
    y_true = data["y_test"].squeeze(1).numpy()
    y_pred = (test_probs >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred)  # rows/cols: [Benign, Malignant]
    tn, fp, fn, tp = cm.ravel()

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)          # = Sensitivity (malignant recall)
    specificity = tn / (tn + fp)
    f1 = f1_score(y_true, y_pred)
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    plot_accuracy_curves(history, best_epoch)
    plot_confusion_matrix(cm)
    roc_auc = plot_roc(y_true, test_probs)

    metrics = {
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "accuracy": accuracy, "precision": precision, "recall_sensitivity": recall,
        "specificity": specificity, "f1_score": f1, "roc_auc": roc_auc,
    }
    print(metrics)
    return metrics, cm, (y_true, test_probs), history, best_epoch, model


if __name__ == "__main__":
    run()
