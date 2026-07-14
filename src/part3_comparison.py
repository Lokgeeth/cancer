"""Part 3: 2x2 comparative matrix — {SGD+momentum, Adam} x {MSELoss, BCELoss}.

Each configuration uses the same regularized architecture (BatchNorm +
Dropout p=0.2) and early stopping (patience=10) so the comparison isolates
the effect of optimizer/loss choice rather than architecture differences.
"""
import torch
import torch.nn as nn

from data import get_splits
from models import RegularizedFFNN
from training import train_model

CONFIGS = [
    ("SGD+MSE", "SGD", "MSE"),
    ("SGD+BCE", "SGD", "BCE"),
    ("Adam+MSE", "Adam", "MSE"),
    ("Adam+BCE", "Adam", "BCE"),
]


def make_optimizer(name: str, params):
    if name == "SGD":
        return torch.optim.SGD(params, lr=0.05, momentum=0.9)
    if name == "Adam":
        return torch.optim.Adam(params, lr=0.01)
    raise ValueError(name)


def make_criterion(name: str):
    if name == "MSE":
        return nn.MSELoss()
    if name == "BCE":
        return nn.BCELoss()
    raise ValueError(name)


@torch.no_grad()
def test_accuracy(model, data):
    model.eval()
    probs = model(data["X_test"])
    preds = (probs >= 0.5).float()
    return (preds == data["y_test"]).float().mean().item()


def run():
    data, _ = get_splits()
    results = {}
    for label, opt_name, loss_name in CONFIGS:
        torch.manual_seed(42)
        model = RegularizedFFNN(use_batchnorm=True, dropout_p=0.2)
        optimizer = make_optimizer(opt_name, model.parameters())
        criterion = make_criterion(loss_name)
        result = train_model(
            model, data, optimizer, criterion,
            max_epochs=300, early_stopping_patience=10,
        )
        acc = test_accuracy(result["model"], data)
        h = result["history"]
        results[label] = {
            "epochs_to_converge": result["best_epoch"],
            "final_train_loss": h["train_loss"][result["best_epoch"] - 1],
            "final_val_loss": h["val_loss"][result["best_epoch"] - 1],
            "test_accuracy": acc,
            "history": h,
            "model": result["model"],
        }
        print(f"{label:10s} epochs={result['best_epoch']:3d} "
              f"train_loss={results[label]['final_train_loss']:.4f} "
              f"val_loss={results[label]['final_val_loss']:.4f} "
              f"test_acc={acc:.4f}")
    return results


def format_table(results) -> str:
    rows = [
        ("Epochs to Converge", "epochs_to_converge", "{:d}"),
        ("Final Training Loss", "final_train_loss", "{:.4f}"),
        ("Final Validation Loss", "final_val_loss", "{:.4f}"),
        ("Final Test Accuracy", "test_accuracy", "{:.4f}"),
    ]
    header = "| Metric | " + " | ".join(l for l, _, _ in CONFIGS) + " |"
    sep = "|---" * (len(CONFIGS) + 1) + "|"
    lines = [header, sep]
    for label, key, fmt in rows:
        vals = [fmt.format(results[c[0]][key]) for c in CONFIGS]
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    results = run()
    print()
    print(format_table(results))
