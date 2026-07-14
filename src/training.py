"""Training loop with optional early stopping, used by Parts 2-4."""
import copy

import torch


class EarlyStopper:
    """Stops training when validation loss hasn't improved for `patience` epochs.

    Keeps a deep copy of the best-performing model's state_dict so the
    caller can restore it after training halts (discarding the overfit
    final weights).
    """

    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.counter = 0
        self.best_state = None
        self.best_epoch = 0

    def step(self, val_loss: float, model: torch.nn.Module, epoch: int) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
            self.best_epoch = epoch
        else:
            self.counter += 1
        return self.counter >= self.patience


@torch.no_grad()
def _binary_accuracy(probs: torch.Tensor, y: torch.Tensor) -> float:
    preds = (probs >= 0.5).float()
    return (preds == y).float().mean().item()


def train_model(
    model,
    data,
    optimizer,
    criterion,
    max_epochs: int = 300,
    early_stopping_patience: int | None = 10,
    verbose: bool = False,
):
    """Full-batch training (dataset is tiny: <=341 train rows).

    Returns: history dict with train/val loss & accuracy per epoch,
    the (possibly early-stopped) trained model, and metadata (epochs run,
    best epoch, whether early stopping fired).
    """
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    stopper = EarlyStopper(patience=early_stopping_patience) if early_stopping_patience else None
    stopped_early = False
    epochs_run = max_epochs

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        train_probs = model(X_train)
        loss = criterion(train_probs, y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            train_probs_eval = model(X_train)
            train_loss = criterion(train_probs_eval, y_train).item()
            train_acc = _binary_accuracy(train_probs_eval, y_train)

            val_probs = model(X_val)
            val_loss = criterion(val_probs, y_val).item()
            val_acc = _binary_accuracy(val_probs, y_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if verbose and epoch % 25 == 0:
            print(f"  epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        if stopper is not None:
            if stopper.step(val_loss, model, epoch):
                epochs_run = epoch
                stopped_early = True
                break

    if stopper is not None and stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
        best_epoch = stopper.best_epoch
    else:
        best_epoch = epochs_run

    return {
        "model": model,
        "history": history,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "stopped_early": stopped_early,
    }
