"""Model definitions for the WDBC FFNN classifier.

Baseline: 20 -> 10 -> 10 -> 10 -> 10 -> 10 -> 1, ReLU hidden / Sigmoid output.
Regularized: same skeleton with optional BatchNorm1d and Dropout inserted
after every hidden Linear layer.
"""
import torch.nn as nn

IN_FEATURES = 20
HIDDEN = 10
N_HIDDEN_LAYERS = 5


class BaselineFFNN(nn.Module):
    """Plain 5x10 hidden-layer FFNN, no regularization (Part 1 baseline)."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(IN_FEATURES, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, HIDDEN)
        self.fc3 = nn.Linear(HIDDEN, HIDDEN)
        self.fc4 = nn.Linear(HIDDEN, HIDDEN)
        self.fc5 = nn.Linear(HIDDEN, HIDDEN)
        self.fc6 = nn.Linear(HIDDEN, 1)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.relu(self.fc3(x))
        x = self.relu(self.fc4(x))
        x = self.relu(self.fc5(x))
        return self.sigmoid(self.fc6(x))


class RegularizedFFNN(nn.Module):
    """Same 5x10 skeleton with optional BatchNorm1d and Dropout(p) per hidden layer.

    Order per hidden block: Linear -> BatchNorm -> ReLU -> Dropout.
    """

    def __init__(self, use_batchnorm: bool = True, dropout_p: float = 0.2):
        super().__init__()
        layers = []
        dims = [IN_FEATURES] + [HIDDEN] * N_HIDDEN_LAYERS
        for i in range(N_HIDDEN_LAYERS):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(nn.ReLU())
            if dropout_p > 0:
                layers.append(nn.Dropout(p=dropout_p))
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(HIDDEN, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.hidden(x)
        return self.sigmoid(self.output(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def layer_shapes_report(model: nn.Module) -> str:
    lines = []
    total = 0
    for name, p in model.named_parameters():
        lines.append(f"{name:20s} {tuple(p.shape)}  ({p.numel()} params)")
        total += p.numel()
    lines.append(f"TOTAL trainable parameters: {total}")
    return "\n".join(lines)
