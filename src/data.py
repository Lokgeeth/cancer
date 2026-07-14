"""Data loading and preprocessing for the WDBC breast-cancer dataset.

The raw UCI file has 30 features (10 mean / 10 SE / 10 worst) per sample.
The assignment specifies a 20-feature input layer, so we keep the 10 "mean"
and 10 "worst" groups (the most clinically interpretable summary stats) and
drop the 10 "standard error" columns.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = "/Users/mohith/cancer/breast+cancer+wisconsin+diagnostic (1)/wdbc.data"

BASE_FEATURES = [
    "radius", "texture", "perimeter", "area", "smoothness",
    "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension",
]
COLUMNS = (
    ["id", "diagnosis"]
    + [f"{f}_mean" for f in BASE_FEATURES]
    + [f"{f}_se" for f in BASE_FEATURES]
    + [f"{f}_worst" for f in BASE_FEATURES]
)
SELECTED_FEATURES = [f"{f}_mean" for f in BASE_FEATURES] + [f"{f}_worst" for f in BASE_FEATURES]
assert len(SELECTED_FEATURES) == 20


def load_raw(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df["label"] = (df["diagnosis"] == "M").astype(np.float32)  # 1 = Malignant, 0 = Benign
    return df


def get_splits(path: str = DATA_PATH, seed: int = 42):
    """60/20/20 stratified train/val/test split, scaled on train statistics only."""
    df = load_raw(path)
    X = df[SELECTED_FEATURES].values.astype(np.float32)
    y = df["label"].values.astype(np.float32)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=seed
    )

    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    to_t = lambda a: torch.tensor(a, dtype=torch.float32)
    data = {
        "X_train": to_t(X_train), "y_train": to_t(y_train).view(-1, 1),
        "X_val": to_t(X_val), "y_val": to_t(y_val).view(-1, 1),
        "X_test": to_t(X_test), "y_test": to_t(y_test).view(-1, 1),
    }
    return data, scaler
