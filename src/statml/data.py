"""Sampling laws, exact synthetic scores and the fixed concrete split."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
NOISE_SD = 0.5


def synthetic_response(x, noise):
    x1, x2, x3 = x.T
    return x1 + x2 + x3 + x1**2 - 1 + x1*x2 + noise


def oracle_ratio(x, shift, mixture=False):
    if mixture:
        return np.exp(0.5) / np.cosh(x[:, 0])
    return np.exp(-x @ shift + 0.5 * (shift @ shift))


def target_scores(beta):
    excess = beta[0]**2 + np.sum((beta[1:] - 1)**2)
    # Target residual is (X1²-1) + X1*X2 + noise; terms are orthogonal.
    return {"excess": excess, "mse": 3 + NOISE_SD**2 + excess}


def concrete_split():
    path = ROOT / "data/Concrete_Data.xls"
    if hashlib.sha256(path.read_bytes()).hexdigest() != "710076c66b9ca3f8050e7942f3dcbdbe04013534daeb0077ffd3079a52d8e0c4":
        raise ValueError("Unexpected UCI workbook checksum")
    frame = pd.read_excel(path)
    assert frame.shape == (1030, 9) and "age" in frame.columns[7].lower()
    x, y = frame.iloc[:, :8].to_numpy(), frame.iloc[:, 8].to_numpy()
    groups = frame.groupby(list(frame.columns[:7]), sort=False).ngroup().to_numpy()
    split = GroupShuffleSplit(1, test_size=0.2, random_state=412)
    dev, test = next(split.split(x, groups=groups))
    split = GroupShuffleSplit(1, test_size=0.25, random_state=413)
    source, adapt = next(split.split(x[dev], groups=groups[dev]))
    return x, y, groups, dev[source], dev[adapt], test
