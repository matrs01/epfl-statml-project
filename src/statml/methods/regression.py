"""Unpenalized weighted least squares and weight diagnostics."""
import numpy as np


def plane(x, y, weights):
    if not np.all(np.isfinite(weights)) or weights.min() < 0 or weights.max() <= 0:
        raise ValueError("Weights must be finite, nonnegative and have positive mass")
    design = np.column_stack([np.ones(len(x)), x])
    scale = np.sqrt(weights / weights.max())
    return np.linalg.lstsq(scale[:, None] * design, scale*y, rcond=None)[0]


def diagnostics(weights):
    normalized = weights / weights.sum()
    return {"ess": 1 / (normalized @ normalized), "max_share": normalized.max()}
