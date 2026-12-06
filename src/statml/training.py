"""Density-ratio estimation from source and target inputs only."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler

from .methods.logistic import C_GRID, fit_logistic
from .methods.ulsif import WIDTHS, PENALTIES, coefficients, geometry, kernel, squared_dist

KERNEL_GRID = list(product(WIDTHS, PENALTIES))


def folds(x, groups, seed):
    if groups is None:
        return list(KFold(5, shuffle=True, random_state=seed).split(x))
    return list(GroupKFold(5, shuffle=True, random_state=seed).split(x, groups=groups))


@dataclass
class RatioFits:
    scaler: StandardScaler
    logistic: LogisticRegression
    prior_odds: float
    centers: np.ndarray
    width: float
    alpha: np.ndarray
    parameters: dict

    def predict(self, x):
        z = self.scaler.transform(x)
        return {
            "Logistic": self.prior_odds * np.exp(self.logistic.decision_function(z)),
            "uLSIF": kernel(squared_dist(z, self.centers), self.width) @ self.alpha,
        }


def fit_ratios(source, target, seed, source_groups=None, target_groups=None):
    """Select each estimator by its own held-out loss, then refit on all inputs."""
    logistic_loss = np.zeros(len(C_GRID))
    ls_loss = np.zeros((len(WIDTHS), len(PENALTIES)))
    partitions = zip(folds(source, source_groups, seed), folds(target, target_groups, seed + 1))
    for fold, ((si, sv), (ti, tv)) in enumerate(partitions):
        scaler = StandardScaler().fit(np.vstack([source[si], target[ti]]))
        s, t, vs, vt = map(scaler.transform, (source[si], target[ti], source[sv], target[tv]))
        # Score posterior logits under the full development-set domain proportions.
        prior_adjustment = np.log(len(target) * len(s) / (len(source) * len(t)))
        for i, c in enumerate(C_GRID):
            model = fit_logistic(s, t, c)
            ls = model.decision_function(vs) + prior_adjustment
            lt = model.decision_function(vt) + prior_adjustment
            logistic_loss[i] += np.logaddexp(0, ls).sum() + np.logaddexp(0, -lt).sum()

        centers, median = geometry(s, t, seed + 2 + fold)
        ds, dt, dvs, dvt = [squared_dist(x, centers) for x in (s, t, vs, vt)]
        for i, factor in enumerate(WIDTHS):
            width = median * factor
            phi = kernel(ds, width)
            gram = phi.T @ phi / len(s)
            h = kernel(dt, width).mean(axis=0)
            alphas = np.column_stack([coefficients(gram, h, p) for p in PENALTIES])
            vs_weights = kernel(dvs, width) @ alphas
            vt_weights = kernel(dvt, width) @ alphas
            ls_loss[i] += 0.5 * (vs_weights**2).sum(axis=0) / len(source)
            ls_loss[i] -= vt_weights.sum(axis=0) / len(target)

    c = C_GRID[logistic_loss.argmin()]
    factor, penalty = KERNEL_GRID[ls_loss.argmin()]
    scaler = StandardScaler().fit(np.vstack([source, target]))
    s, t = map(scaler.transform, (source, target))
    centers, median = geometry(s, t, seed + 7)
    width = factor * median
    phi = kernel(squared_dist(s, centers), width)
    alpha = coefficients(phi.T @ phi / len(s), kernel(squared_dist(t, centers), width).mean(0), penalty)
    return RatioFits(scaler, fit_logistic(s, t, c), len(s) / len(t), centers, width, alpha,
                     {"C": c, "width_factor": factor, "width": width, "penalty": penalty})


def method_parameters(method, parameters):
    if method == "Logistic":
        return {"C": parameters["C"]}
    if method == "uLSIF":
        return {k: parameters[k] for k in ("width_factor", "width", "penalty")}
    return {}
