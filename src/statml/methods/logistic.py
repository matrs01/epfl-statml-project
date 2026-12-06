"""Logistic domain classifier for odds-based density ratios."""
import numpy as np
from sklearn.linear_model import LogisticRegression

C_GRID = (0.01, 0.1, 1, 10, 100)


def fit_logistic(source, target, c):
    labels = np.r_[np.zeros(len(source)), np.ones(len(target))]
    return LogisticRegression(C=c, max_iter=500, tol=1e-8).fit(np.vstack([source, target]), labels)
