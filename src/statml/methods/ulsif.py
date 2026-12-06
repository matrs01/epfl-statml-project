"""Target-centered Gaussian basis and regularized uLSIF coefficient solve."""
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist, pdist

WIDTHS = (0.25, 0.5, 1, 2, 4)
PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1.0)


def kernel(distances, width):
    return np.exp(-distances / (2 * width**2))


def geometry(source, target, seed):
    rng = np.random.default_rng(seed)
    centers = target[rng.choice(len(target), min(50, len(target)), replace=False)]
    pooled = np.vstack([source, target])
    sample = pooled[rng.choice(len(pooled), min(256, len(pooled)), replace=False)]
    distances = pdist(sample)
    positive = distances[distances > 0]
    median = np.median(positive) if len(positive) else 1.0
    return centers, median


def squared_dist(x, centers):
    return cdist(x, centers, metric="sqeuclidean")


def coefficients(gram, target_mean, penalty):
    regularized = gram + penalty * np.eye(len(target_mean))
    return np.maximum(0, solve(regularized, target_mean, assume_a="pos"))
