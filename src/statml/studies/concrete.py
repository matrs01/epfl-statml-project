"""Age-dependent recruitment on a fixed mix-disjoint UCI concrete split."""
import numpy as np

from ..data import concrete_split
from ..methods.regression import diagnostics, plane
from ..training import fit_ratios, method_parameters

OLDER_RETENTION = 0.10


def concrete_replicate(rep, rng):
    """Match the expected label budget of the original 80%/20% recruitment."""
    p_old = OLDER_RETENTION
    x, y, groups, candidates, adapt, test = concrete_split()
    older = x[candidates, 7] > 28
    p_young = 0.8 + (0.2 - p_old) * older.sum() / (~older).sum()
    q = np.where(older, p_old, p_young)
    accepted = rng.random(len(q)) < q
    source = candidates[accepted]
    uniform = rng.choice(candidates, len(source), replace=False)
    weights = {"Ordinary": np.ones(len(source)), "Oracle": 1/q[accepted],
               "Uniform": np.ones(len(uniform))}
    parameters = {}
    for inputs, columns in (("all inputs", slice(None)), ("age only", slice(7, 8))):
        xs = x[source, columns]
        fits = fit_ratios(xs, x[adapt, columns], 9000 + rep * 10,
                          groups[source], groups[adapt])
        for estimator, w in fits.predict(xs).items():
            method = f"{estimator} ({inputs})"
            weights[method] = w
            parameters[method] = method_parameters(estimator, fits.parameters)
    old = x[test, 7] > 28
    rows = []
    for method, w in weights.items():
        train = uniform if method == "Uniform" else source
        beta = plane(x[train], y[train], w)
        error = (beta[0] + x[test] @ beta[1:] - y[test])**2
        rows.append(dict(rep=rep, method=method, n=len(train), old_train=(x[train, 7] > 28).sum(),
                         weighted_old_share=np.average(x[train, 7] > 28, weights=w),
                         rmse=error.mean()**0.5, old_rmse=error[old].mean()**0.5,
                         young_rmse=error[~old].mean()**0.5, **diagnostics(w),
                         **parameters.get(method, {})))
        rows[-1].update(p_old=p_old, p_young=p_young, mse=error.mean(),
                        oldest_share=np.average(x[train, 7] >= 180, weights=w))
    return rows
