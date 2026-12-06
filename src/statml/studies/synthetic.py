"""Direction, ratio-shape and coverage experiments on paired Gaussian draws."""
import numpy as np

from ..data import NOISE_SD, oracle_ratio, synthetic_response, target_scores
from ..methods.regression import diagnostics, plane
from ..training import fit_ratios, method_parameters

SOURCE_SIZES = (100, 500, 2000)
TARGET_SIZE = 1000
GRID = np.linspace(-3, 3, 121)


def synthetic_run(rep, n, case, base, noise, target, rng):
    delta = {"mean": 0, "coverage1": 1, "coverage2": 2}.get(case, 0)
    shift = np.array([-1., 0., -float(delta)])
    mixture = case == "mixture"
    x = base[:n] + shift
    if mixture:
        x[:, 0] += 2 * rng.integers(0, 2, n)
    if case == "control":
        shift = shift[::-1]
        x = x[:, ::-1]
    y = synthetic_response(x, noise[:n])
    weights = {"Ordinary": np.ones(n), "Oracle": oracle_ratio(x, shift, mixture)}
    curves, ratio_error, parameters = [], {}, {}
    if case != "control":
        fits = fit_ratios(x, target, 1000 + rep * 10)
        weights.update(fits.predict(x))
        parameters = fits.parameters
        if case in ("mean", "mixture") and n == 500:
            line = np.column_stack([GRID, np.zeros((len(GRID), 2))])
            values = fits.predict(line)
            values["Oracle"] = oracle_ratio(line, shift, mixture)
            for method, curve in values.items():
                curves.extend(dict(rep=rep, case=case, method=method, x1=z, weight=w)
                              for z, w in zip(GRID, curve))
            probe = rng.normal(size=(4000, 3)) + shift
            if mixture:
                probe[:, 0] += 2 * rng.integers(0, 2, len(probe))
            truth = oracle_ratio(probe, shift, mixture)
            for method, estimate in fits.predict(probe).items():
                ratio_error[method] = np.mean((estimate - truth)**2)
    rows = []
    for method, w in weights.items():
        beta = plane(x, y, w)
        rows.append(dict(rep=rep, case=case, n=n, method=method, a2=beta[2],
                         intercept=beta[0], a1=beta[1], a3=beta[3],
                         region_count=((x[:, 0] > 0) & (x[:, 2] > 0)).sum(),
                         ratio_mse=ratio_error.get(method), **target_scores(beta),
                         **diagnostics(w), **method_parameters(method, parameters)))
    return rows, curves


def synthetic_replicate(rep, rng, probe_rng):
    base = rng.normal(size=(max(SOURCE_SIZES), 3))
    noise = rng.normal(scale=NOISE_SD, size=len(base))
    target = rng.normal(size=(TARGET_SIZE, 3))
    settings = [(case, n) for n in SOURCE_SIZES for case in ("mean", "coverage1", "coverage2")]
    rows, curves = [], []
    for case, n in [*settings, ("control", 500), ("mixture", 500)]:
        batch, lines = synthetic_run(rep, n, case, base, noise, target, probe_rng)
        rows.extend(batch)
        curves.extend(lines)
    return rows, curves
