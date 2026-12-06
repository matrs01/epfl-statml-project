"""Independent checks on the reported results and study design."""
import numpy as np
import pandas as pd

from .data import ROOT, concrete_split, oracle_ratio, synthetic_response, target_scores
from .methods.regression import plane
from .studies.concrete import OLDER_RETENTION
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    raw = parser.parse_args().results / "raw"
    rng = np.random.default_rng(123)
    x = rng.normal(size=(400_000, 3))
    y = synthetic_response(x, rng.normal(scale=0.5, size=len(x)))
    for beta in ([0, 1, 1, 1], [-1, -1, 0, 1], [1, 1, 1, 1]):
        beta = np.array(beta)
        empirical = ((beta[0] + x @ beta[1:] - y)**2).mean()
        assert abs(empirical - target_scores(beta)["mse"]) < 0.1
    for mixture in (False, True):
        shift = np.array([-1., 0., 0.])
        source = x + shift
        if mixture:
            source[:, 0] += 2 * rng.integers(0, 2, len(x))
        w = oracle_ratio(source, shift, mixture)
        assert abs(w.mean() - 1) < 0.02
        expected = [1, 1, 1, 1] if mixture else [-1, -1, 0, 1]
        np.testing.assert_allclose(plane(source, synthetic_response(source, 0), np.ones(len(w))),
                                   expected, atol=0.03)
    x, _, groups, *pools = concrete_split()
    assert len(np.unique(np.concatenate(pools))) == len(x)
    for i, pool in enumerate(pools):
        for other in pools[:i]:
            assert not set(groups[pool]) & set(groups[other])
    s = pd.read_csv(raw / "synthetic.csv.gz")
    real = pd.read_csv(raw / "concrete.csv.gz")
    assert real.p_old.eq(OLDER_RETENTION).all()
    np.testing.assert_allclose(real.mse, real.rmse**2)
    reps = len(s.rep.unique())
    assert len(s) == 42 * reps
    expected_methods = {"Ordinary", "Uniform", "Oracle", "Logistic (all inputs)",
                        "uLSIF (all inputs)", "Logistic (age only)", "uLSIF (age only)"}
    assert set(real.rep) == set(s.rep)
    assert not real.duplicated(["rep", "method"]).any()
    assert all(set(draw.method) == expected_methods for _, draw in real.groupby("rep"))
    biased = real[real.method != "Uniform"]
    assert biased.groupby("rep").old_train.nunique().eq(1).all()
    assert np.isfinite(s[["mse", "ess", "a2", "max_share"]]).all().all()
    assert s.ess.between(1 - 1e-8, s.n + 1e-8).all()
    assert real.groupby("rep").n.nunique().eq(1).all()
    assert np.isfinite(real[["rmse", "old_rmse", "young_rmse"]]).all().all()
    oracle = s[(s.n == 500) & (s.method == "Oracle")]
    paired = oracle.pivot(index="rep", columns="case", values="ess")
    np.testing.assert_allclose(paired["control"], paired["mean"])
    print(f"Verified analytic scores, ratios, splits, paired weights and {reps} complete replicates.")


if __name__ == "__main__":
    main()
