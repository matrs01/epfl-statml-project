"""Run all four experiments. One independent random seed per paired replicate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .data import ROOT
from .studies.concrete import concrete_replicate
from .studies.synthetic import synthetic_replicate


def replicate(rep):
    seeds = np.random.SeedSequence([412, rep]).spawn(3)
    rng, probe_rng, real_rng = map(np.random.default_rng, seeds)
    with threadpool_limits(1):
        rows, curves = synthetic_replicate(rep, rng, probe_rng)
        real = concrete_replicate(rep, real_rng)
    return rows, curves, real


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--results", "--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if min(args.reps, args.workers) < 1:
        parser.error("reps and workers must be positive")
    collected = [[], [], []]
    with ProcessPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(replicate, range(args.reps)), 1):
            for total, batch in zip(collected, result):
                total.extend(batch)
            if i % 10 == 0 or i == args.reps:
                print(f"Completed {i}/{args.reps} replicates", flush=True)
    raw = args.results / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(("synthetic", "curves", "concrete"), collected):
        pd.DataFrame(rows).to_csv(raw / f"{name}.csv.gz", index=False,
                                  compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()
