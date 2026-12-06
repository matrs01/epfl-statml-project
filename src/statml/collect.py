"""Collect paired results, figures and a Markdown report from a completed run."""
import argparse
from pathlib import Path

import pandas as pd

from .data import ROOT
from .reporting.figures import coverage_figure, ratios_figure, slope_figure
from .reporting.markdown import write_report
from .reporting.labels import method_label


def paired(frame, keys, metric):
    """Positive gain favors the method; positive oracle gap favors the oracle."""
    index = [*keys, "rep"]
    wide = frame.pivot(index=index, columns="method", values=metric)
    if wide.isna().any().any():
        raise ValueError("Unpaired rows within a comparison")
    rows = []
    for method in wide:
        gain = wide["Ordinary"] - wide[method]
        gap = wide[method] - wide["Oracle"]
        rows.append(pd.DataFrame({"method": method, "score": wide[method], "gain": gain,
                                  "gap": gap, "loss": gain < 0}).reset_index())
    return pd.concat(rows, ignore_index=True)


def summarize_differences(table, keys):
    return table.groupby([*keys, "method"], as_index=False).agg(
        reps=("rep", "size"), score=("score", "mean"), gain=("gain", "mean"),
        gain_mcse=("gain", "sem"), gap=("gap", "mean"), gap_mcse=("gap", "sem"),
        loss_fraction=("loss", "mean"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    folder = parser.parse_args().results
    raw = folder / "raw"
    tables_dir = folder / "tables"
    figures_dir = folder / "figures"
    tables_dir.mkdir(exist_ok=True, parents=True)
    figures_dir.mkdir(exist_ok=True, parents=True)
    synthetic = pd.read_csv(raw / "synthetic.csv.gz")
    results = []
    for _, group in synthetic.groupby(["case", "n"]):
        results.append(paired(group, ["case", "n"], "mse"))
    summary = summarize_differences(pd.concat(results), ["case", "n"])
    diagnostics = synthetic.groupby(["case", "n", "method"], as_index=False).agg(
        slope1=("a1", "mean"), slope2=("a2", "mean"), slope3=("a3", "mean"), intercept=("intercept", "mean"), median_ess=("ess", "median"),
        mean_max_share=("max_share", "mean"), ratio_mse=("ratio_mse", "mean"))
    summary = summary.merge(diagnostics, on=["case", "n", "method"], validate="1:1")
    summary.assign(method=summary.method.map(method_label),
                   case=summary.case.replace({"control": "x3_shift"})).to_csv(
                       tables_dir / "synthetic.csv", index=False)
    real = pd.read_csv(raw / "concrete.csv.gz")
    tables = []
    for metric in ("mse", "rmse", "old_rmse", "young_rmse"):
        table = summarize_differences(paired(real, [], metric), [])
        tables.append(table.assign(metric=metric))
    concrete = pd.concat(tables, ignore_index=True)
    concrete.assign(method=concrete.method.map(method_label)).to_csv(
        tables_dir / "concrete.csv", index=False)
    slope_figure(synthetic, figures_dir)
    curves = pd.read_csv(raw / "curves.csv.gz")
    ratios_figure(curves, figures_dir)
    coverage_figure(summary, figures_dir)
    write_report(folder, summary, concrete, synthetic, real, curves)
    print(folder / "REPORT.md")


if __name__ == "__main__":
    main()
