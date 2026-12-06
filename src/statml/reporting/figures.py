"""Compute paired contrasts and regenerate the figures used in the report."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .labels import method_label


COLORS = {"Ordinary": "#66717b", "Oracle": "#202629", "Logistic": "#007774", "uLSIF": "#bd562c"}
LABELS = {"mean": "One-sided shift", "mixture": "Two-sided mixture"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#252b30", "figure.facecolor": "white", "pdf.fonttype": 42})


def slope_figure(synthetic, folder):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(6.8, 2.1), layout="constrained")
    names = ["intercept", "a1", "a2", "a3"]
    for ax, case, title in zip(axes, ("mean", "control"), ("Shift X₁", "Shift X₃")):
        arm = synthetic[(synthetic.n == 500) & (synthetic.case == case)]
        positions = np.arange(len(names))
        ax.scatter(positions, [0, 1, 1, 1], marker="x", color=COLORS["Logistic"], label="Target")
        for method, offset in (("Ordinary", -0.12), ("Oracle", 0.12)):
            values = arm.loc[arm.method == method, names]
            lower, upper = values.quantile([0.1, 0.9]).to_numpy()
            ax.vlines(positions + offset, lower, upper, color=COLORS[method], linewidth=1.4)
            ax.scatter(positions + offset, values.mean(), color=COLORS[method],
                       marker="o" if offset < 0 else "s", s=17, label=method_label(method))
        ax.set(title=title, xticks=positions, xticklabels=["Intercept", "X₁", "X₂", "X₃"])
    axes[0].set_ylabel("Fitted coefficient")
    axes[1].legend(frameon=False, fontsize=8, loc="lower center", ncol=2)
    fig.savefig(folder / "slopes.png", dpi=180)
    plt.close(fig)


def ratios_figure(curves, folder):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.55), layout="constrained")
    for ax, (case, title) in zip(axes, LABELS.items()):
        for method in ("Oracle", "Logistic", "uLSIF"):
            data = curves[(curves.case == case) & (curves.method == method)]
            q = data.groupby("x1").weight.quantile([0.1, 0.5, 0.9]).unstack()
            if method != "Oracle":
                ax.fill_between(q.index, q[0.1], q[0.9], color=COLORS[method], alpha=0.13)
            ax.plot(q.index, q[0.5], label=method_label(method), color=COLORS[method],
                    linestyle="--" if method == "Oracle" else "-", lw=1.7)
        ax.set(title=title, xlabel=r"$x_1$ (other inputs fixed at zero)", yscale="log",
               ylim=(0.02, 100), xlim=(-3, 3))
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Target / source ratio")
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(folder / "ratios.png", dpi=180)
    plt.close(fig)


def coverage_figure(summary, folder):
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.6), sharey=True, layout="constrained")
    for ax, n in zip(axes, (100, 500, 2000)):
        for j, method in enumerate(("Oracle", "Logistic", "uLSIF")):
            data = summary[(summary.n == n) & (summary.method == method)].set_index("case")
            data = data.loc[["mean", "coverage1", "coverage2"]]
            ax.errorbar(np.arange(3) + (j - 1)*0.055, data.gain, yerr=1.96*data.gain_mcse,
                        label=method_label(method), color=COLORS[method], lw=1.5, capsize=2, marker="o", ms=4)
        ax.axhline(6, color="#555555", ls=":", lw=1)
        ax.axhline(0, color="#555555", lw=0.75)
        ax.set(title=f"{n:,} source labels", xlabel=r"Extra shift $\delta$", xticks=[0, 1, 2])
    axes[0].set_ylabel("Target MSE gain over ordinary")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(folder / "coverage.png", dpi=180)
    plt.close(fig)
