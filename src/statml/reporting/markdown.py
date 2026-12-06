"""Render the four study results from the paired summaries."""
import pandas as pd

from ..data import concrete_split
from ..methods.ulsif import PENALTIES, WIDTHS
from .labels import method_label

METHODS = ("Ordinary", "Oracle", "Logistic", "uLSIF")


def table(headers, rows):
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *map(line, rows)])


def estimate(value, mcse):
    if pd.isna(mcse):
        return f"{value:.2f}"
    return f"{value:.2f} ± {mcse:.2f}"


def direction_section(summary):
    rows = []
    for case, label in (("mean", "X₁"), ("control", "X₃")):
        for method in ("Ordinary", "Oracle"):
            s = summary.loc[(case, 500, method)]
            coefficients = (s.intercept, s.slope1, s.slope2, s.slope3)
            rows.append([label, method_label(method), f"{s.score:.3f}", *(f"{v:.3f}" for v in coefficients)])
    results = table(["Shift", "Fit", "Target MSE", "Intercept", "X₁ slope", "X₂ slope", "X₃ slope"], rows)
    gain = summary.loc[("mean", 500, "Oracle")]
    control = summary.loc[("control", 500, "Oracle")]
    return f"""## 1. Do true weights recover the target-optimal plane?

### Setting

We fitted regression twice to the same 500 labelled source rows, first with equal weights and then with the true importance weights. For the main test, we moved the source mean of X₁ to −1. The best source plane becomes −1 − X₁ + X₃, with target MSE 9.25. Exact weighting recovers the target-optimal plane in the population, bringing MSE back to 3.25. We measured how closely the finite-sample weighted fit approached that benchmark.

In the second condition, we shifted the mean of X₃ to −1 by the same amount. The best source plane then stays at the target optimum. Swapping the two input columns and reusing the noise gives each row identical true weights across the two conditions.

### Results

{results}

The mean paired MSE gain was **{estimate(gain.gain, gain.gain_mcse)}** for the X₁ shift and **{estimate(control.gain, control.gain_mcse)}** for the X₃ shift.

![Mean fitted coefficients, central 80% of draws, and target-optimal coefficients](figures/slopes.png)

### Analysis

**When X₁ shifted, ordinary regression learned the wrong plane for the target. Weighting with the true ratio recovered most of the six-unit MSE improvement predicted by theory.** The clearest error was the X₁ slope: ordinary regression estimated {summary.loc[('mean', 500, 'Ordinary'), 'slope1']:.2f} on average when the correct target slope was +1. Weighting moved it to {gain.slope1:.2f}, also corrected much of the error in the intercept and X₂ slope, and brought mean target MSE down to {gain.score:.2f}, close to the best achievable linear-model MSE of 3.25.

**A covariate shift is harmless for a given model class when the same predictor minimizes loss in both populations.** We observed this for the X₃ shift. The plane captures the linear effect of X₃ exactly, and X₃ is independent of the inputs that enter the nonlinear terms. Moving its mean therefore leaves the best plane unchanged. Ordinary regression already fitted coefficients close to the target values, and weighting incurred a small finite-sample cost.

The two shifts had the same size and produced identical weights on paired observations. Their **direction** determined whether weighting helped: shifting X₁ changed the best linear approximation to the response, while shifting X₃ left it intact."""


def ratio_section(summary, curves):
    rows = []
    for case, label in (("mean", "One-sided"), ("mixture", "Mixture")):
        for method in METHODS:
            s = summary.loc[(case, 500, method)]
            ratio = "—" if pd.isna(s.ratio_mse) else f"{s.ratio_mse:.3f}"
            rows.append([label, method_label(method), f"{s.score:.3f}", estimate(s.gain, s.gain_mcse),
                         f"{s.gap:.3f}", ratio])
    results = table(["Source", "Fit", "Target MSE", "Gain ± MCSE", "Gap to true-weight fit", "Ratio MSE"], rows)
    slice_weights = curves[curves.case == "mean"].groupby(["method", "x1"]).weight.median()
    return f"""## 2. Can we estimate weights that improve the predictor?

### Setting

We reused the X₁ shift from Experiment 1. For a second source, each X₁ observation came with equal probability from N(−1, 1) or N(1, 1). X₂, X₃, the response law and the target population stayed fixed. Each method used the same 500 source labels. Logistic DRE and uLSIF also received the same 1,000 unlabelled target inputs.

### Results

{results}

![Median estimated and exact ratios along X₁ with the other coordinates fixed at zero](figures/ratios.png)

Shading spans the 10th to 90th percentiles. Ratio MSE measures squared weight error on 4,000 independent source inputs per draw across all three dimensions.

### Analysis

**Both methods can improve prediction, but each failed to recover the shape of the true weights in one of the two settings.** uLSIF learned the wrong right-tail behavior under the one-sided shift. Linear logistic weighting missed the central peak under the two-sided shift.

**One-sided shift.** In the left panel, as X₁ goes from 1 to 3 with the other inputs fixed at zero, the true weight rises from {slice_weights['Oracle', 1]:.2f} to {slice_weights['Oracle', 3]:.2f}. The median uLSIF estimate *falls* from {slice_weights['uLSIF', 1]:.2f} to {slice_weights['uLSIF', 3]:.2f}. It ranks these two inputs in the wrong order: the source observation that most needs upweighting gets the smaller weight. Logistic weighting follows the rising curve because its linear domain score can represent the true log-ratio, X₁ + ½. The prediction results show that even incorrect weights can help. uLSIF lowered target MSE from {summary.loc[('mean', 500, 'Ordinary'), 'score']:.2f} to {summary.loc[('mean', 500, 'uLSIF'), 'score']:.2f}, while logistic and true weighting reached {summary.loc[('mean', 500, 'Logistic'), 'score']:.2f} and {summary.loc[('mean', 500, 'Oracle'), 'score']:.2f}, respectively.

**Two-sided mixture.** Here the source contains too many extreme values of X₁ in both directions. Because the outcome includes X₁², both extremes raise the average outcome. Ordinary regression therefore fits an intercept near one, although the target intercept is zero. The weights need to be high near the center and low on both sides. A linear logistic score can increase or decrease across X₁, but cannot do both. It gave nearly constant weights and left the intercept at {summary.loc[('mixture', 500, 'Logistic'), 'intercept']:.2f}. uLSIF learned the central peak, lowered the intercept to {summary.loc[('mixture', 500, 'uLSIF'), 'intercept']:.2f}, and recovered {summary.loc[('mixture', 500, 'uLSIF'), 'gain']:.2f} of the {summary.loc[('mixture', 500, 'Oracle'), 'gain']:.2f} MSE units available with true weights."""


def coverage_section(summary, synthetic):
    rows = []
    for n in (100, 500, 2000):
        for case, delta in (("mean", 0), ("coverage1", 1), ("coverage2", 2)):
            arm = summary.loc[(case, n)]
            oracle = arm.loc["Oracle"]
            rows.append([n, delta, *(f"{arm.loc[m, 'gain']:.2f}" for m in METHODS[1:]),
                         f"{oracle.median_ess:.1f}", f"{oracle.loss_fraction:.0%}"])
    results = table(["Labels", "Extra shift δ", "Gain with true weights", "Logistic gain", "uLSIF gain",
                     "Median ESS with true weights", "True weights worse than ordinary"], rows)
    sparse = synthetic.query("n == 100 and case == 'coverage2' and method == 'Oracle'")
    true, logistic, ulsif = (summary.loc[("coverage2", 100, m)] for m in METHODS[1:])
    true_losses = round(true.loss_fraction * true.reps)
    large = summary.loc[("coverage2", 2000)]
    return f"""## 3. What happens when the source poorly covers the target?

### Setting

We kept the source mean of X₁ at −1 and moved the source mean of X₃ to −δ for δ = 0, 1 and 2. For each shift we fitted all four methods using 100, 500 or 2,000 labelled rows and the same 1,000 unlabelled target inputs. The X₃ shift leaves both optimal planes unchanged, so the population gain available from weighting stays at 6. This lets us vary coverage without also changing how much there is to correct.

### Results

{results}

![Paired prediction gains over ordinary regression as coverage and sample size change](figures/coverage.png)

Bars show ±1.96 Monte Carlo standard errors for mean gain. Effective sample size (ESS) is the squared sum of the weights divided by the sum of squared weights.

### Analysis

**With 100 labels and the poorest coverage (δ = 2), even the true weights gave higher target MSE than ordinary regression on {true_losses} of {len(sparse)} draws ({true.loss_fraction:.0%}).** Weighting still helped on average, but its mean gain fell from {summary.loc[('mean', 100, 'Oracle'), 'gain']:.2f} at δ = 0 to {true.gain:.2f} at δ = 2, even though the population gain stayed at six. A quarter of the target population has both X₁ > 0 and X₃ > 0. At δ = 2, {sparse.region_count.eq(0).sum()} of the {len(sparse)} source samples had no labels in that region. The single most heavily weighted row carried {true.mean_max_share:.0%} of the total true weight on average. The ratio was exact, yet the fitted plane depended heavily on which rare cases happened to be sampled.

**Logistic weighting followed true weighting across all three panels.** The Gaussian mean shifts give a log density ratio that is linear in the inputs, which the logistic model can represent. At δ = 2 with 100 labels, logistic weighting gained {logistic.gain:.2f} MSE units on average, but its largest weight still accounted for {logistic.mean_max_share:.0%} of the total on average, and it lost to ordinary regression on {logistic.loss_fraction:.0%} of draws. Learning the weights reproduced both the average benefit and the sensitivity to sparsely sampled cases.

**uLSIF spread the weight more evenly and was more reliable in the hardest setting.** Its largest weight averaged {ulsif.mean_max_share:.0%} of the total, and it lost to ordinary regression on {round(ulsif.loss_fraction * ulsif.reps)} of {int(ulsif.reps)} draws. Its mean gain of {ulsif.gain:.2f} was slightly higher than the {true.gain:.2f} with true weights, although the paired difference was only {-ulsif.gap:.2f} MSE units (Monte Carlo standard error {ulsif.gap_mcse:.2f}). With 500 or 2,000 labels, true and logistic weighting achieved larger mean gains than uLSIF at every shift. At δ = 2 with 2,000 labels, the gains were {large.loc['Oracle', 'gain']:.2f} (true), {large.loc['Logistic', 'gain']:.2f} (logistic) and {large.loc['uLSIF', 'gain']:.2f} (uLSIF). The less concentrated uLSIF weights carried less downside when labels were scarce. With more labels, following the true ratio more closely gave the better average prediction."""


def concrete_section(summary, real):
    rows = []
    summary = summary.set_index(["metric", "method"])
    for method in ("Uniform", "Ordinary", "Oracle", "Logistic (all inputs)", "uLSIF (all inputs)",
                   "Logistic (age only)", "uLSIF (age only)"):
        mse = summary.loc[("mse", method)]
        rmse = summary.loc[("rmse", method)]
        sample = "No induced covariate shift" if method == "Uniform" else "Age-induced covariate shift"
        weighting = "Equal weights" if method in ("Uniform", "Ordinary") else method_label(method)
        rows.append([sample, weighting, f"{mse.score:.1f}", estimate(mse.gain, mse.gain_mcse),
                     f"{rmse.score:.2f}", f"{summary.loc[('young_rmse', method), 'score']:.2f}",
                     f"{summary.loc[('old_rmse', method), 'score']:.2f}"])
    results = table(["Training sample", "Regression weights", "MSE (MPa²)", "MSE gain ± MCSE",
                     "RMSE (MPa)", "≤28 days RMSE", ">28 days RMSE"], rows)
    counts = real.groupby("method")[["n", "old_train", "weighted_old_share", "oldest_share"]].mean()
    mse_by_draw = real.pivot(index="rep", columns="method", values="mse")
    input_gain = {method: mse_by_draw[f"{method} (age only)"] - mse_by_draw[f"{method} (all inputs)"]
                  for method in ("Logistic", "uLSIF")}
    logistic = summary.loc[("mse", "Logistic (all inputs)")]
    ulsif = summary.loc[("mse", "uLSIF (all inputs)")]
    all_input_fits = real.loc[real.method == "uLSIF (all inputs)"]
    widest = all_input_fits.width_factor.eq(max(WIDTHS)).sum()
    strongest = all_input_fits.penalty.eq(max(PENALTIES)).sum()
    relative_weight = real.p_young.iloc[0] / real.p_old.iloc[0]
    x, _, _, candidates, adapt, test = concrete_split()
    return f"""## 4. Does weighting repair biased recruitment on real data?

### Setting

We reserved {len(candidates)} rows for recruitment, {len(adapt)} unlabelled rows for adaptation, and {len(test)} rows for target testing. We split the data by concrete recipe. All specimens with the same amounts of the seven ingredients went into the same set, even if their strengths were measured at different ages. This let us evaluate prediction on recipes unseen during training and adaptation. Within each draw, the biased and uniformly recruited training samples had exactly the same size, averaging {counts.loc['Ordinary', 'n']:.1f} labels. The biased samples contained only {counts.loc['Ordinary', 'old_train']:.1f} older specimens on average, compared with {counts.loc['Uniform', 'old_train']:.1f} in the uniformly recruited samples.

In the main comparison, logistic regression and uLSIF estimated weights from all eight inputs, with no indication of which variable governed recruitment. We then fitted each estimator again using age alone, giving it the identity of that variable. Both versions learned from the same source and adaptation specimens, with the same recipe-grouped validation folds and tuning grids. Every strength regression used age and all seven ingredient quantities. Only the inputs used to learn the weights changed between the two versions.

### Results

{results}

The first two rows fit the same unweighted regression to equal-sized samples. In the first row, every candidate had the same chance of selection. In the second, specimens older than 28 days were recruited less often. All MSE gains are relative to the second row. MSE and RMSE are computed on the common test set before averaging over draws. Subgroup RMSE is in MPa.

### Analysis

**Biased recruitment hurt prediction, and the true weights repaired most of that loss.** At the same label budget, under-recruiting older specimens increased overall MSE by {summary.loc[('mse', 'Uniform'), 'gain']:.1f} MPa² relative to uniform recruitment. Weighting those same biased rows by their true weights recovered {summary.loc[('mse', 'Oracle'), 'gain']:.1f} MPa². The benefit came from older specimens, whose RMSE fell from {summary.loc[('old_rmse', 'Ordinary'), 'score']:.2f} to {summary.loc[('old_rmse', 'Oracle'), 'score']:.2f} MPa. Younger-specimen RMSE rose from {summary.loc[('young_rmse', 'Ordinary'), 'score']:.2f} to {summary.loc[('young_rmse', 'Oracle'), 'score']:.2f} MPa. Even exact weighting left higher mean target loss than recruiting a representative sample in the first place.

**With all eight inputs, logistic weighting recovered {logistic.gain:.1f} of the {summary.loc[('mse', 'Oracle'), 'gain']:.1f} MPa² recovered by true weighting.** Specimens older than 28 days made up {counts.loc['Ordinary', 'weighted_old_share']:.1%} of the biased sample on average and {(x[adapt, 7] > 28).mean():.1%} of the adaptation sample. Logistic weighting raised their average share of the training weight to {counts.loc['Logistic (all inputs)', 'weighted_old_share']:.1%}, bringing their test RMSE down from {summary.loc[('old_rmse', 'Ordinary'), 'score']:.2f} to {summary.loc[('old_rmse', 'Logistic (all inputs)'), 'score']:.2f} MPa. Logistic weighting still lost to ordinary regression on {logistic.loss_fraction:.0%} of draws.

**With all eight inputs, uLSIF missed the jump in the true weights at 28 days.** Each older specimen should receive {relative_weight:.2f} times the weight of a younger one. Cross-validation selected the widest Gaussian kernels on {widest} of {len(all_input_fits)} draws and the strongest penalty on {strongest}. With such broad kernels, specimens of different ages can have very similar kernel values. The fitted weights were nearly constant. Older specimens received {counts.loc['uLSIF (all inputs)', 'weighted_old_share']:.1%} of the total training weight, essentially their share in unweighted regression. Using the true weights gave those same specimens {counts.loc['Oracle', 'weighted_old_share']:.1%}. The regression therefore still fitted mostly younger specimens. Mean target MSE rose by {-ulsif.gain:.2f} MPa², and uLSIF did worse than unweighted regression on {ulsif.loss_fraction:.0%} of draws.

**With age alone, uLSIF detected the shift but gave too little weight to the oldest specimens.** The true weight stays equally high at every age above 28 days. Age-only uLSIF raised the total share for older specimens to {counts.loc['uLSIF (age only)', 'weighted_old_share']:.1%}, but specimens aged 180 days or more received only {counts.loc['uLSIF (age only)', 'oldest_share']:.1%} of the total, compared with {counts.loc['Oracle', 'oldest_share']:.1%} under true weighting. This matters for a straight-line fit because the oldest observations can have a large influence on the age slope. Across specimens older than 28 days, test RMSE averaged {summary.loc[('old_rmse', 'uLSIF (age only)'), 'score']:.2f} MPa with age-only uLSIF, {summary.loc[('old_rmse', 'Ordinary'), 'score']:.2f} with equal weights and {summary.loc[('old_rmse', 'Oracle'), 'score']:.2f} with true weights.

Knowing which variable drove recruitment gave neither estimator a clear advantage in average target MSE on this split. Moving from age alone to all eight inputs lowered mean MSE by {estimate(input_gain['Logistic'].mean(), input_gain['Logistic'].sem())} MPa² for logistic weighting and {estimate(input_gain['uLSIF'].mean(), input_gain['uLSIF'].sem())} MPa² for uLSIF (paired differences ± MCSE).

We chose the 10% recruitment rate after examining several rates on this split. The repeated draws tell us how sensitive these conclusions are to which source specimens received labels. Generalization to new ingredient mixes would require a separate test."""


def write_report(folder, summary, concrete, synthetic, real, curves):
    summary = summary.set_index(["case", "n", "method"]).sort_index()
    p_old, p_young = real.iloc[0][["p_old", "p_young"]]
    intro = f"""# When does importance weighting improve a linear predictor?

## Research questions

We train a regression model on a labelled sample (the **source**) and want it to predict well in another population (the **target**). Under **covariate shift**, the same inputs follow the same outcome law in both populations, but some inputs are more common in one population than in the other. **Importance weighting** gives more influence to training observations that are underrepresented relative to the target, and less to those that are overrepresented. For any fixed predictor, the expected loss on the source population, weighted by the true importance weights, equals its expected loss on the target population. We test how well this principle works when we fit a predictor to a finite training sample.

1. **Does weighting correct a prediction error when the true weights are known?** We first measure how much weighting helps when biased sampling changes the best linear predictor. We then examine an equally strong shift under which ordinary regression already learns the right predictor.
2. **On synthetic data, how much of the improvement from true weights can we recover with learned weights?** We learn weights from source and target inputs using logistic regression and unconstrained least-squares importance fitting (uLSIF). For each method, we use its weights to fit the same outcome model and compare its target prediction error with the error achieved using the true weights.
3. **What happens when the source contains few labelled examples of cases common in the target?** Using synthetic data, we vary source coverage and sample size to measure how much weighting improves prediction on average and how often it makes prediction worse on an individual draw.
4. **Can learned weights reduce the prediction error caused by biased sampling on real data?** We compare ordinary regression trained on representative and biased samples of the same size. We learn weights from all available inputs, then test whether identifying the variable responsible for recruitment helps either estimator.

## Tasks and evaluation

### Synthetic regression and its target solution

Let X₁, X₂ and X₃ denote the three inputs, Y the outcome, and ε independent, zero-mean Gaussian noise with standard deviation 0.5. The target inputs are independent standard Gaussians. Both populations share the response law

**Y = X₁ + X₂ + X₃ + (X₁² − 1) + X₁X₂ + ε**.

The conditional mean contains curvature and an interaction. We fit the same linear predictor **b + a₁X₁ + a₂X₂ + a₃X₃** throughout. On the target, the two omitted terms have mean zero and are uncorrelated with each raw input. The best linear predictor is therefore **X₁ + X₂ + X₃**. Its target mean squared error (MSE) is **3.25**. The quadratic term contributes 2, the interaction 1 and the noise 0.25. For a fitted intercept *b* and slopes *aⱼ*, the exact target MSE is 3.25 + b² + Σⱼ(aⱼ − 1)². We use this expression to score every fit.

### Real-data task on the UCI Concrete Compressive Strength dataset

We use the UCI Concrete Compressive Strength dataset to predict a specimen’s measured strength in megapascals (MPa) from its curing age and the quantities of seven ingredients. The target is the original specimen population. We create a biased source by recruiting each candidate with probability **{p_old:.0%} above 28 days** and **{p_young:.2%} at or below 28 days**. The recruitment coin depends only on observed age. For specimens with the same inputs, recruitment therefore preserves the conditional strength distribution.

### Fitting and scoring

All outcome models use unpenalized least squares. Ordinary regression gives every source row equal weight. The fit labelled **True weights** uses the known ratio on those same observations. Logistic density-ratio estimation (DRE) fits a domain classifier and converts its odds to weights, correcting for source and target sample counts. Unconstrained least-squares importance fitting (uLSIF) estimates the ratio directly with 50 Gaussian kernels centered on target training inputs.

Five-fold validation uses inputs and domain labels only. Logistic DRE selects its penalty by domain log loss. uLSIF selects bandwidth and penalty by held-out least-squares ratio loss. Scaling and kernel centers use the training folds, and concrete folds group repeated ingredient mixes.

Results average {synthetic.rep.nunique()} replicates per condition. **Gain** is ordinary loss minus weighted loss on the same draw. A positive value means better target prediction. **Gap to true-weight fit** is the method’s loss minus the loss of a regression fitted to the same rows with the true weights. Where shown, ± denotes one Monte Carlo standard error (MCSE) of the mean paired difference, unless a figure specifies otherwise."""
    outputs = """## Results files

- [Synthetic summaries](tables/synthetic.csv) and [concrete summaries](tables/concrete.csv) include paired gains, gaps to the fit using true weights, Monte Carlo errors and loss frequencies.
- [Synthetic fits](raw/synthetic.csv.gz), [weight curves](raw/curves.csv.gz) and [concrete fits](raw/concrete.csv.gz) contain the replicate-level results, including the selected hyperparameters.
- The direct ratio estimator follows [Kanamori, Hido and Sugiyama (2009)](https://www.jmlr.org/papers/v10/kanamori09a.html). Concrete measurements are from [Yeh, UCI Concrete Compressive Strength](https://doi.org/10.24432/C5PK67)."""
    sections = [intro, direction_section(summary), ratio_section(summary, curves),
                coverage_section(summary, synthetic), concrete_section(concrete, real), outputs]
    (folder / "REPORT.md").write_text("\n\n".join(sections) + "\n", encoding="utf-8")
