# When does importance weighting improve a linear predictor?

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

We use the UCI Concrete Compressive Strength dataset to predict a specimen’s measured strength in megapascals (MPa) from its curing age and the quantities of seven ingredients. The target is the original specimen population. We create a biased source by recruiting each candidate with probability **10% above 28 days** and **83.53% at or below 28 days**. The recruitment coin depends only on observed age. For specimens with the same inputs, recruitment therefore preserves the conditional strength distribution.

### Fitting and scoring

All outcome models use unpenalized least squares. Ordinary regression gives every source row equal weight. The fit labelled **True weights** uses the known ratio on those same observations. Logistic density-ratio estimation (DRE) fits a domain classifier and converts its odds to weights, correcting for source and target sample counts. Unconstrained least-squares importance fitting (uLSIF) estimates the ratio directly with 50 Gaussian kernels centered on target training inputs.

Five-fold validation uses inputs and domain labels only. Logistic DRE selects its penalty by domain log loss. uLSIF selects bandwidth and penalty by held-out least-squares ratio loss. Scaling and kernel centers use the training folds, and concrete folds group repeated ingredient mixes.

Results average 100 replicates per condition. **Gain** is ordinary loss minus weighted loss on the same draw. A positive value means better target prediction. **Gap to true-weight fit** is the method’s loss minus the loss of a regression fitted to the same rows with the true weights. Where shown, ± denotes one Monte Carlo standard error (MCSE) of the mean paired difference, unless a figure specifies otherwise.

## 1. Do true weights recover the target-optimal plane?

### Setting

We fitted regression twice to the same 500 labelled source rows, first with equal weights and then with the true importance weights. For the main test, we moved the source mean of X₁ to −1. The best source plane becomes −1 − X₁ + X₃, with target MSE 9.25. Exact weighting recovers the target-optimal plane in the population, bringing MSE back to 3.25. We measured how closely the finite-sample weighted fit approached that benchmark.

In the second condition, we shifted the mean of X₃ to −1 by the same amount. The best source plane then stays at the target optimum. Swapping the two input columns and reusing the noise gives each row identical true weights across the two conditions.

### Results

| Shift | Fit | Target MSE | Intercept | X₁ slope | X₂ slope | X₃ slope |
| --- | --- | --- | --- | --- | --- | --- |
| X₁ | Ordinary | 9.296 | -1.000 | -0.996 | -0.003 | 1.001 |
| X₁ | True weights | 3.497 | -0.055 | 0.887 | 0.939 | 0.990 |
| X₃ | Ordinary | 3.298 | -0.016 | 1.004 | 0.997 | 0.988 |
| X₃ | True weights | 3.360 | -0.020 | 1.019 | 1.001 | 0.986 |

The mean paired MSE gain was **5.80 ± 0.10** for the X₁ shift and **-0.06 ± 0.01** for the X₃ shift.

![Mean fitted coefficients, central 80% of draws, and target-optimal coefficients](figures/slopes.png)

### Analysis

**When X₁ shifted, ordinary regression learned the wrong plane for the target. Weighting with the true ratio recovered most of the six-unit MSE improvement predicted by theory.** The clearest error was the X₁ slope: ordinary regression estimated -1.00 on average when the correct target slope was +1. Weighting moved it to 0.89, also corrected much of the error in the intercept and X₂ slope, and brought mean target MSE down to 3.50, close to the best achievable linear-model MSE of 3.25.

**A covariate shift is harmless for a given model class when the same predictor minimizes loss in both populations.** We observed this for the X₃ shift. The plane captures the linear effect of X₃ exactly, and X₃ is independent of the inputs that enter the nonlinear terms. Moving its mean therefore leaves the best plane unchanged. Ordinary regression already fitted coefficients close to the target values, and weighting incurred a small finite-sample cost.

The two shifts had the same size and produced identical weights on paired observations. Their **direction** determined whether weighting helped: shifting X₁ changed the best linear approximation to the response, while shifting X₃ left it intact.

## 2. Can we estimate weights that improve the predictor?

### Setting

We reused the X₁ shift from Experiment 1. For a second source, each X₁ observation came with equal probability from N(−1, 1) or N(1, 1). X₂, X₃, the response law and the target population stayed fixed. Each method used the same 500 source labels. Logistic DRE and uLSIF also received the same 1,000 unlabelled target inputs.

### Results

| Source | Fit | Target MSE | Gain ± MCSE | Gap to true-weight fit | Ratio MSE |
| --- | --- | --- | --- | --- | --- |
| One-sided | Ordinary | 9.296 | 0.00 ± 0.00 | 5.799 | — |
| One-sided | True weights | 3.497 | 5.80 ± 0.10 | 0.000 | — |
| One-sided | Logistic | 3.490 | 5.81 ± 0.09 | -0.007 | 0.063 |
| One-sided | uLSIF | 4.280 | 5.02 ± 0.08 | 0.783 | 1.148 |
| Mixture | Ordinary | 4.309 | 0.00 ± 0.00 | 1.032 | — |
| Mixture | True weights | 3.277 | 1.03 ± 0.03 | 0.000 | — |
| Mixture | Logistic | 4.297 | 0.01 ± 0.01 | 1.020 | 0.231 |
| Mixture | uLSIF | 3.343 | 0.97 ± 0.03 | 0.066 | 0.116 |

![Median estimated and exact ratios along X₁ with the other coordinates fixed at zero](figures/ratios.png)

Shading spans the 10th to 90th percentiles. Ratio MSE measures squared weight error on 4,000 independent source inputs per draw across all three dimensions.

### Analysis

**Both methods can improve prediction, but each failed to recover the shape of the true weights in one of the two settings.** uLSIF learned the wrong right-tail behavior under the one-sided shift. Linear logistic weighting missed the central peak under the two-sided shift.

**One-sided shift.** In the left panel, as X₁ goes from 1 to 3 with the other inputs fixed at zero, the true weight rises from 4.48 to 33.12. The median uLSIF estimate *falls* from 3.58 to 1.14. It ranks these two inputs in the wrong order: the source observation that most needs upweighting gets the smaller weight. Logistic weighting follows the rising curve because its linear domain score can represent the true log-ratio, X₁ + ½. The prediction results show that even incorrect weights can help. uLSIF lowered target MSE from 9.30 to 4.28, while logistic and true weighting reached 3.49 and 3.50, respectively.

**Two-sided mixture.** Here the source contains too many extreme values of X₁ in both directions. Because the outcome includes X₁², both extremes raise the average outcome. Ordinary regression therefore fits an intercept near one, although the target intercept is zero. The weights need to be high near the center and low on both sides. A linear logistic score can increase or decrease across X₁, but cannot do both. It gave nearly constant weights and left the intercept at 0.98. uLSIF learned the central peak, lowered the intercept to 0.20, and recovered 0.97 of the 1.03 MSE units available with true weights.

## 3. What happens when the source poorly covers the target?

### Setting

We kept the source mean of X₁ at −1 and moved the source mean of X₃ to −δ for δ = 0, 1 and 2. For each shift we fitted all four methods using 100, 500 or 2,000 labelled rows and the same 1,000 unlabelled target inputs. The X₃ shift leaves both optimal planes unchanged, so the population gain available from weighting stays at 6. This lets us vary coverage without also changing how much there is to correct.

### Results

| Labels | Extra shift δ | Gain with true weights | Logistic gain | uLSIF gain | Median ESS with true weights | True weights worse than ordinary |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | 0 | 5.56 | 5.59 | 4.53 | 41.5 | 1% |
| 100 | 1 | 5.32 | 5.35 | 4.71 | 22.3 | 0% |
| 100 | 2 | 4.10 | 4.14 | 4.46 | 7.9 | 6% |
| 500 | 0 | 5.80 | 5.81 | 5.02 | 191.9 | 0% |
| 500 | 1 | 5.67 | 5.67 | 5.01 | 86.6 | 0% |
| 500 | 2 | 5.19 | 5.20 | 4.99 | 20.2 | 0% |
| 2000 | 0 | 5.91 | 5.91 | 5.08 | 749.6 | 0% |
| 2000 | 1 | 5.77 | 5.76 | 5.36 | 333.2 | 0% |
| 2000 | 2 | 5.40 | 5.40 | 5.23 | 59.4 | 1% |

![Paired prediction gains over ordinary regression as coverage and sample size change](figures/coverage.png)

Bars show ±1.96 Monte Carlo standard errors for mean gain. Effective sample size (ESS) is the squared sum of the weights divided by the sum of squared weights.

### Analysis

**With 100 labels and the poorest coverage (δ = 2), even the true weights gave higher target MSE than ordinary regression on 6 of 100 draws (6%).** Weighting still helped on average, but its mean gain fell from 5.56 at δ = 0 to 4.10 at δ = 2, even though the population gain stayed at six. A quarter of the target population has both X₁ > 0 and X₃ > 0. At δ = 2, 65 of the 100 source samples had no labels in that region. The single most heavily weighted row carried 31% of the total true weight on average. The ratio was exact, yet the fitted plane depended heavily on which rare cases happened to be sampled.

**Logistic weighting followed true weighting across all three panels.** The Gaussian mean shifts give a log density ratio that is linear in the inputs, which the logistic model can represent. At δ = 2 with 100 labels, logistic weighting gained 4.14 MSE units on average, but its largest weight still accounted for 30% of the total on average, and it lost to ordinary regression on 4% of draws. Learning the weights reproduced both the average benefit and the sensitivity to sparsely sampled cases.

**uLSIF spread the weight more evenly and was more reliable in the hardest setting.** Its largest weight averaged 10% of the total, and it lost to ordinary regression on 0 of 100 draws. Its mean gain of 4.46 was slightly higher than the 4.10 with true weights, although the paired difference was only 0.35 MSE units (Monte Carlo standard error 0.18). With 500 or 2,000 labels, true and logistic weighting achieved larger mean gains than uLSIF at every shift. At δ = 2 with 2,000 labels, the gains were 5.40 (true), 5.40 (logistic) and 5.23 (uLSIF). The less concentrated uLSIF weights carried less downside when labels were scarce. With more labels, following the true ratio more closely gave the better average prediction.

## 4. Does weighting repair biased recruitment on real data?

### Setting

We reserved 602 rows for recruitment, 233 unlabelled rows for adaptation, and 195 rows for target testing. We split the data by concrete recipe. All specimens with the same amounts of the seven ingredients went into the same set, even if their strengths were measured at different ages. This let us evaluate prediction on recipes unseen during training and adaptation. Within each draw, the biased and uniformly recruited training samples had exactly the same size, averaging 386.5 labels. The biased samples contained only 15.5 older specimens on average, compared with 100.5 in the uniformly recruited samples.

In the main comparison, logistic regression and uLSIF estimated weights from all eight inputs, with no indication of which variable governed recruitment. We then fitted each estimator again using age alone, giving it the identity of that variable. Both versions learned from the same source and adaptation specimens, with the same recipe-grouped validation folds and tuning grids. Every strength regression used age and all seven ingredient quantities. Only the inputs used to learn the weights changed between the two versions.

### Results

| Training sample | Regression weights | MSE (MPa²) | MSE gain ± MCSE | RMSE (MPa) | ≤28 days RMSE | >28 days RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| No induced covariate shift | Equal weights | 111.2 | 93.08 ± 12.89 | 10.55 | 9.43 | 13.06 |
| Age-induced covariate shift | Equal weights | 204.3 | 0.00 ± 0.00 | 13.81 | 8.76 | 21.81 |
| Age-induced covariate shift | True weights | 129.3 | 75.04 ± 9.46 | 11.28 | 9.34 | 15.06 |
| Age-induced covariate shift | Logistic (all inputs) | 134.6 | 69.67 ± 10.52 | 11.52 | 9.35 | 15.74 |
| Age-induced covariate shift | uLSIF (all inputs) | 207.6 | -3.35 ± 0.30 | 13.94 | 8.74 | 22.14 |
| Age-induced covariate shift | Logistic (age only) | 136.5 | 67.76 ± 11.27 | 11.63 | 9.69 | 15.54 |
| Age-induced covariate shift | uLSIF (age only) | 208.4 | -4.10 ± 11.93 | 14.15 | 8.84 | 22.60 |

The first two rows fit the same unweighted regression to equal-sized samples. In the first row, every candidate had the same chance of selection. In the second, specimens older than 28 days were recruited less often. All MSE gains are relative to the second row. MSE and RMSE are computed on the common test set before averaging over draws. Subgroup RMSE is in MPa.

### Analysis

**Biased recruitment hurt prediction, and the true weights repaired most of that loss.** At the same label budget, under-recruiting older specimens increased overall MSE by 93.1 MPa² relative to uniform recruitment. Weighting those same biased rows by their true weights recovered 75.0 MPa². The benefit came from older specimens, whose RMSE fell from 21.81 to 15.06 MPa. Younger-specimen RMSE rose from 8.76 to 9.34 MPa. Even exact weighting left higher mean target loss than recruiting a representative sample in the first place.

**With all eight inputs, logistic weighting recovered 69.7 of the 75.0 MPa² recovered by true weighting.** Specimens older than 28 days made up 4.0% of the biased sample on average and 30.5% of the adaptation sample. Logistic weighting raised their average share of the training weight to 16.2%, bringing their test RMSE down from 21.81 to 15.74 MPa. Logistic weighting still lost to ordinary regression on 17% of draws.

**With all eight inputs, uLSIF missed the jump in the true weights at 28 days.** Each older specimen should receive 8.35 times the weight of a younger one. Cross-validation selected the widest Gaussian kernels on 100 of 100 draws and the strongest penalty on 98. With such broad kernels, specimens of different ages can have very similar kernel values. The fitted weights were nearly constant. Older specimens received 4.0% of the total training weight, essentially their share in unweighted regression. Using the true weights gave those same specimens 25.7%. The regression therefore still fitted mostly younger specimens. Mean target MSE rose by 3.35 MPa², and uLSIF did worse than unweighted regression on 94% of draws.

**With age alone, uLSIF detected the shift but gave too little weight to the oldest specimens.** The true weight stays equally high at every age above 28 days. Age-only uLSIF raised the total share for older specimens to 16.9%, but specimens aged 180 days or more received only 1.1% of the total, compared with 4.7% under true weighting. This matters for a straight-line fit because the oldest observations can have a large influence on the age slope. Across specimens older than 28 days, test RMSE averaged 22.60 MPa with age-only uLSIF, 21.81 with equal weights and 15.06 with true weights.

Knowing which variable drove recruitment gave neither estimator a clear advantage in average target MSE on this split. Moving from age alone to all eight inputs lowered mean MSE by 1.91 ± 1.92 MPa² for logistic weighting and 0.75 ± 11.79 MPa² for uLSIF (paired differences ± MCSE).

We chose the 10% recruitment rate after examining several rates on this split. The repeated draws tell us how sensitive these conclusions are to which source specimens received labels. Generalization to new ingredient mixes would require a separate test.

## Results files

- [Synthetic summaries](tables/synthetic.csv) and [concrete summaries](tables/concrete.csv) include paired gains, gaps to the fit using true weights, Monte Carlo errors and loss frequencies.
- [Synthetic fits](raw/synthetic.csv.gz), [weight curves](raw/curves.csv.gz) and [concrete fits](raw/concrete.csv.gz) contain the replicate-level results, including the selected hyperparameters.
- The direct ratio estimator follows [Kanamori, Hido and Sugiyama (2009)](https://www.jmlr.org/papers/v10/kanamori09a.html). Concrete measurements are from [Yeh, UCI Concrete Compressive Strength](https://doi.org/10.24432/C5PK67).
