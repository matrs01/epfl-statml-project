# Covariate shift and domain adaptation

[Read the experimental report](results/REPORT.md). The report, figures, summary tables and replicate-level data are all under `results/`.

## Reproduce with uv

From the repository root, with [uv](https://docs.astral.sh/uv/) installed:

```sh
uv sync --locked
uv run --locked shift-run --reps 100 --workers 4
uv run --locked shift-check
uv run --locked shift-collect
```

The project uses Python 3.11–3.13. The published run used Python 3.12.8. The workbook is included, so rerunning after dependency installation requires no data download.

- **shift-run** fits the predictors for all four experiments and writes three compressed CSVs to `results/raw/`. Replicate seeds are independent of the number of workers.
- **shift-check** validates the analytic risk, true density ratios, grouped splits, 10% recruitment rate and paired results.
- **shift-collect** reads the raw CSVs and builds [REPORT.md](results/REPORT.md), PNG figures and summary tables. Run it on its own to rebuild the report from the included draws.

For a short run that preserves the published results, use the same output directory in all three commands:

```sh
uv run --locked shift-run --reps 3 --workers 2 --results /tmp/statml-smoke
uv run --locked shift-check --results /tmp/statml-smoke
uv run --locked shift-collect --results /tmp/statml-smoke
```

## Source

| Location | Responsibility |
| --- | --- |
| [methods/](src/statml/methods/) | Logistic domain classification, Gaussian-kernel uLSIF and weighted least squares |
| [training.py](src/statml/training.py) | Shared folds, training-only scaling, ratio-estimator tuning and final refits |
| [data.py](src/statml/data.py) | Synthetic response, known ratios, exact target risk and recipe-based split of the UCI Concrete Compressive Strength dataset |
| [studies/](src/statml/studies/) | Sampling, fitting and scoring for the three synthetic comparisons and the real-data experiment |
| [run.py](src/statml/run.py) | Parallel replicate runner and raw output |
| [collect.py](src/statml/collect.py), [reporting/](src/statml/reporting/) | Paired summaries, figures and Markdown generation |
| [check.py](src/statml/check.py) | Numerical and experimental-design checks |

## Training protocol

All predictors use an intercept and raw features. The ratio estimators use all three inputs in the synthetic experiments. In the real-data experiment, we predict the compressive strength of specimens made of concrete. We estimate weights twice, first from curing age and the seven ingredient quantities, then from age alone. Both versions use the same recruitment draws, validation folds and tuning grids. Every strength predictor uses all eight inputs. We tune the weight estimators by five-fold cross-validation on source and unlabelled adaptation inputs. Specimens with identical ingredient quantities stay together when creating the folds. Source strength labels are used only when fitting the final regression. Target test rows are reserved for evaluation.

Logistic DRE tunes inverse penalty C over 0.01, 0.1, 1, 10 and 100 by domain log loss. Predicted weights include the source-to-target sample-count correction. uLSIF uses 50 target centers, widths of 0.25, 0.5, 1, 2 or 4 times the median positive pooled distance, and coefficient penalties from 0.0001 to 1 in powers of ten. The distance scale uses up to 256 training observations. Centers and preprocessing are refitted within each fold. Weighted regression uses uncapped weights and an unpenalized least-squares fit.

## Outputs and provenance

`results/tables/` contains mean scores, paired gains, loss differences from the regression fitted with true weights, Monte Carlo errors and loss frequencies. The raw draws include coefficients, weight concentration and selected hyperparameters. The [previous study archive](results/archive/previous-study.zip) preserves the superseded PDF workflow, earlier recruitment rates and exploratory variants. The current commands read only the current data and raw results.

The original workbook is I-Cheng Yeh's [Concrete Compressive Strength](https://doi.org/10.24432/C5PK67), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The loader verifies its SHA-256 checksum. The ratio estimator follows [Kanamori, Hido and Sugiyama (2009)](https://www.jmlr.org/papers/v10/kanamori09a.html).
