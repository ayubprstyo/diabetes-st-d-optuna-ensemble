# Discrete-aware SMOTE-Tomek, Optuna, and ensemble learning for diabetes risk prediction

Code and results for the manuscript

> **Optimizing diabetes risk prediction using discrete-aware SMOTE-Tomek, Optuna, and ensemble learning on health survey data**
> A. Prasetyo and F. Amalia. Accepted for publication in *Jurnal Ilmiah Teknologi dan Rekayasa* (JITR), Universitas Gunadarma, 2026 (manuscript ID 1080).

## Summary

Standard SMOTE-Tomek interpolates binary and ordinal survey features into fractional values that never occur in real respondents (for example, `HighBP = 0.37`). Tree-based models can isolate these artificial values, so balancing the training data barely changes their sensitivity. The discrete-aware variant (**ST-D**) rounds every synthetic value to a feasible value on the original scale before Tomek-link cleaning.

The study compares seven configurations for each of four ensemble models (XGBoost, LightGBM, CatBoost, and Random Forest) on 229 474 deduplicated records of the 2015 Behavioral Risk Factor Surveillance System (BRFSS):

| Code | Configuration | Resampling | Hyperparameters | Class weight |
|---|---|---|---|---|
| A | Baseline | None | Default | No |
| B | ST | Standard SMOTE-Tomek | Default | No |
| C | Optuna | None | Optuna (TPE) | No |
| D | ST + Optuna | Standard SMOTE-Tomek | Optuna (TPE) | No |
| E | CW + Optuna | None | Optuna (TPE) | Yes |
| F | **ST-D + Optuna (proposed)** | Discrete-aware SMOTE-Tomek | Optuna (TPE) | No |
| G | ST-D (ablation) | Discrete-aware SMOTE-Tomek | Default | No |

Main results on the 20% hold-out test set (n = 45 895):

| | Mean recall (4 models) | Mean F1 (4 models) |
|---|---|---|
| A Baseline | 0.175 | 0.265 |
| B Standard SMOTE-Tomek | 0.230 | 0.315 |
| G Discrete-aware SMOTE-Tomek | 0.658 | 0.440 |

The best proposed model (Random Forest, configuration F) reached recall 0.684, F1-score 0.457, and ROC-AUC 0.807. Full results, including PR-AUC, Brier score, and 95% bootstrap confidence intervals, are in [`results/`](results/).

## Leakage-free protocol

1. Remove 24 206 exact duplicate rows **before** splitting.
2. Stratified 80:20 train–test split (seed 42); the test set is used once.
3. Fit the z-score scaler on the training set only.
4. Resample (ST or ST-D) **only** training data, including the training part of every Optuna cross-validation fold.
5. Optuna TPE (seed 42), 3-fold stratified CV on a 30 000-row training subsample, 25 trials, objective = F1 of the positive class.

## Repository structure

```
notebooks/diabetes_st-d_optuna_ensemble.ipynb   Google Colab notebook (end-to-end, with QUICK mode)
src/run_experiment.py                           Script that produced the reported results
src/make_figures.py                             Reproduces Figures 1–5 of the manuscript
results/results.csv                             Test metrics for all 28 model × configuration runs
results/bootstrap_ci.csv                        95% bootstrap CIs (1000 replicates) for F1 and ROC-AUC
results/best_params.json                        Hyperparameters selected by Optuna
results/importance.csv                          Built-in and permutation importance (best proposed model)
results/info.json                               Data counts and resampling statistics
results/probs.npz                               Test-set labels and predicted probabilities for every run
figures/                                        Manuscript figures
data/README.md                                  How to obtain the dataset
```

## How to reproduce

**Option 1 – Google Colab.** Open the notebook in [`notebooks/`](notebooks/), run all cells. The dataset is downloaded from Kaggle with `kagglehub`, or you can upload the CSV manually. Set `QUICK = True` for a fast smoke test; the full run takes about one hour on a Colab CPU.

**Option 2 – Local.**

```bash
pip install -r requirements.txt
# download the CSV as described in data/README.md
python src/run_experiment.py --data data/diabetes_binary_health_indicators_BRFSS2015.csv --out results
python src/make_figures.py results figures
```

`--quick` runs on a 20 000-row subset with 2 Optuna trials for a smoke test. The reported results were produced on Python 3.11 with two CPU threads (`--n_jobs 2`); multithreaded gradient boosting can produce very small numerical differences on other hardware.

## Data

The data are the *Diabetes Health Indicators Dataset* by A. Teboul on Kaggle, a cleaned version of the 2015 BRFSS published by the U.S. Centers for Disease Control and Prevention. The dataset is not redistributed in this repository; see [`data/README.md`](data/README.md).

## Use of AI

An AI-based assistant (Claude, Anthropic) was used for programming assistance in developing and running the analysis code, for literature searching and reference checking, and for drafting and language editing of the manuscript. AI tools were not used to generate or modify data. The authors reviewed the code and results and take full responsibility for them.

## Citation

If you use this code, please cite the manuscript (citation details will be added after publication) and this repository; see [`CITATION.cff`](CITATION.cff).

## License

Code: MIT License (see [`LICENSE`](LICENSE)). The dataset is subject to the terms of its original sources.

## Revision (peer review round 1, December 2026)

Additional experiments requested by the reviewers are in the repository root and in `results/`:

- `exp_revision.py` – SMOTE-NC-Tomek and SMOTE-ENC-Tomek benchmark (configurations H–K, with and without Optuna),
  Tomek-link diagnostics after the ST-D projection, and stratified five-fold cross-validation of configurations
  A, D, E, F, and G with corrected resampled t-tests. It was run on Kaggle with `JITR_revision_experiments_kaggle.ipynb`.
- `paired_tests.py` – paired bootstrap (2000 replicates) and McNemar tests between configurations D, E, and F on the
  hold-out predictions in `results/probs.npz`, with Holm adjustment.
- `make_figures_v2.py` – Figures 1–5 regenerated at 600 dpi with larger fonts (the versions in `figures/`).
- New outputs in `results/`: `results_nc_enc.csv`, `best_params_nc_enc.json`, `bootstrap_ci_nc_enc.csv`,
  `probs_nc_enc.npz`, `cv5_results.csv`, `cv5_summary.csv`, `cv5_tests.csv`, `info_revision.json`,
  `paired_tests.csv`, and `log.txt` (log of the revision run).

The revision experiments were run in a separate environment (Kaggle); repeating configuration G for XGBoost there
gave F1 = 0.442 instead of 0.444 in the main experiment.

```bash
python exp_revision.py --data diabetes_binary_health_indicators_BRFSS2015.csv --orig results --out results
python paired_tests.py
```

## Copyediting (December 2026)

At the editor's request during final copyediting, all configurations of Table 8 (B, D, F, G and H–K) were rerun
together in one environment, and Table 7 was extended with confidence intervals, Holm-adjusted p-values and
McNemar statistics. Code and outputs are in [`copyediting_rerun/`](copyediting_rerun/) (see its README):

- `rerun_table8.py` – single-environment rerun of Table 8 with the same data, split, seeds, folds, search space and
  budget; outputs `results_table8_rerun.csv`, `best_params_table8_rerun.json`, `probs_table8_rerun.npz`,
  `info.json` (package versions, resampled row counts, tie diagnostics) and `log.txt`.
- `fracstats.py` – share of non-integer values left by SMOTE-NC and SMOTE-ENC.
- `paired_stats_table7.py` – 95% CIs of the cross-validated F1 differences, Holm adjustment per test family, and the
  class split of discordant predictions.

Small differences between environments (for example, ST-D yielded 305 994 training rows in the main experiment and
306 032 in the Kaggle run and the rerun) arise because tied nearest neighbours in SMOTE and Tomek links can be
returned in a different order. Relative to Tables 4–5, the rerun changed F1-scores by at most 0.005.

```bash
python copyediting_rerun/rerun_table8.py diabetes_binary_health_indicators_BRFSS2015.csv results/probs.npz
python copyediting_rerun/paired_stats_table7.py   # run from the repository root
```
