# Copyediting round (Dec 2026): single-environment rerun of Table 8 and Table 7 statistics

Requested by the JITR editor during final copyediting of manuscript 1080.

* `rerun_table8.py` reruns configurations B, D, F, G (standard and discrete-aware SMOTE-Tomek) and H–K
  (SMOTE-NC-Tomek and SMOTE-ENC-Tomek, with and without Optuna) together in one environment, with the same
  data file, deduplication, stratified split (seed 42), scaler, resampling code, seeds, inner 3-fold tuning
  folds, search space and budget (25 trials or 480 s) as `src/run_experiment.py` and `exp_revision.py`.
  It checks that the test labels equal those in `results/probs.npz`.
  Usage: `python rerun_table8.py diabetes_binary_health_indicators_BRFSS2015.csv ../results/probs.npz`
* Environment: Python 3.13, scikit-learn 1.8.0, imbalanced-learn 0.14.2, XGBoost 3.2.0, LightGBM 4.7.0,
  CatBoost 1.2.10, Optuna 5.0.0, numpy 2.4.4, pandas 3.0.2 (see `results/info.json`).
* Outputs (the script writes them to `out/`; the files used in the paper are in `results/`): `results/results_table8_rerun.csv` (Table 8), `results/best_params_table8_rerun.json`,
  `results/probs_table8_rerun.npz`, `results/log.txt`; `results/info.json` also records resampled row
  counts and tie diagnostics (rows returned as their own second nearest neighbour).
* `fracstats.py` reports the share of non-integer values left by SMOTE-NC and SMOTE-ENC (`results/frac_stats.json`).
* `paired_stats_table7.py` (run from the repository root) computes the Table 7 additions: 95% CIs of the
  cross-validated F1 differences, Holm-adjusted p-values per test family, and the class split of discordant
  predictions used for the McNemar discussion; it writes `cv_f1_tests_holm.csv` and `mcnemar_split.csv` to the repository's `results/` folder (copies are included in `copyediting_rerun/results/`).

Small differences from Tables 4–5 arise because tied nearest neighbours in SMOTE and Tomek links can be
returned in a different order in different computing environments.
