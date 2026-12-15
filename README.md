# Revision experiments (JITR peer review, round 1)

Added in response to the reviewers' comments:

- `exp_revision.py` – SMOTE-NC-Tomek and SMOTE-ENC-Tomek benchmark (configurations H–K, with and without Optuna),
  Tomek-link diagnostics after the ST-D projection, and stratified five-fold cross-validation of configurations
  A, D, E, F, and G with corrected resampled t-tests. Run on Kaggle with `JITR_revision_experiments_kaggle.ipynb`.
- `paired_tests.py` – paired bootstrap (2000 replicates) and McNemar tests between configurations D, E, and F on the
  hold-out predictions in `../results/probs.npz`, Holm-adjusted.
- `make_figures_v2.py` – Figures 1–5 regenerated at 600 dpi with larger fonts.
- `results/` – outputs (`results_nc_enc.csv`, `cv5_results.csv`, `cv5_tests.csv`, `info_revision.json`, `paired_tests.csv`, log).

Note: these runs were made in a separate environment (Kaggle); repeating configuration G for XGBoost there gave
F1 = 0.442 instead of 0.444 in the main experiment.

```bash
python exp_revision.py --data diabetes_binary_health_indicators_BRFSS2015.csv --orig ../results --out results
python paired_tests.py          # run from the repository root after adjusting paths if needed
```
