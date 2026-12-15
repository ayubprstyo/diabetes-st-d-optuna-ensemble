"""Paired comparisons of configurations D, E, F on the same hold-out test set (R2 comment).
Paired bootstrap of the F1 difference (2000 replicates, same resampled indices for both models) and McNemar test on
the 0/1 correctness of predictions; Holm correction over all comparisons."""
import numpy as np, pandas as pd, itertools
from sklearn.metrics import f1_score, recall_score
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
P = np.load("repo/diabetes-st-d-optuna-ensemble/results/probs.npz"); y = P["y"]
rng = np.random.default_rng(42); B = 2000; n = len(y); idx = rng.integers(0, n, (B, n))
def f1v(yy, pp): 
    tp = (yy & pp).sum(1); fp = ((1 - yy) & pp).sum(1); fn = (yy & (1 - pp)).sum(1); return 2 * tp / (2 * tp + fp + fn)
rows = []
for m in ["XGBoost", "LightGBM", "CatBoost", "RandomForest"]:
    for a, b in [("D", "F"), ("E", "F"), ("D", "E")]:
        pa = (P[f"{m}_{a}"] >= .5).astype(int); pb = (P[f"{m}_{b}"] >= .5).astype(int)
        d = f1_score(y, pa) - f1_score(y, pb)
        Y = y[idx]; dd = f1v(Y, pa[idx]) - f1v(Y, pb[idx])
        lo, hi = np.percentile(dd, [2.5, 97.5]); pboot = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
        ca, cb = pa == y, pb == y
        tab = [[int((ca & cb).sum()), int((ca & ~cb).sum())], [int((~ca & cb).sum()), int((~ca & ~cb).sum())]]
        mc = mcnemar(tab, exact=False, correction=True)
        rows.append(dict(model=m, A=a, B=b, f1_A=f1_score(y, pa), f1_B=f1_score(y, pb), dF1=d, dF1_lo=lo, dF1_hi=hi, p_boot=pboot,
                         rec_A=recall_score(y, pa), rec_B=recall_score(y, pb), only_A_correct=tab[0][1], only_B_correct=tab[1][0],
                         mcnemar_chi2=mc.statistic, p_mcnemar=mc.pvalue))
R = pd.DataFrame(rows)
R["p_boot_holm"] = multipletests(R.p_boot, method="holm")[1]; R["p_mcnemar_holm"] = multipletests(R.p_mcnemar, method="holm")[1]
R.to_csv("rev/paired_tests.csv", index=False)
pd.set_option("display.width", 250); print(R.round(4).to_string())
