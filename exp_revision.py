"""Additional experiments for the JITR revision (round 1 of peer review).

1. Reproduction check of the original pipeline (same split, scaler, ST-D) -> configuration G for XGBoost.
2. Tomek-link diagnostics after the ST-D rounding step (duplicates and zero-distance links)       [Reviewer 2]
3. Direct comparison with SMOTE-NC and SMOTE-ENC (each followed by the same Tomek-link cleaning)  [Reviewer 1]
     H = SMOTE-NC-Tomek (default hyperparameters)     I = SMOTE-ENC-Tomek (default hyperparameters)
     J = SMOTE-NC-Tomek + Optuna                      K = SMOTE-ENC-Tomek + Optuna
4. Stratified 5-fold cross-validation on the full deduplicated data for A, D, E, F, G with the hyperparameters
   selected in the original study, and corrected resampled t-tests (Nadeau & Bengio)               [Reviewers 1 and 2]

Usage: python exp_revision.py --data diabetes_binary_health_indicators_BRFSS2015.csv --orig <original results dir> --out rev_results
"""
import json, time, warnings, sys, os, argparse
import numpy as np, pandas as pd, optuna
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score, brier_score_loss, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.under_sampling import TomekLinks
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

warnings.filterwarnings("ignore"); optuna.logging.set_verbosity(optuna.logging.WARNING)
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--orig", required=True)
ap.add_argument("--out", default="rev_results"); ap.add_argument("--n_jobs", type=int, default=2)
ap.add_argument("--quick", action="store_true"); ap.add_argument("--skip_cv", action="store_true")
A_ = ap.parse_args(); os.makedirs(A_.out, exist_ok=True); OUT = lambda f: os.path.join(A_.out, f)
SEED, NJ, SMOKE = 42, A_.n_jobs, A_.quick
N_TUNE, N_FOLDS, N_TRIALS, TIMEOUT = (3000, 3, 2, 60) if SMOKE else (30000, 3, 25, 480)
log = lambda *a: (print(time.strftime("%H:%M:%S"), *a), sys.stdout.flush())
CONT = ["BMI", "MentHlth", "PhysHlth"]          # treated as continuous by SMOTE-NC / SMOTE-ENC; all other features nominal

# ---------- data (identical to the original pipeline) ----------
raw = pd.read_csv(A_.data)
df = raw.drop_duplicates().reset_index(drop=True)
if SMOKE: df = df.sample(20000, random_state=SEED).reset_index(drop=True)
X, y = df.drop(columns="Diabetes_binary"), df["Diabetes_binary"].astype(int)
COLS = list(X.columns); CAT_IDX = [i for i, c in enumerate(COLS) if c not in CONT]; CONT_IDX = [COLS.index(c) for c in CONT]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
sc = StandardScaler().fit(Xtr)
Xtr_s = pd.DataFrame(sc.transform(Xtr), columns=COLS); Xte_s = pd.DataFrame(sc.transform(Xte), columns=COLS)
ytr, yte = ytr.reset_index(drop=True), yte.reset_index(drop=True)
LO, HI = Xtr.min().values, Xtr.max().values
info = dict(n_clean=len(df), n_train=len(Xtr), n_test=len(Xte))

def st_d(Xs_, y_, scaler, lo, hi, diag=False):
    """Original ST-D: SMOTE -> round/clip on the original scale -> Tomek links (both members removed)."""
    Xo, yo = SMOTE(random_state=SEED).fit_resample(Xs_, y_)
    raw_ = np.clip(np.round(scaler.inverse_transform(Xo)), lo, hi)
    Xo = pd.DataFrame(scaler.transform(raw_), columns=Xs_.columns)
    tl = TomekLinks(sampling_strategy="all", n_jobs=NJ)
    Xr, yr = tl.fit_resample(Xo, yo)
    if not diag: return Xr, yr
    return Xr, yr, Xo, np.asarray(yo), raw_, tl

def tomek(Xo, yo):
    return TomekLinks(sampling_strategy="all", n_jobs=NJ).fit_resample(Xo, yo)

def smote_nc(Xs_, y_):
    Xo, yo = SMOTENC(categorical_features=CAT_IDX, random_state=SEED, k_neighbors=5).fit_resample(Xs_, y_)
    return tomek(pd.DataFrame(np.asarray(Xo, dtype=float), columns=COLS), yo)

def smote_enc(Xs_, y_, k=5):
    """SMOTE-ENC (Mukherjee & Khushi, 2021): each nominal label l is encoded as chi*m, chi = (o - e*ir)/(e*ir),
    with e the label count, o its count in the minority class, ir = minority share, m = median std of the
    continuous features in the minority class; k-NN in the encoded space; continuous features interpolated,
    nominal features set to the majority label among the k nearest minority neighbours."""
    Xa = np.asarray(Xs_, dtype=float); ya = np.asarray(y_); rng = np.random.default_rng(SEED)
    mn = Xa[ya == 1]; t, s = len(mn), len(Xa); ir = t / s
    m = float(np.median(mn[:, CONT_IDX].std(axis=0)))
    Z = mn.copy()
    for j in CAT_IDX:
        for v in np.unique(Xa[:, j]):
            e = (Xa[:, j] == v).sum(); o = (mn[:, j] == v).sum(); ee = e * ir
            Z[mn[:, j] == v, j] = (o - ee) / ee * m
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=NJ).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    mode = np.empty((t, len(CAT_IDX)))
    for c, j in enumerate(CAT_IDX):
        vals = mn[nn, j]                                     # t x k
        uniq = np.unique(vals); cnt = np.stack([(vals == u).sum(1) for u in uniq], 1)
        mode[:, c] = uniq[cnt.argmax(1)]
    n_new = int((ya == 0).sum() - t)
    base = rng.integers(0, t, n_new); nb = nn[base, rng.integers(0, k, n_new)]; lam = rng.random(n_new)[:, None]
    syn = np.empty((n_new, Xa.shape[1]))
    syn[:, CONT_IDX] = mn[base][:, CONT_IDX] + lam * (mn[nb][:, CONT_IDX] - mn[base][:, CONT_IDX])
    syn[:, CAT_IDX] = mode[base]
    Xo = pd.DataFrame(np.vstack([Xa, syn]), columns=COLS); yo = np.concatenate([ya, np.ones(n_new, int)])
    return tomek(Xo, yo)

def frac_stats(Xr, yr, n_orig, scaler):
    """Share of synthetic rows (appended after the original rows by SMOTE variants) with a non-integer value."""
    raw_ = scaler.inverse_transform(np.asarray(Xr, dtype=float))
    nonint = np.abs(raw_ - np.round(raw_)) > 1e-6
    return dict(rows=len(Xr), counts=np.bincount(np.asarray(yr)).tolist(),
                share_rows_any_fractional=float(nonint.any(1).mean()),
                share_cells_fractional_nominal=float(nonint[:, CAT_IDX].mean()),
                share_cells_fractional_continuous=float(nonint[:, CONT_IDX].mean()))

# ---------- models (identical to the original) ----------
spw = float((ytr == 0).sum() / (ytr == 1).sum())
def make(name, p=None, weighted=False, spw_=None):
    p = dict(p or {}); sp = spw if spw_ is None else spw_
    if name == "XGBoost":
        return XGBClassifier(tree_method="hist", n_jobs=NJ, random_state=SEED, eval_metric="logloss",
                             scale_pos_weight=sp if weighted else 1.0, **p)
    if name == "LightGBM":
        if "subsample" in p: p.setdefault("subsample_freq", 1)
        return LGBMClassifier(n_jobs=NJ, random_state=SEED, verbose=-1, class_weight="balanced" if weighted else None, **p)
    if name == "CatBoost":
        return CatBoostClassifier(thread_count=NJ, random_seed=SEED, verbose=0, auto_class_weights="Balanced" if weighted else None, **p)
    return RandomForestClassifier(n_jobs=NJ, random_state=SEED, class_weight="balanced" if weighted else None, **p)

def space(name, tr):
    if name == "XGBoost":
        return dict(n_estimators=tr.suggest_int("n_estimators", 100, 600, step=50), max_depth=tr.suggest_int("max_depth", 3, 10),
                    learning_rate=tr.suggest_float("learning_rate", 0.01, 0.3, log=True), subsample=tr.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=tr.suggest_float("colsample_bytree", 0.6, 1.0), min_child_weight=tr.suggest_int("min_child_weight", 1, 10),
                    gamma=tr.suggest_float("gamma", 0.0, 5.0), reg_lambda=tr.suggest_float("reg_lambda", 1e-3, 10.0, log=True))
    if name == "LightGBM":
        return dict(n_estimators=tr.suggest_int("n_estimators", 100, 600, step=50), num_leaves=tr.suggest_int("num_leaves", 15, 255),
                    learning_rate=tr.suggest_float("learning_rate", 0.01, 0.3, log=True), min_child_samples=tr.suggest_int("min_child_samples", 5, 100),
                    subsample=tr.suggest_float("subsample", 0.6, 1.0), subsample_freq=1,
                    colsample_bytree=tr.suggest_float("colsample_bytree", 0.6, 1.0), reg_lambda=tr.suggest_float("reg_lambda", 1e-3, 10.0, log=True))
    if name == "CatBoost":
        return dict(iterations=tr.suggest_int("iterations", 200, 600, step=50), depth=tr.suggest_int("depth", 4, 8),
                    learning_rate=tr.suggest_float("learning_rate", 0.01, 0.3, log=True), l2_leaf_reg=tr.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
                    bagging_temperature=tr.suggest_float("bagging_temperature", 0.0, 1.0))
    return dict(n_estimators=tr.suggest_int("n_estimators", 100, 300, step=50), max_depth=tr.suggest_int("max_depth", 6, 30),
                min_samples_split=tr.suggest_int("min_samples_split", 2, 20), min_samples_leaf=tr.suggest_int("min_samples_leaf", 1, 10),
                max_features=tr.suggest_categorical("max_features", ["sqrt", "log2", 0.5]))

def metrics(yt, pr):
    yp = (pr >= 0.5).astype(int); tn, fp, fn, tp = confusion_matrix(yt, yp).ravel()
    return dict(accuracy=accuracy_score(yt, yp), precision=precision_score(yt, yp), recall=recall_score(yt, yp),
                specificity=tn / (tn + fp), f1=f1_score(yt, yp), roc_auc=roc_auc_score(yt, pr),
                pr_auc=average_precision_score(yt, pr), brier=brier_score_loss(yt, pr), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

MODELS = ["XGBoost", "LightGBM", "CatBoost", "RandomForest"]
orig_params = json.load(open(os.path.join(A_.orig, "best_params.json")))
orig_res = pd.read_csv(os.path.join(A_.orig, "results.csv"))

# ---------- 1. reproduction check ----------
t = time.time(); Xsd, ysd, Xo_d, yo_d, raw_d, tl_d = st_d(Xtr_s, ytr, sc, LO, HI, diag=True)
info["std_rows"] = len(Xsd); info["std_seconds"] = round(time.time() - t, 1)
pr = make("XGBoost").fit(Xsd, ysd).predict_proba(Xte_s)[:, 1]; mG = metrics(yte, pr)
ref = orig_res[(orig_res.model == "XGBoost") & (orig_res.config == "G")].iloc[0]
info["repro_XGBoost_G"] = dict(f1_now=mG["f1"], f1_orig=float(ref.f1), recall_now=mG["recall"], recall_orig=float(ref.recall))
log("repro", info["repro_XGBoost_G"], "rows", len(Xsd))

# ---------- 2. Tomek diagnostics after ST-D rounding ----------
n0 = len(Xtr_s); R = pd.DataFrame(raw_d.astype(np.int64)); R["y"] = yo_d; R["syn"] = np.arange(len(R)) >= n0
key = pd.util.hash_pandas_object(R[list(range(raw_d.shape[1]))], index=False).values; R["key"] = key
g = R.groupby("key").agg(n=("y", "size"), n_pos=("y", "sum"), n_syn=("syn", "sum"))
syn = R[R.syn]; real_keys = set(R.loc[~R.syn, "key"])
nn2 = NearestNeighbors(n_neighbors=2, n_jobs=NJ).fit(Xo_d)
dist, ind = nn2.kneighbors(Xo_d); nb = ind[:, 1]
yo = np.asarray(yo_d); links = (yo != yo[nb]) & (nb[nb] == np.arange(len(yo))) & (np.arange(len(yo)) < nb)
d0 = dist[:, 1] < 1e-12
info["tomek_diag_std"] = dict(
    rows_before_tomek=int(len(R)), synthetic_rows=int(R.syn.sum()),
    synthetic_identical_to_a_real_row=float(syn.key.isin(real_keys).mean()),
    synthetic_in_duplicate_group=float(syn.key.map(g.n).gt(1).mean()),
    rows_in_mixed_class_identical_groups=int(g[(g.n_pos > 0) & (g.n_pos < g.n)].n.sum()),
    rows_whose_nearest_neighbour_is_at_distance_0=int(d0.sum()),
    tomek_links=int(links.sum()), tomek_links_at_distance_0=int((links & d0).sum()),
    rows_removed_by_tomek=int(len(R) - len(tl_d.sample_indices_)))
log("tomek diag", info["tomek_diag_std"])

# ---------- 3. SMOTE-NC / SMOTE-ENC benchmark ----------
rows, probs, params = [], {}, {}
t = time.time(); Xnc, ync = smote_nc(Xtr_s, ytr); tnc = time.time() - t
t = time.time(); Xenc, yenc = smote_enc(Xtr_s, ytr); tenc = time.time() - t
info["nc"] = dict(frac_stats(Xnc, ync, n0, sc), seconds=round(tnc, 1)); info["enc"] = dict(frac_stats(Xenc, yenc, n0, sc), seconds=round(tenc, 1))
info["std_frac"] = frac_stats(Xsd, ysd, n0, sc)
log("NC", info["nc"]); log("ENC", info["enc"])
json.dump(info, open(OUT("info_revision.json"), "w"), indent=1)

Xsub, _, ysub, _ = train_test_split(Xtr_s, ytr, train_size=N_TUNE, stratify=ytr, random_state=SEED)
Xsub, ysub = Xsub.reset_index(drop=True), ysub.reset_index(drop=True)
folds = []
for tr, va in StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(Xsub, ysub):
    Xa, ya = Xsub.iloc[tr].reset_index(drop=True), ysub.iloc[tr].reset_index(drop=True)
    folds.append(dict(J=smote_nc(Xa, ya), K=smote_enc(Xa, ya), Xva=Xsub.iloc[va], yva=ysub.iloc[va]))

def tune(name, mode):
    def obj(tr):
        p = space(name, tr); s = []
        for f in folds:
            Xa, ya = f[mode]; m = make(name, p).fit(Xa, ya); s.append(f1_score(f["yva"], m.predict(f["Xva"])))
        return float(np.mean(s))
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_TRIALS, timeout=TIMEOUT); return st.best_params, st.best_value, len(st.trials)

for name in MODELS:
    for cfg in ["H", "I", "J", "K"]:
        t = time.time(); p, cvf, ntr = {}, None, 0
        if cfg in "JK": p, cvf, ntr = tune(name, cfg)
        tt = time.time() - t
        Xa, ya = (Xnc, ync) if cfg in "HJ" else (Xenc, yenc)
        t2 = time.time(); m = make(name, p).fit(Xa, ya); ft = time.time() - t2
        pr = m.predict_proba(Xte_s)[:, 1]; met = metrics(yte, pr)
        rows.append(dict(model=name, config=cfg, cv_f1=cvf, n_trials=ntr, tune_s=round(tt, 1), fit_s=round(ft, 1), **met))
        probs[f"{name}_{cfg}"] = pr; params[f"{name}_{cfg}"] = p
        log(name, cfg, round(met["f1"], 4), round(met["recall"], 4), round(met["roc_auc"], 4), f"tune={tt:.0f}s")
        pd.DataFrame(rows).to_csv(OUT("results_nc_enc.csv"), index=False); json.dump(params, open(OUT("best_params_nc_enc.json"), "w"), indent=1)
np.savez(OUT("probs_nc_enc.npz"), y=yte.values, **probs)
# bootstrap CIs with the same 1000 resampled index sets as the original study
rng = np.random.default_rng(SEED); yv = yte.values; idx = [rng.integers(0, len(yv), len(yv)) for _ in range(1000)]
ci = []
for k, pr in probs.items():
    f1s = [f1_score(yv[ii], pr[ii] >= 0.5) for ii in idx]; aucs = [roc_auc_score(yv[ii], pr[ii]) for ii in idx]
    ci.append(dict(key=k, f1_lo=np.percentile(f1s, 2.5), f1_hi=np.percentile(f1s, 97.5), auc_lo=np.percentile(aucs, 2.5), auc_hi=np.percentile(aucs, 97.5)))
pd.DataFrame(ci).to_csv(OUT("bootstrap_ci_nc_enc.csv"), index=False); log("NC/ENC done")

# ---------- 4. stratified 5-fold CV with the original hyperparameters ----------
if A_.skip_cv: log("ALL DONE (cv skipped)"); sys.exit()
cv_rows = []
for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)):
    Xa, Xb, ya, yb = X.iloc[tr], X.iloc[te], y.iloc[tr].reset_index(drop=True), y.iloc[te].reset_index(drop=True)
    s2 = StandardScaler().fit(Xa); Xa_s = pd.DataFrame(s2.transform(Xa), columns=COLS); Xb_s = pd.DataFrame(s2.transform(Xb), columns=COLS)
    lo, hi = Xa.min().values, Xa.max().values; sp = float((ya == 0).sum() / (ya == 1).sum())
    t = time.time(); Xs1, ys1 = SMOTETomek(random_state=SEED, n_jobs=NJ).fit_resample(Xa_s, ya)
    Xs2, ys2 = st_d(Xa_s, ya, s2, lo, hi); log("fold", k, "resampled", round(time.time() - t))
    for name in MODELS:
        for cfg in ["A", "D", "E", "F", "G"]:
            Xf, yf = {"D": (Xs1, ys1), "F": (Xs2, ys2), "G": (Xs2, ys2)}.get(cfg, (Xa_s, ya))
            m = make(name, orig_params[f"{name}_{cfg}"], weighted=(cfg == "E"), spw_=sp).fit(Xf, yf)
            cv_rows.append(dict(fold=k, model=name, config=cfg, **metrics(yb, m.predict_proba(Xb_s)[:, 1])))
        pd.DataFrame(cv_rows).to_csv(OUT("cv5_results.csv"), index=False)
    log("fold", k, "done")
cv = pd.DataFrame(cv_rows)
def corrected_t(d, ratio=0.25):            # Nadeau & Bengio (2003): var * (1/J + n_test/n_train)
    J = len(d); v = np.var(d, ddof=1); tt = np.mean(d) / np.sqrt((1 / J + ratio) * v) if v > 0 else np.inf
    return tt, 2 * stats.t.sf(abs(tt), J - 1)
tests = []
for name in MODELS:
    for a, b in [("D", "F"), ("E", "F"), ("D", "E"), ("F", "A"), ("G", "A")]:
        for met in ["f1", "recall", "roc_auc"]:
            da = cv[(cv.model == name) & (cv.config == a)].sort_values("fold")[met].values
            db = cv[(cv.model == name) & (cv.config == b)].sort_values("fold")[met].values
            tt, p = corrected_t(da - db); tests.append(dict(model=name, A=a, B=b, metric=met, mean_A=da.mean(), mean_B=db.mean(), diff=(da - db).mean(), t=tt, p=p))
pd.DataFrame(tests).to_csv(OUT("cv5_tests.csv"), index=False)
cv.groupby(["model", "config"])[["f1", "recall", "precision", "roc_auc", "pr_auc", "brier"]].agg(["mean", "std"]).to_csv(OUT("cv5_summary.csv"))
log("ALL DONE")
