"""Single-environment rerun of Table 8 configurations (B, D, F, G, H, I, J, K) for the JITR copyediting round.
Same data, split, scaler, seeds, search space, folds and budget as run_experiment.py and exp_revision.py."""
import json, time, warnings, sys, os
import numpy as np, pandas as pd, optuna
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
OUT="out"; os.makedirs(OUT, exist_ok=True); SEED, NJ, SMOKE = 42, 2, False
N_TUNE, N_FOLDS, N_TRIALS, TIMEOUT = 30000, 3, 25, 480
def log(*a):
    s=time.strftime("%H:%M:%S")+" "+" ".join(map(str,a)); print(s, flush=True); open(OUT+"/log.txt","a").write(s+"\n")
CONT = ["BMI", "MentHlth", "PhysHlth"]
raw = pd.read_csv(sys.argv[1]); df = raw.drop_duplicates().reset_index(drop=True)
X, y = df.drop(columns="Diabetes_binary"), df["Diabetes_binary"].astype(int)
COLS = list(X.columns); CAT_IDX = [i for i, c in enumerate(COLS) if c not in CONT]; CONT_IDX = [COLS.index(c) for c in CONT]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
sc = StandardScaler().fit(Xtr)
Xtr_s = pd.DataFrame(sc.transform(Xtr), columns=COLS); Xte_s = pd.DataFrame(sc.transform(Xte), columns=COLS)
ytr, yte = ytr.reset_index(drop=True), yte.reset_index(drop=True)
LO, HI = Xtr.min().values, Xtr.max().values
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
P0 = np.load(sys.argv[2]); assert np.array_equal(P0["y"], yte.values), "test labels differ from original"
import sklearn, imblearn, xgboost, lightgbm, catboost, platform
info = dict(n_clean=len(df), n_train=len(Xtr), n_test=len(Xte), python=platform.python_version(),
            versions=dict(sklearn=sklearn.__version__, imblearn=imblearn.__version__, xgboost=xgboost.__version__,
                          lightgbm=lightgbm.__version__, catboost=catboost.__version__, optuna=optuna.__version__, numpy=np.__version__, pandas=pd.__version__))
t=time.time(); Xst, yst = SMOTETomek(random_state=SEED, n_jobs=NJ).fit_resample(Xtr_s, ytr); info["st_rows"]=len(Xst); log("ST", len(Xst), round(time.time()-t))
t=time.time(); Xsd, ysd, Xo_d, yo_d, raw_d, tl_d = st_d(Xtr_s, ytr, sc, LO, HI, diag=True); info["std_rows"]=len(Xsd); log("ST-D", len(Xsd), round(time.time()-t))
# tie diagnostics: links found by imblearn vs mutual-nearest pairs at distance 0 under any ordering
nn2 = NearestNeighbors(n_neighbors=2, n_jobs=NJ).fit(Xo_d); dist, ind = nn2.kneighbors(Xo_d); nb = ind[:,1]; yo=np.asarray(yo_d)
info["self_returned_second"] = int((nb == np.arange(len(nb))).sum())
info["nn_at_distance0"] = int((dist[:,1] < 1e-12).sum())
json.dump(info, open(OUT+"/info.json","w"), indent=1)
t=time.time(); Xnc, ync = smote_nc(Xtr_s, ytr); log("NC", len(Xnc), round(time.time()-t))
t=time.time(); Xenc, yenc = smote_enc(Xtr_s, ytr); log("ENC", len(Xenc), round(time.time()-t))
info.update(nc_rows=len(Xnc), enc_rows=len(Xenc)); json.dump(info, open(OUT+"/info.json","w"), indent=1)
Xsub, _, ysub, _ = train_test_split(Xtr_s, ytr, train_size=N_TUNE, stratify=ytr, random_state=SEED)
Xsub, ysub = Xsub.reset_index(drop=True), ysub.reset_index(drop=True)
folds = []
for tr, va in StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(Xsub, ysub):
    Xa, ya = Xsub.iloc[tr].reset_index(drop=True), ysub.iloc[tr].reset_index(drop=True)
    folds.append(dict(D=SMOTETomek(random_state=SEED, n_jobs=NJ).fit_resample(Xsub.iloc[tr], ysub.iloc[tr]),
                      F=st_d(Xa, ya, sc, LO, HI), J=smote_nc(Xa, ya), K=smote_enc(Xa, ya), Xva=Xsub.iloc[va], yva=ysub.iloc[va]))
log("folds ready")
def tune(name, mode):
    def obj(tr):
        p = space(name, tr); s = []
        for f in folds:
            Xa, ya = f[mode]; m = make(name, p).fit(Xa, ya); s.append(f1_score(f["yva"], m.predict(f["Xva"])))
        return float(np.mean(s))
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    st.optimize(obj, n_trials=N_TRIALS, timeout=TIMEOUT); return st.best_params, st.best_value, len(st.trials)
DATA = dict(B=(Xst, yst), D=(Xst, yst), G=(Xsd, ysd), F=(Xsd, ysd), H=(Xnc, ync), J=(Xnc, ync), I=(Xenc, yenc), K=(Xenc, yenc))
rows, probs, params = [], {}, {}
for cfg in ["G", "B", "H", "I", "D", "F", "J", "K"]:
    for name in MODELS:
        t = time.time(); p, cvf, ntr = {}, None, 0
        if cfg in "DFJK": p, cvf, ntr = tune(name, cfg)
        tt = time.time() - t; Xa, ya = DATA[cfg]
        m = make(name, p).fit(Xa, ya); pr = m.predict_proba(Xte_s)[:, 1]; met = metrics(yte, pr)
        rows.append(dict(model=name, config=cfg, cv_f1=cvf, n_trials=ntr, tune_s=round(tt, 1), **met))
        probs[f"{name}_{cfg}"] = pr; params[f"{name}_{cfg}"] = p
        log(name, cfg, round(met["f1"], 4), round(met["recall"], 4), round(met["roc_auc"], 4), f"tune={tt:.0f}s trials={ntr}")
        pd.DataFrame(rows).to_csv(OUT+"/results_table8_rerun.csv", index=False); json.dump(params, open(OUT+"/best_params_table8_rerun.json","w"), indent=1)
        np.savez(OUT+"/probs_table8_rerun.npz", y=yte.values, **probs)
log("ALL DONE")
