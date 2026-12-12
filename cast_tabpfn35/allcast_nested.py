"""All-family cast + heat-treated model, honest leave-one-study-out with NESTED model selection.

Headline: outer LOSO over ALL studies; for each outer fold the configuration is chosen by an
inner 5-fold GroupKFold on the outer-training studies only. The configuration list below is
fixed before any scoring. Per-configuration outer scores are written too, labelled POST-HOC.
Blank chemistry in verified sources = unknown (fold-median + missingness indicator);
compilation rows list every element (0 = absent).
Usage: python3 allcast_nested.py [dataset.csv] [out_dir]
"""
import os, sys, json, time, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_absolute_error
import xgboost as xgb

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "allcast_dataset.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "results")
os.makedirs(OUT, exist_ok=True)
SEED = 0
EL = ["Si", "Cu", "Mg", "Fe", "Mn", "Ti", "Zn", "Cr", "Zr", "Sc", "Ni", "V", "Sr", "Ag", "Co", "B", "Li", "RE_total"]
ROUTES = ["permanent", "sand", "hpdc", "lpdc", "squeeze", "rheo", "unknown"]


def feats(df):
    X = df[EL].astype(float).copy()
    X["Tsol"] = df.Tsol; X["log_tsol"] = np.log1p(df.tsol_h); X["Tage"] = df.Tage
    X["log_tage"] = np.log1p(df.tage_h); X["multistage"] = df.multistage
    X["HJ"] = (df.Tage + 273.15) * (20 + np.log10(df.tage_h.clip(lower=0.01))) / 1000
    for r in ROUTES: X["route_" + r] = (df.route == r).astype(float)
    return X


_PF = os.environ.get("PROC_FEATS")   # PROCESS_FEATURES_PLAN.md: optional encoded process columns joined by record_id (unset = original behaviour)
if _PF:
    _P = pd.read_csv(_PF).set_index("record_id"); _feats_base = feats

    def feats(df):
        X = _feats_base(df)
        rid = df["record_id"].values if "record_id" in df.columns else [None] * len(df)
        P = _P.reindex(rid); P.index = X.index
        return pd.concat([X, P.astype(float)], axis=1)


def prep(): return [("i", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                    ("s", StandardScaler())]


CONFIGS = {   # fixed before scoring
    "mean": lambda: DummyRegressor(),
    "ridge1": lambda: Ridge(alpha=1), "ridge10": lambda: Ridge(alpha=10), "ridge100": lambda: Ridge(alpha=100),
    "rf": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5, random_state=SEED, n_jobs=1),
    "et": lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5, random_state=SEED, n_jobs=1),
    "xgb_shallow": lambda: xgb.XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                            colsample_bytree=0.8, min_child_weight=3, reg_lambda=5, random_state=SEED, n_jobs=1),
    "xgb_deep": lambda: xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.03, subsample=0.8,
                                         colsample_bytree=0.7, min_child_weight=2, reg_lambda=2, random_state=SEED, n_jobs=1),
    "hgb": lambda: HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, l2_regularization=1.0,
                                                 min_samples_leaf=5, random_state=SEED),
}


def fitpred(name, Xtr, ytr, Xte):
    return Pipeline(prep() + [("m", CONFIGS[name]())]).fit(Xtr, ytr).predict(Xte)


def inner_choice(X, y, g):
    k = min(5, len(set(g))); sse = {}
    for name in CONFIGS:
        p = np.empty(len(y))
        for tr, te in GroupKFold(k).split(X, y, g): p[te] = fitpred(name, X.iloc[tr], y[tr], X.iloc[te])
        sse[name] = float(np.mean((p - y) ** 2))
    return min(sse, key=sse.get), sse


def outer_fold(s, X, y, g):
    te = g == s; tr = ~te
    best, sse = inner_choice(X[tr], y[tr], g[tr])
    pc = {name: fitpred(name, X[tr], y[tr], X[te]) for name in CONFIGS}       # post-hoc per-config
    return s, best, pc[best], pc


def boot_ci(y, p, b, g, n=5000):
    rng = np.random.default_rng(SEED); S = np.array(sorted(set(g))); r2, mae, gain = [], [], []
    idx = {s: np.where(g == s)[0] for s in S}
    for _ in range(n):
        ii = np.concatenate([idx[s] for s in rng.choice(S, len(S))])
        r2.append(r2_score(y[ii], p[ii])); mae.append(mean_absolute_error(y[ii], p[ii]))
        gain.append(mean_absolute_error(y[ii], b[ii]) - mae[-1])
    q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return q(r2), q(mae), q(gain)


D = pd.read_csv(DATA)
res, posthoc, sel, oof_all = [], [], [], []
t0 = time.time()
for tgt in ["UTS", "YS", "EL"]:
    d = D[D[tgt].notna()].reset_index(drop=True)
    X, y, g = feats(d), d[tgt].values.astype(float), d.study.values
    out = Parallel(n_jobs=16)(delayed(outer_fold)(s, X, y, g) for s in sorted(set(g)))
    p = np.full(len(y), np.nan); base = p.copy(); pcs = {c: p.copy() for c in CONFIGS}
    for s, best, pb, pc in out:
        te = g == s; p[te] = pb; base[te] = y[~te].mean(); sel.append(dict(target=tgt, study=s, chosen=best))
        for c in CONFIGS: pcs[c][te] = pc[c]
    for subset, m in [("all", np.ones(len(y), bool)), ("Al-Cu", (d.family == "Al-Cu").values),
                      ("verified_only_rows", (d.source_tier == "verified").values)]:
        if m.sum() < 5: continue
        (r2lo, r2hi), (mlo, mhi), (glo, ghi) = boot_ci(y[m], p[m], base[m], g[m])
        res.append(dict(target=tgt, scored_subset=subset, n=int(m.sum()), n_studies=len(set(g[m])),
                        R2=r2_score(y[m], p[m]), R2_lo=r2lo, R2_hi=r2hi, MAE=mean_absolute_error(y[m], p[m]),
                        MAE_lo=mlo, MAE_hi=mhi, baseline_MAE=mean_absolute_error(y[m], base[m]),
                        baseline_R2=r2_score(y[m], base[m]), MAE_gain_lo=glo, MAE_gain_hi=ghi))
        for c in CONFIGS:
            posthoc.append(dict(target=tgt, scored_subset=subset, config=c, R2=r2_score(y[m], pcs[c][m]),
                                MAE=mean_absolute_error(y[m], pcs[c][m])))
    oof_all.append(pd.DataFrame(dict(target=tgt, record_id=d.record_id, study=g, family=d.family,
                                     tier=d.source_tier, y=y, pred=p, baseline=base)))
    print(tgt, "done", round(time.time() - t0), "s", flush=True)

R = pd.DataFrame(res); P = pd.DataFrame(posthoc)
R.to_csv(os.path.join(OUT, "headline_nested.csv"), index=False)
P.to_csv(os.path.join(OUT, "per_config_POSTHOC.csv"), index=False)
pd.DataFrame(sel).to_csv(os.path.join(OUT, "outer_selection.csv"), index=False)
pd.concat(oof_all).to_csv(os.path.join(OUT, "oof.csv"), index=False)
json.dump(dict(data=DATA, configs=list(CONFIGS), seed=SEED, features=list(feats(D.head(3)).columns)),
          open(os.path.join(OUT, "protocol.json"), "w"), indent=1)
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
print(P[P.scored_subset == "all"].pivot(index="config", columns="target", values="R2").round(3).to_string())
print(pd.DataFrame(sel).groupby(["target", "chosen"]).size().to_string())
