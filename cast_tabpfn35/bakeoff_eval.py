"""BAKEOFF_PLAN.md evaluation: LOSO + external metrics, paired dMSE vs ENS_fix, pre-registered adoption rule.
Usage: python3 bakeoff_eval.py <outdir>"""
import os, sys, numpy as np, pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error
OUT = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__))
BASE = ["ENS_fix", "CAT", "REALMLP", "TABM", "KUMO", "TABPFN", "GPB", "LIMIX", "TABPFN35",
        "LGBM_T", "INPRIORA", "TABPACK", "KUMO_MEAN", "TABPFN3_OOD", "REALTABPFN25", "WEIGHTEDPFN", "RF", "ET", "XGB"]   # round 2 = exploratory   # LIMIX = post-registration arm (BAKEOFF_ADDENDUM.md)
AVG = {"AVG_MOD": ["CAT", "REALMLP", "TABM"], "AVG_ALL": ["ENS_fix", "CAT", "REALMLP", "TABM", "KUMO"]}
TGT = ["UTS", "YS", "EL"]


def load(kind):
    P = {}
    for m in BASE:
        f = os.path.join(OUT, f"{kind}_{m}.csv")
        if os.path.exists(f): P[m] = pd.read_csv(f)
    for a, parts in AVG.items():
        if all(p in P for p in parts):
            z = P[parts[0]].copy(); z["pred"] = np.mean([P[p].pred.values for p in parts], axis=0)
            assert all((P[p].record_id.values == z.record_id.values).all() for p in parts)
            P[a] = z
    return P


def cluster_ci(y, p, g, n=2000, seed=0):
    rng = np.random.default_rng(seed); S = np.array(sorted(set(g))); idx = {s: np.where(g == s)[0] for s in S}; r = []
    for _ in range(n):
        ii = np.concatenate([idx[s] for s in rng.choice(S, len(S))]); r.append(r2_score(y[ii], p[ii]))
    return np.percentile(r, [2.5, 97.5])


def paired(y, pa, pb, g, n=2000, seed=0):
    rng = np.random.default_rng(seed); S = np.array(sorted(set(g))); idx = {s: np.where(g == s)[0] for s in S}; d = []
    for _ in range(n):
        ii = np.concatenate([idx[s] for s in rng.choice(S, len(S))]); d.append(np.mean((pb[ii] - y[ii]) ** 2) - np.mean((pa[ii] - y[ii]) ** 2))
    return np.mean((pb - y) ** 2) - np.mean((pa - y) ** 2), *np.percentile(d, [2.5, 97.5])


L, E = load("oof"), load("ext")
rows = []
for m in L:
    for t in TGT:
        o = L[m][L[m].target == t]; b = L["ENS_fix"][L["ENS_fix"].target == t]
        assert (o.record_id.values == b.record_id.values).all()
        y, p, g = o.y.values, o.pred.values, o.study.values
        lo, hi = cluster_ci(y, p, g); dm, dlo, dhi = paired(y, b.pred.values, p, g)
        ac = o.family.values == "Al-Cu"
        e = E[m][E[m].target == t] if m in E else None
        rows.append(dict(model=m, target=t, R2=r2_score(y, p), R2_lo=lo, R2_hi=hi, MAE=mean_absolute_error(y, p),
                         study_MAE=pd.Series(abs(p - y)).groupby(g).mean().mean(), AlCu_R2=r2_score(y[ac], p[ac]),
                         dMSE=dm, dMSE_lo=dlo, dMSE_hi=dhi, ext_R2=r2_score(e.y, e.pred) if e is not None else np.nan))
R = pd.DataFrame(rows)
ref = pd.read_csv(os.path.join(H, "results_tabpfn_v12", "tabpfn_oof.csv"))   # old global-median ENS on the same folds
fix_eff = {t: (r2_score(g.y, g.V2_ens), float(R[(R.model == "ENS_fix") & (R.target == t)].R2.iloc[0])) for t, g in ref.groupby("target")}
W = R.pivot(index="model", columns="target", values=["R2", "ext_R2", "dMSE_hi"])
base = R[R.model == "ENS_fix"].set_index("target")
elig = {}
for m in R.model.unique():
    if m in ("ENS_fix", "GPB"):   # plan: GPB is diagnostic only / not eligible; every other arm is eligible
        continue
    s = R[R.model == m].set_index("target")
    a = any(s.loc[t, "dMSE_hi"] < 0 for t in ["UTS", "YS"])
    b_ = all(s.loc[t, "R2"] - base.loc[t, "R2"] >= -0.01 for t in TGT)
    c = all(s.loc[t, "ext_R2"] - base.loc[t, "ext_R2"] >= -0.02 for t in TGT)
    elig[m] = dict(a_LOSO_CI=a, b_no_loss=b_, c_external=c, eligible=a and b_ and c, mean_R2=s.R2.mean())
El = pd.DataFrame(elig).T
pd.set_option("display.width", 250)
print(R.round(3).to_string(index=False))
print("\nImputation fix (old global-median ENS -> ENS_fix), LOSO R2:", {t: tuple(round(v, 3) for v in x) for t, x in fix_eff.items()})
print("\nEligibility (pre-registered):\n" + El.to_string())
win = El[El.eligible == True].mean_R2.astype(float)
print("\nADOPTED:", win.idxmax() if len(win) else "none -> ENS_fix stays")
R.to_csv(os.path.join(OUT, "bakeoff_metrics.csv"), index=False); El.to_csv(os.path.join(OUT, "bakeoff_eligibility.csv"))
