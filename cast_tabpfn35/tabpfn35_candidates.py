"""Final-model candidate predictions: TabPFN-3.5 trained on all of v12 with the bake-off preprocessing (family-aware fill).
UTS and elongation predicted directly; YS = UTS_hat x (YS/UTS)_hat (consistent YS, never above UTS).
Scenarios S0/S1/S2 x encoding of unlisted elements (nan = not reported -> family-median fill; zero = absent).
80 % prediction interval from TabPFN's predictive quantiles (10th-90th). Usage: TABPFN_TOKEN=... python3 tabpfn35_candidates.py"""
import os, sys, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from bakeoff_common import fill_fold
ns = {"__file__": os.path.join(H, "allcast_nested.py")}; sys.argv = ["x", os.path.join(H, "allcast_dataset_v12.csv"), os.path.join(H, "_tmp")]
exec(open(os.path.join(H, "allcast_nested.py")).read().split("D = pd.read_csv(DATA)")[0], ns)
feats, EL = ns["feats"], ns["EL"]
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion
OUT = os.path.join(H, "results_tabpfn35_candidates"); os.makedirs(OUT, exist_ok=True)
D = pd.read_csv(os.path.join(H, "allcast_dataset_v12.csv"))
C0 = pd.DataFrame(dict(candidate=[1, 2, 3, 4, 5], Cu=[5.10, 5.42, 5.19, 5.46, 6.00], Si=[.21, .14, .18, .18, .01],
     Sc=[.12, .17, .09, .36, .08], Zr=[.16, .21, .19, .07, .25], Tsol=[521.42, 520.45, 521.09, 520.79, 523.54],
     Tage=[151.75, 165.16, 150.20, 175.20, 151.24], tage_h=[32.94, 24.40, 22.82, 33.14, 14.94]))   # = consistent_ys.py / tabpfn_final.py
SCEN = {"S0_design_only": {}, "S1_Fe0.10_Ti0.02": {"Fe": 0.10, "Ti": 0.02}, "S2_Fe0.10_Ti0.15": {"Fe": 0.10, "Ti": 0.15}}


def cand(enc):
    out = []
    for sn, mod in SCEN.items():
        C = C0.copy()
        for e in EL:
            if e not in C: C[e] = 0.0 if enc == "zero" else np.nan
        C["tsol_h"] = 8.0; C["multistage"] = 0.0; C["route"] = "permanent"; C["family"] = "Al-Cu"; C["scenario"] = sn
        for k, v in mod.items(): C[k] = v
        out.append(C)
    return pd.concat(out, ignore_index=True)


def fit_predict(d, y, C):
    A, B, _ = fill_fold(feats(d), feats(C)[feats(d).columns], d.family.values, C.family.values)
    m = TabPFNRegressor.create_default_for_version(ModelVersion.V3_5, device="cuda", random_state=0).fit(A, y)
    q = m.predict(B, output_type="quantiles", quantiles=[0.1, 0.5, 0.9]); mean = m.predict(B)
    return np.asarray(mean), np.asarray(q[0]), np.asarray(q[2])


rows = []
for enc in ["nan", "zero"]:
    C = cand(enc)
    du = D[D.UTS.notna()].reset_index(drop=True); u, ulo, uhi = fit_predict(du, du.UTS.values, C)
    dr = D[D.UTS.notna() & D.YS.notna()].reset_index(drop=True); r, rlo, rhi = fit_predict(dr, (dr.YS / dr.UTS).values, C)
    de = D[D.EL.notna()].reset_index(drop=True); e, elo, ehi = fit_predict(de, de.EL.values, C)
    r = np.minimum(r, 1.0)
    for i in range(len(C)):
        rows.append(dict(encoding=enc, scenario=C.scenario[i], candidate=int(C.candidate[i]),
                         UTS=round(u[i], 1), UTS_p10=round(ulo[i], 1), UTS_p90=round(uhi[i], 1),
                         YS_over_UTS=round(r[i], 3), YS=round(u[i] * r[i], 1), EL=round(e[i], 2), EL_p10=round(elo[i], 2), EL_p90=round(ehi[i], 2)))
    print(enc, "done", flush=True)
P = pd.DataFrame(rows); P.to_csv(os.path.join(OUT, "candidates_tabpfn35.csv"), index=False)
pd.set_option("display.width", 250); print(P.to_string(index=False))
