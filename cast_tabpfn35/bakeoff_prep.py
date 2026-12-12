"""BAKEOFF_PLAN.md: write design tables (raw features, NaN kept) for LOSO and the frozen external test.
Usage: python3 bakeoff_prep.py <dataset.csv> <outdir>"""
import os, sys, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); DATA, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
ns = {"__file__": os.path.join(H, "allcast_nested.py")}; sys.argv = ["x", DATA, os.path.join(H, "_tmp")]
exec(open(os.path.join(H, "allcast_nested.py")).read().split("D = pd.read_csv(DATA)")[0], ns)
feats = ns["feats"]
src = open(os.path.join(H, "consistent_ys.py")).read()
fc = {}; exec(src[src.index("def frozen_cohort"):src.index("F, new = frozen_cohort")], {"pd": pd, "os": os}, fc)
D = pd.read_csv(DATA)
F = pd.read_csv(os.path.join(H, "allcast_dataset_frozen_r2.csv")); F, new = fc["frozen_cohort"](F, D, H)
if "family" not in F.columns: raise SystemExit("frozen cohort lacks family column")


def design(df, t):
    d = df[df[t].notna()].reset_index(drop=True); X = feats(d)
    return pd.concat([d[["record_id", "study", "family"]].reset_index(drop=True), d[t].rename("y").reset_index(drop=True), X.reset_index(drop=True)], axis=1)


for t in ["UTS", "YS", "EL"]:
    design(D, t).to_csv(os.path.join(OUT, f"design_{t}.csv"), index=False)
    design(F, t).to_csv(os.path.join(OUT, f"ext_train_{t}.csv"), index=False)
    design(new, t).to_csv(os.path.join(OUT, f"ext_test_{t}.csv"), index=False)
    print(t, len(design(D, t)), len(design(F, t)), len(design(new, t)))
