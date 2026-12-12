"""BAKEOFF_PLAN.md shared preprocessing (pure numpy/pandas so both Python envs use identical code).
Family-aware imputation inside each training fold, with missingness indicators added before filling."""
import numpy as np, pandas as pd

ELEMENTS = ["Si", "Cu", "Mg", "Fe", "Mn", "Ti", "Zn", "Cr", "Zr", "Sc", "Ni", "V", "Sr", "Ag", "Co", "B", "Li", "RE_total"]
META = ["record_id", "study", "family", "y"]


def fill_fold(Xtr, Xte, fam_tr, fam_te):
    """Xtr/Xte: DataFrames of raw features (NaN = not reported). Returns filled float arrays and column names.
    Indicators: one per column that has any NaN in the training fold (fixed by training data only)."""
    Xtr, Xte = Xtr.copy(), Xte.copy()
    cols = list(Xtr.columns)
    ind_cols = [c for c in cols if Xtr[c].isna().any()]
    Itr = Xtr[ind_cols].isna().astype(float).add_prefix("miss_"); Ite = Xte[ind_cols].isna().astype(float).add_prefix("miss_")
    overall = Xtr.median(numeric_only=True)
    fam_tr = pd.Series(np.asarray(fam_tr), index=Xtr.index); fam_te = pd.Series(np.asarray(fam_te), index=Xte.index)
    for c in ind_cols:
        if c in ELEMENTS:
            med = Xtr.groupby(fam_tr)[c].median()                     # family medians from training rows only
            fb = overall.get(c, np.nan); fb = 0.0 if pd.isna(fb) else fb
            ftr = fam_tr.map(med).fillna(fb); fte = fam_te.map(med).fillna(fb)
            Xtr[c] = Xtr[c].fillna(ftr); Xte[c] = Xte[c].fillna(fte)
        else:
            fb = overall.get(c, np.nan); fb = 0.0 if pd.isna(fb) else fb
            Xtr[c] = Xtr[c].fillna(fb); Xte[c] = Xte[c].fillna(fb)
    Xte = Xte.fillna(0.0)   # columns all-NaN in train but present in test cannot occur after the above; safety only
    A = pd.concat([Xtr, Itr], axis=1); B = pd.concat([Xte, Ite], axis=1)
    keep = [c for c in A.columns if A[c].nunique() > 1]             # drop constant columns using TRAINING data only
    return A[keep].values.astype(np.float32), B[keep].values.astype(np.float32), keep


def loso_folds(g):
    g = np.asarray(g)
    return [(np.where(g != s)[0], np.where(g == s)[0], s) for s in sorted(set(g))]
