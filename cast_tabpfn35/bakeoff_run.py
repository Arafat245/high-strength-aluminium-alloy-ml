"""BAKEOFF_PLAN.md: run one model under LOSO + frozen external test, using the shared family-aware preprocessing.
Usage: python bakeoff_run.py <MODEL> <outdir> [device]    MODEL in ENS_fix CAT REALMLP TABM TABPFN GPB KUMO"""
import os, sys, time, numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from bakeoff_common import fill_fold, loso_folds, META
MODEL, OUT = sys.argv[1], sys.argv[2]; DEV = sys.argv[3] if len(sys.argv) > 3 else "cuda"
SEED = 0


def group_val_idxs(gtr):
    from sklearn.model_selection import GroupShuffleSplit
    _, v = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(np.zeros(len(gtr)), groups=gtr))
    return v


def make_predictor():
    if MODEL == "ENS_fix":
        import xgboost as xgb
        from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
        cfg = [lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5, random_state=SEED, n_jobs=1),
               lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5, random_state=SEED, n_jobs=1),
               lambda: xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
                                        min_child_weight=2, reg_lambda=2, random_state=SEED, n_jobs=1)]   # = allcast_nested.py CONFIGS
        return lambda A, y, g, B: np.mean([m().fit(A, y).predict(B) for m in cfg], axis=0)
    if MODEL == "CAT":
        from catboost import CatBoostRegressor
        return lambda A, y, g, B: CatBoostRegressor(random_seed=SEED, verbose=0, thread_count=1, allow_writing_files=False).fit(A, y).predict(B)
    if MODEL in ("REALMLP", "TABM"):
        from pytabkit import RealMLP_TD_Regressor, TabM_D_Regressor
        C = RealMLP_TD_Regressor if MODEL == "REALMLP" else TabM_D_Regressor
        return lambda A, y, g, B: np.asarray(C(device=DEV, random_state=SEED, verbosity=0).fit(A, y, val_idxs=group_val_idxs(g)).predict(B)).ravel()
    if MODEL == "TABPFN":
        from huggingface_hub import hf_hub_download
        from tabpfn import TabPFNRegressor
        m = TabPFNRegressor(device=DEV, random_state=SEED, model_path=hf_hub_download("Prior-Labs/TabPFN-v2-reg", "tabpfn-v2-regressor-v2_default.ckpt"))
        return lambda A, y, g, B: m.fit(A, y).predict(B)
    if MODEL == "GPB":
        import gpboost as gpb
        def f(A, y, g, B):
            gm = gpb.GPModel(group_data=np.asarray(g), likelihood="gaussian")
            bst = gpb.train(params={"learning_rate": 0.05, "max_depth": 5, "verbose": -1, "num_threads": 1}, train_set=gpb.Dataset(A, y), gp_model=gm, num_boost_round=300)
            p = bst.predict(data=B, group_data_pred=np.array(["__new__"] * len(B)), predict_var=False, pred_latent=False)
            return np.asarray(p["response_mean"]).ravel()
        return f
    if MODEL == "KUMO":
        from kumo_adapter import make_kumo
        return make_kumo(DEV)
    if MODEL == "TABPFN35":   # BAKEOFF_ADDENDUM.md (post-registration arm; needs TABPFN_TOKEN)
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        m = TabPFNRegressor.create_default_for_version(ModelVersion.V3_5, device=DEV, random_state=SEED)
        return lambda A, y, g, B: m.fit(A, y).predict(B)
    if MODEL == "LIMIX":   # BAKEOFF_ADDENDUM.md (post-registration arm)
        from limix_adapter import make_limix
        return make_limix(DEV)
    if MODEL == "KUMO_MEAN":   # round 2
        from kumo_adapter import make_kumo
        return make_kumo(DEV, stat="mean")
    if MODEL == "INPRIORA":   # round 2
        from inpriora import InprioraRegressor
        return lambda A, y, g, B: np.asarray(InprioraRegressor(revision="8c41fb1a17dc775cf5c2d76bbe91097d55a040c9", device=DEV,
                                                               random_seed=SEED).fit(A, y).predict(B)).ravel()
    if MODEL == "TABPACK":   # round 2
        from tabpackage.sklearn import TabPackRegressor
        def f(A, y, g, B):
            v = group_val_idxs(g); t = np.setdiff1d(np.arange(len(y)), v)
            m = TabPackRegressor(random_state=SEED, device=DEV, print_progress=False, show_progress_bar=False)
            y = np.asarray(y, dtype=np.float32); m.fit(A[t], y[t], extra_set=(A[v], y[v])); return np.asarray(m.predict(B)).ravel()
        return f
    if MODEL == "LGBM_T":   # round 2
        import lightgbm as lgb
        from sklearn.model_selection import GroupKFold
        grid = [dict(num_leaves=a, min_child_samples=b, reg_lambda=c) for a in (3, 7, 15) for b in (5, 10, 20) for c in (1, 10)]
        base = dict(learning_rate=0.03, n_estimators=3000, random_state=SEED, n_jobs=1, verbose=-1)
        def f(A, y, g, B):
            inner = list(GroupKFold(n_splits=5).split(A, y, g)); best = None
            for hp in grid:
                mse, its = [], []
                for a, b in inner:
                    m = lgb.LGBMRegressor(**base, **hp).fit(A[a], y[a], eval_set=[(A[b], y[b])], callbacks=[lgb.early_stopping(100, verbose=False)])
                    mse.append(np.mean((m.predict(A[b]) - y[b]) ** 2)); its.append(m.best_iteration_)
                if best is None or np.mean(mse) < best[0]: best = (np.mean(mse), hp, int(np.mean(its)))
            return lgb.LGBMRegressor(**{**base, "n_estimators": max(best[2], 1)}, **best[1]).fit(A, y).predict(B)
        return f
    if MODEL in ("TABPFN3_OOD", "REALTABPFN25"):   # round 2; need Prior Labs licence acceptance
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        from tabpfn.model_loading import prepend_cache_path
        v, ck = {"TABPFN3_OOD": (ModelVersion.V3, "tabpfn-v3-regressor-v3_20260506_ood.ckpt"),
                 "REALTABPFN25": (ModelVersion.V2_5, "tabpfn-v2.5-regressor-v2.5_real.ckpt")}[MODEL]
        m = TabPFNRegressor.create_default_for_version(v, model_path=prepend_cache_path(ck), device=DEV, random_state=SEED)
        return lambda A, y, g, B: m.fit(A, y).predict(B)
    if MODEL == "WEIGHTEDPFN":   # round 2; run with PYTHONPATH=_ext/tp92:_ext/WeightedPFN (tabpfn 9.2.0)
        from weightedpfn import WeightedPFNRegressor
        def f(A, y, g, B):
            gs = pd.Series(np.asarray(g)); w = 1.0 / gs.map(gs.value_counts()).values; w = w / w.mean()   # inverse study size, training fold only
            return np.asarray(WeightedPFNRegressor(device=DEV).fit(A, y, sample_weight=w).predict(B)).ravel()
        return f
    if MODEL in ("RF", "ET", "XGB"):   # diagnostic: individual ENS_fix members (same configs)
        import xgboost as xgb
        from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
        mk = {"RF": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5, random_state=SEED, n_jobs=1),
              "ET": lambda: ExtraTreesRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.5, random_state=SEED, n_jobs=1),
              "XGB": lambda: xgb.XGBRegressor(n_estimators=500, max_depth=5, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
                                              min_child_weight=2, reg_lambda=2, random_state=SEED, n_jobs=1)}[MODEL]
        return lambda A, y, g, B: mk().fit(A, y).predict(B)
    raise SystemExit("unknown model " + MODEL)


def run_one(pred, d):
    X = d.drop(columns=META); y = d.y.values.astype(float); g = d.study.values; fam = d.family.values
    return X, y, g, fam


def main():
    os.makedirs(OUT, exist_ok=True); pred = make_predictor(); parallel = MODEL in ("ENS_fix", "CAT", "GPB", "LGBM_T", "RF", "ET", "XGB")
    oof, ext = [], []
    for t in ["UTS", "YS", "EL"]:
        t0 = time.time(); d = pd.read_csv(os.path.join(OUT, f"design_{t}.csv")); X, y, g, fam = run_one(pred, d)
        folds = loso_folds(g)
        def fold(a, b):
            A, B, _ = fill_fold(X.iloc[a], X.iloc[b], fam[a], fam[b]); return pred(A, y[a], g[a], B)
        if parallel:
            from joblib import Parallel, delayed
            P = Parallel(n_jobs=24)(delayed(fold)(a, b) for a, b, _ in folds)
        else:
            P = [fold(a, b) for a, b, _ in folds]
        p = np.empty(len(y))
        for (a, b, _), pb in zip(folds, P): p[b] = pb
        oof.append(pd.DataFrame(dict(target=t, record_id=d.record_id, study=g, family=fam, y=y, pred=p)))
        tr = pd.read_csv(os.path.join(OUT, f"ext_train_{t}.csv")); te = pd.read_csv(os.path.join(OUT, f"ext_test_{t}.csv"))
        Xa, ya, ga, fa = run_one(pred, tr); Xb, yb, gb, fb = run_one(pred, te)
        A, B, _ = fill_fold(Xa, Xb[Xa.columns], fa, fb)
        ext.append(pd.DataFrame(dict(target=t, record_id=te.record_id, study=gb, y=yb, pred=pred(A, ya, ga, B))))
        print(MODEL, t, "done", round(time.time() - t0), "s", flush=True)
    pd.concat(oof).to_csv(os.path.join(OUT, f"oof_{MODEL}.csv"), index=False)
    pd.concat(ext).to_csv(os.path.join(OUT, f"ext_{MODEL}.csv"), index=False)


if __name__ == "__main__":
    main()
