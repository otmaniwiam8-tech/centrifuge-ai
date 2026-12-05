"""Prévision du Health Index à 1/6/12/24 h. LightGBM si disponible, sinon HistGradientBoosting (même interface)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from utils.config import HORIZONS_H, MODELS_DIR, SEED, SENSORS
from utils.metrics import diagnose_regression, regression_metrics

try:
    import lightgbm as lgb
    BACKEND = "LightGBM"
except ImportError:  # environnement sans LightGBM
    lgb = None
    BACKEND = "sklearn HistGradientBoostingRegressor (LightGBM absent)"

DEFAULT_PARAMS = dict(num_leaves=31, max_depth=-1, learning_rate=0.05, n_estimators=300, min_child_samples=20,
                      subsample=0.8, colsample_bytree=0.8, reg_alpha=0.0, reg_lambda=0.0)


def make_model(p):
    p = {**DEFAULT_PARAMS, **p}
    if lgb is not None:
        return lgb.LGBMRegressor(num_leaves=int(p["num_leaves"]), max_depth=int(p["max_depth"]), learning_rate=p["learning_rate"],
                                 n_estimators=int(p["n_estimators"]), min_child_samples=int(p["min_child_samples"]),
                                 subsample=p["subsample"], subsample_freq=1, colsample_bytree=p["colsample_bytree"],
                                 reg_alpha=p["reg_alpha"], reg_lambda=p["reg_lambda"], random_state=SEED, verbose=-1, n_jobs=1)
    from sklearn.ensemble import HistGradientBoostingRegressor
    md = None if int(p["max_depth"]) <= 0 else int(p["max_depth"])
    return HistGradientBoostingRegressor(max_leaf_nodes=int(p["num_leaves"]), max_depth=md, learning_rate=p["learning_rate"],
                                         max_iter=int(p["n_estimators"]), min_samples_leaf=int(p["min_child_samples"]),
                                         l2_regularization=p["reg_lambda"], random_state=SEED)


def build_hourly(df: pd.DataFrame, hi: pd.Series) -> pd.DataFrame:
    """Table horaire causale : HI + capteurs agrégés à l'heure."""
    h = df[SENSORS].resample("1h").mean()
    h["HI"] = hi.resample("1h").mean()
    return h


def hourly_features(h: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=h.index)
    for l in (0, 1, 2, 3, 6, 12, 24):
        f[f"HI_lag{l}"] = h["HI"].shift(l)
    for w in (6, 24):
        f[f"HI_mean{w}"] = h["HI"].rolling(w, min_periods=max(2, w // 3)).mean()
        f[f"HI_std{w}"] = h["HI"].rolling(w, min_periods=max(2, w // 3)).std()
    for c in SENSORS:
        f[f"{c}_h"] = h[c]
        f[f"{c}_lag1"] = h[c].shift(1)
        f[f"{c}_mean24"] = h[c].rolling(24, min_periods=8).mean()
        f[f"{c}_std24"] = h[c].rolling(24, min_periods=8).std()
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * h.index.hour / 24), np.cos(2 * np.pi * h.index.hour / 24)
    f["dayofweek"] = h.index.dayofweek
    return f


def _sample(rng):
    return dict(num_leaves=int(rng.choice([8, 15, 31, 63])), max_depth=int(rng.choice([-1, 4, 6, 8])),
                learning_rate=float(rng.choice([0.01, 0.03, 0.05, 0.1])), n_estimators=int(rng.choice([150, 300, 500])),
                min_child_samples=int(rng.choice([10, 20, 50, 100])), subsample=float(rng.choice([0.6, 0.8, 1.0])),
                colsample_bytree=float(rng.choice([0.5, 0.8, 1.0])), reg_alpha=float(rng.choice([0, 0.1, 1.0])),
                reg_lambda=float(rng.choice([0, 1.0, 10.0])))


def optimize(X, y, n_trials=12, progress=None):
    """Validation chronologique (TimeSeriesSplit) sur le train uniquement."""
    rng = np.random.default_rng(SEED)
    tss = TimeSeriesSplit(n_splits=3)
    trials = []
    for i in range(n_trials):
        p = _sample(rng)
        rm = []
        for tr, va in tss.split(X):
            m = make_model(p).fit(X.iloc[tr], y.iloc[tr])
            rm.append(regression_metrics(y.iloc[va], m.predict(X.iloc[va]))["RMSE"])
        trials.append({**p, "cv_rmse": float(np.mean(rm))})
        if progress:
            progress(i + 1, n_trials, trials[-1])
    return min(trials, key=lambda d: d["cv_rmse"]), trials


def _fit_eval(tr, va, te, X_cols, mode, n_trials, progress):
    off = (lambda d: d["HI_lag0"]) if mode == "delta" else (lambda d: 0.0)
    ytr = tr["y"] - off(tr)
    base = make_model({}).fit(tr[X_cols], ytr)
    ev = lambda m, s: regression_metrics(s["y"], m.predict(s[X_cols]) + off(s))
    base_m = {k: ev(base, s) for k, s in (("train", tr), ("val", va), ("test", te))}
    best, trials = optimize(tr[X_cols], ytr, n_trials, progress)
    params = {k: v for k, v in best.items() if k != "cv_rmse"}
    opt = make_model(params).fit(tr[X_cols], ytr)
    opt_m = {k: ev(opt, s) for k, s in (("train", tr), ("val", va), ("test", te))}
    return base, opt, base_m, opt_m, params, trials


def run_horizon(h, feats, horizon, n_trials=12, progress=None):
    y = h["HI"].shift(-horizon)
    D = feats.join(y.rename("y")).dropna(subset=["y", "HI_lag0"])
    n = len(D)
    a, b = int(n * 0.6), int(n * 0.8)
    tr, va, te = D.iloc[:a], D.iloc[a:b], D.iloc[b:]
    X_cols = [c for c in D.columns if c != "y"]
    persist = {k: regression_metrics(s["y"], s["HI_lag0"]) for k, s in (("val", va), ("test", te))}
    cands = {}
    for mode in ("direct", "delta"):
        base, opt, bm, om, params, trials = _fit_eval(tr, va, te, X_cols, mode, n_trials, progress)
        better_opt = om["val"]["RMSE"] <= bm["val"]["RMSE"]
        cands[mode] = dict(model_cfg=params if better_opt else {}, val=(om if better_opt else bm)["val"]["RMSE"],
                           initial=bm, optimise=om, params=params, trials=trials, opt_retenu=better_opt)
    mode = min(cands, key=lambda k: cands[k]["val"])          # sélection sur la VALIDATION uniquement
    c = cands[mode]
    trv = pd.concat([tr, va])
    off = (lambda d: d["HI_lag0"]) if mode == "delta" else (lambda d: 0.0)
    final = make_model(c["model_cfg"]).fit(trv[X_cols], trv["y"] - off(trv))   # réentraînement train+val
    # règle de sélection sur la VALIDATION : le ML doit battre la persistance d'au moins 3 %
    use_persistence = c["val"] > 0.97 * persist["val"]["RMSE"]
    if use_persistence:
        final, mode = None, "persistance"
        pred = pd.DataFrame({"y_true": te["y"], "y_pred": te["HI_lag0"]})
    else:
        pred = pd.DataFrame({"y_true": te["y"], "y_pred": final.predict(te[X_cols]) + off(te)})
    test_final = regression_metrics(pred["y_true"], pred["y_pred"])
    pred["residual"] = pred["y_true"] - pred["y_pred"]
    beats = (not use_persistence) and test_final["RMSE"] < persist["test"]["RMSE"]
    ml_test = c["optimise"]["test"]["RMSE"]
    diag = diagnose_regression(c["optimise"]["train"], c["optimise"]["val"], c["optimise"]["test"])
    if use_persistence:
        diag.append("Sur la validation, le ML ne bat pas la persistance de ≥3 % : la persistance HI(t+h)=HI(t) est retenue pour cet horizon.")
    elif not beats:
        diag.append("Le modèle ne bat pas la persistance (HI(t+h)=HI(t)) sur le test : la dérive saisonnière/de régime domine ; "
                    "la prévision ML n'apporte pas de gain démontré à cet horizon.")
    res = {"horizon_h": horizon, "backend": BACKEND, "mode_cible_retenu": mode, "persistence": persist,
           "candidats": {k: {"initial": v["initial"], "optimise": v["optimise"], "val_rmse_retenu": v["val"], "params": v["params"], "essais": v["trials"]} for k, v in cands.items()},
           "initial": c["initial"], "optimise": c["optimise"], "modele_retenu": "persistance" if use_persistence else ("optimise" if c["opt_retenu"] else "initial"),
           "test_final_apres_reentrainement": test_final, "bat_la_persistance_test": bool(beats), "meilleurs_params": c["params"],
           "diagnostic": diag, "n_train_val_test": [len(tr), len(va), len(te)]}
    return res, (final, mode), X_cols, pred


def save(models: dict, path=None):
    joblib.dump(models, path or MODELS_DIR / "health_prediction.joblib")
