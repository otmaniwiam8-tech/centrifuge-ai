"""Isolation Forest : entraînement, seuil, optimisation (Optuna si disponible, sinon recherche aléatoire)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from utils.config import ALARMS, MODELS_DIR, SEED
from utils.metrics import classification_metrics

DEFAULT_PARAMS = dict(n_estimators=100, max_samples="auto", contamination=0.01, max_features=1.0)


def weak_labels(df: pd.DataFrame, level="alarm") -> pd.Series:
    """Pseudo-labels de seuil (vibration, températures). Le torque est exclu : 16 % des points dépassent 85 %.
    level='alarm' : seuils DCS ; level='warning' : seuils de surveillance INDICATIFS (config.WARNINGS), plus de positifs."""
    from utils.config import WARNINGS
    T = ALARMS if level == "alarm" else WARNINGS
    return ((df["Vibration"] >= T["Vibration"]) | (df["Temp_Solid"] >= T["Temp_Solid"]) |
            (df["Temp_Liquid"] >= T["Temp_Liquid"])).astype(int)


def fit(X_train, params):
    p = {**DEFAULT_PARAMS, **params}
    sc = StandardScaler().fit(X_train)  # normalisation ajustée sur le train uniquement
    model = IsolationForest(n_estimators=int(p["n_estimators"]), max_samples=p["max_samples"],
                            contamination="auto", max_features=float(p["max_features"]),
                            random_state=SEED, n_jobs=1).fit(sc.transform(X_train))
    return sc, model, p


def score(sc, model, X):
    """Score d'anomalie : plus grand = plus anormal."""
    return -model.score_samples(sc.transform(X))


def threshold(train_scores, contamination):
    return float(np.quantile(train_scores, 1 - contamination))


def evaluate(scores, y_weak, thr):
    pred = (scores >= thr).astype(int)
    m = classification_metrics(y_weak, pred, scores)
    m["seuil"] = thr
    return m


def _sample_params(rng):
    return dict(n_estimators=int(rng.choice([100, 200, 300])), max_samples=int(rng.choice([256, 512, 1024, 4096])),
                contamination=float(rng.choice([0.002, 0.005, 0.01, 0.02, 0.05])),
                max_features=float(rng.choice([0.5, 0.7, 0.85, 1.0])))


def optimize(X_tr, X_val, y_val, n_trials=12, max_train=80000, progress=None):
    """Sélection sur la VALIDATION chronologique uniquement (jamais sur le test).
    Critère : PR-AUC contre pseudo-labels de seuil (limité : pseudo-labels fonction des entrées)."""
    rng = np.random.default_rng(SEED)
    Xs = X_tr.iloc[:: max(1, len(X_tr) // max_train)]
    trials = []
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def obj(t):
            p = dict(n_estimators=t.suggest_int("n_estimators", 100, 300, step=100),
                     max_samples=t.suggest_categorical("max_samples", [256, 512, 1024, 4096]),
                     contamination=t.suggest_float("contamination", 0.002, 0.05, log=True),
                     max_features=t.suggest_float("max_features", 0.5, 1.0))
            sc, m, _ = fit(Xs, p)
            ap = average_precision_score(y_val, score(sc, m, X_val)) if y_val.sum() else 0.0
            trials.append({**p, "pr_auc_val": float(ap)})
            if progress:
                progress(len(trials), n_trials, trials[-1])
            return ap
        optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED)).optimize(obj, n_trials=n_trials)
    except ImportError:
        for i in range(n_trials):
            p = _sample_params(rng)
            sc, m, _ = fit(Xs, p)
            ap = average_precision_score(y_val, score(sc, m, X_val)) if y_val.sum() else 0.0
            trials.append({**p, "pr_auc_val": float(ap)})
            if progress:
                progress(i + 1, n_trials, trials[-1])
    best = max(trials, key=lambda d: d["pr_auc_val"])
    return best, trials


def save(sc, model, params, thr, path=None):
    joblib.dump({"scaler": sc, "model": model, "params": params, "threshold": thr}, path or MODELS_DIR / "isolation_forest.joblib")


def load(path=None):
    return joblib.load(path or MODELS_DIR / "isolation_forest.joblib")
