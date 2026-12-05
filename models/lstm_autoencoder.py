"""LSTM Autoencoder (TensorFlow/Keras) : Input -> LSTM Encoder -> Latent -> LSTM Decoder -> Reconstruction.
NÉCESSITE TensorFlow (non disponible dans l'environnement de développement initial : code non exécuté là-bas)."""
import numpy as np
import pandas as pd
from utils.config import DATA_PROC, MODELS_DIR, SEED, SENSORS
from utils.helpers import save_df
from utils.metrics import regression_metrics

DEFAULT = dict(window=30, layers=1, units=64, latent=16, lr=1e-3, batch=256, dropout=0.1, l2=1e-5, epochs=30)


def make_sequences(X: np.ndarray, window: int, stride: int = 1):
    n = (len(X) - window) // stride + 1
    idx = np.arange(window)[None, :] + stride * np.arange(n)[:, None]
    return X[idx]


def contiguous_sequences(df: pd.DataFrame, mask: pd.Series, scaler, window: int, stride: int):
    """Séquences sans trou temporel : on ne construit que sur des segments continus (pas de 1 min)."""
    d = df.loc[mask, SENSORS]
    seg = (d.index.to_series().diff() != pd.Timedelta(minutes=1)).cumsum().values
    seqs, ends = [], []
    for s in np.unique(seg):
        part = d[seg == s]
        if len(part) < window:
            continue
        S = make_sequences(scaler.transform(part.values), window, stride)
        seqs.append(S); ends += list(part.index[window - 1::stride][: len(S)])
    return (np.concatenate(seqs) if seqs else np.empty((0, window, len(SENSORS)))), pd.DatetimeIndex(ends)


def build_model(p, n_features=4):
    import tensorflow as tf
    from tensorflow.keras import layers, regularizers, Model
    tf.random.set_seed(SEED)
    reg = regularizers.l2(p["l2"])
    inp = layers.Input(shape=(p["window"], n_features))
    x = inp
    for i in range(p["layers"]):
        x = layers.LSTM(p["units"], return_sequences=(i < p["layers"] - 1), kernel_regularizer=reg, dropout=p["dropout"])(x)
    z = layers.Dense(p["latent"], activation="relu", name="latent")(x)
    y = layers.RepeatVector(p["window"])(z)
    for _ in range(p["layers"]):
        y = layers.LSTM(p["units"], return_sequences=True, kernel_regularizer=reg, dropout=p["dropout"])(y)
    out = layers.TimeDistributed(layers.Dense(n_features))(y)
    m = Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(p["lr"]), loss="mse")
    return m


def train(m, Xtr, Xva, p):
    import tensorflow as tf
    cb = [tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True, monitor="val_loss")]
    h = m.fit(Xtr, Xtr, validation_data=(Xva, Xva), epochs=p["epochs"], batch_size=p["batch"], callbacks=cb, verbose=0, shuffle=False)
    return h.history


def recon_errors(m, X, batch=1024):
    R = m.predict(X, batch_size=batch, verbose=0)
    return R, ((X - R) ** 2).mean(axis=(1, 2)), ((X - R) ** 2).mean(axis=1)


def optimize(Xtr, Xva, n_trials=10, progress=None):
    """Optuna : couches, unités, dimension latente, lr, batch, régularisation (fenêtre fixée par recréation des séquences en amont)."""
    import optuna
    trials = []

    def obj(t):
        p = {**DEFAULT, "layers": t.suggest_int("layers", 1, 2), "units": t.suggest_categorical("units", [32, 64, 128]),
             "latent": t.suggest_categorical("latent", [8, 16, 32]), "lr": t.suggest_float("lr", 1e-4, 1e-2, log=True),
             "batch": t.suggest_categorical("batch", [128, 256, 512]), "l2": t.suggest_float("l2", 1e-7, 1e-3, log=True),
             "dropout": t.suggest_float("dropout", 0.0, 0.3), "epochs": 15}
        m = build_model(p); hist = train(m, Xtr, Xva, p)
        v = float(min(hist["val_loss"])); trials.append({**p, "val_loss": v})
        if progress:
            progress(len(trials), n_trials, trials[-1])
        return v
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED)); st.optimize(obj, n_trials=n_trials)
    return min(trials, key=lambda d: d["val_loss"]), trials


def run_stage(df, tr_i, va_i, te_i, trials=8):
    from sklearn.preprocessing import StandardScaler
    p0 = dict(DEFAULT)
    sc = StandardScaler().fit(df.loc[tr_i, SENSORS].values)       # ajusté sur le train uniquement
    mk = lambda ix, stride: contiguous_sequences(df, df.index.isin(ix), sc, p0["window"], stride)
    Xtr, _ = mk(tr_i, 5); Xva, _ = mk(va_i, 5)
    Xte, te_end = mk(te_i, 1); Xtr_full, tr_end = mk(tr_i, 1); Xva_full, va_end = mk(va_i, 1)
    m0 = build_model(p0); h0 = train(m0, Xtr, Xva, p0)
    best, tr_list = optimize(Xtr, Xva, trials)
    p1 = {k: v for k, v in best.items() if k != "val_loss"}; p1["epochs"] = 30
    m1 = build_model(p1); h1 = train(m1, Xtr, Xva, p1)
    keep = "optimise" if min(h1["val_loss"]) <= min(h0["val_loss"]) else "initial"
    m = m1 if keep == "optimise" else m0
    m.save(MODELS_DIR / "lstm_autoencoder.keras")
    import joblib; joblib.dump(sc, MODELS_DIR / "lstm_scaler.joblib")
    _, e_va, _ = recon_errors(m, Xva_full)
    thr = float(np.quantile(e_va, 0.995))                          # seuil défini sur la validation
    out = []
    for X, end, name in ((Xtr_full, tr_end, "train"), (Xva_full, va_end, "val"), (Xte, te_end, "test")):
        R, e, es = recon_errors(m, X)
        d = pd.DataFrame({"lstm_error": e, "lstm_anomaly": (e >= thr).astype(int), **{f"lstm_err_{c}": es[:, k] for k, c in enumerate(SENSORS)}}, index=end)
        out.append(d)
    scores = pd.concat(out); scores = scores[~scores.index.duplicated()]
    save_df(scores, DATA_PROC / "lstm_scores.csv.gz")
    Rte, ete, _ = recon_errors(m, Xte)
    return {"statut": "exécuté", "initial": {"params": p0, "history": h0}, "optimise": {"params": p1, "history": h1}, "retenu": keep, "essais": tr_list,
            "seuil_erreur_reconstruction": thr, "metriques_test": regression_metrics(Xte.ravel(), Rte.ravel()),
            "taux_anomalies_test_%": float((ete >= thr).mean() * 100),
            "diagnostic_surapprentissage": "écart val_loss/loss à examiner dans history"}
