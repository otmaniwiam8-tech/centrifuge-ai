"""Feature engineering causal (aucune fuite du futur : fenêtres arrière uniquement)."""
import numpy as np
import pandas as pd
from utils.config import SENSORS

WINDOWS = (5, 15, 30, 60)
LAGS = (1, 5, 15, 60)


def build_features(df: pd.DataFrame, windows=WINDOWS, lags=LAGS, cols=SENSORS) -> pd.DataFrame:
    out = {}
    for c in cols:
        s = df[c]
        out[f"{c}_diff1"] = s.diff()
        out[f"{c}_pct1"] = s.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
        for w in windows:
            r = s.rolling(w, min_periods=max(2, w // 2))
            out[f"{c}_mean{w}"] = r.mean()
            out[f"{c}_std{w}"] = r.std()
            out[f"{c}_min{w}"] = r.min()
            out[f"{c}_max{w}"] = r.max()
        for l in lags:
            out[f"{c}_lag{l}"] = s.shift(l)
    idx = df.index
    out["hour"] = idx.hour
    out["dayofweek"] = idx.dayofweek
    out["month"] = idx.month
    out["hour_sin"] = np.sin(2 * np.pi * idx.hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * idx.hour / 24)
    return pd.DataFrame(out, index=idx).astype("float32")


def if_feature_names(cols=SENSORS):
    names = list(cols)
    for c in cols:
        names += [f"{c}_mean15", f"{c}_std15", f"{c}_mean60", f"{c}_std60", f"{c}_diff1"]
    return names


def chrono_split(index, fractions=(0.6, 0.2, 0.2)):
    """Découpe chronologique d'un index trié -> (train, val, test)."""
    n = len(index)
    a, b = int(n * fractions[0]), int(n * (fractions[0] + fractions[1]))
    return index[:a], index[a:b], index[b:]
