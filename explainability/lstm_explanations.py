"""Explications pour le LSTM Autoencoder : erreurs de reconstruction par capteur et par pas de temps (numpy pur)."""
import numpy as np
import pandas as pd
from utils.config import LABELS, SENSORS


def sensor_errors(x_true: np.ndarray, x_rec: np.ndarray) -> pd.DataFrame:
    """x_*: (n_seq, window, n_sensors) -> MSE moyen par capteur et par séquence."""
    e = ((x_true - x_rec) ** 2).mean(axis=1)
    return pd.DataFrame(e, columns=SENSORS)


def window_profile(x_true: np.ndarray, x_rec: np.ndarray, i: int) -> pd.DataFrame:
    """Erreur au carré par pas de temps et capteur pour la séquence i (explication d'une fenêtre anormale)."""
    return pd.DataFrame((x_true[i] - x_rec[i]) ** 2, columns=SENSORS)


def explain_window(err_row: pd.Series, top=2) -> str:
    share = (err_row / err_row.sum()).sort_values(ascending=False)
    names = [f"{LABELS[k].lower()} ({v:.0%})" for k, v in share.head(top).items()]
    return ("Fenêtre jugée anormale : l'erreur de reconstruction provient surtout de " + " et ".join(names) +
            ". (Contribution statistique, pas un diagnostic mécanique certain.)")
