"""Chargement et nettoyage reproductible du dataset CFG-42."""
from pathlib import Path
import numpy as np
import pandas as pd
from utils.config import (MAX_INTERP_MIN, PHYSICAL_LIMITS, RUNNING_TORQUE_MIN, SENSORS)

COLS = ["Date"] + SENSORS


def load_raw(path) -> pd.DataFrame:
    """Charge un export DCS (.xlsx/.csv) : détecte les lignes descriptives et ignore les colonnes vides."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        df = pd.read_excel(path, header=0, usecols=range(5), engine="openpyxl")
    else:
        df = pd.read_csv(path, usecols=range(5))
    df.columns = COLS
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])  # supprime la ligne descriptive (Date vide)
    for c in SENSORS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.reset_index(drop=True)


def _gap_lengths(isna: pd.Series) -> pd.Series:
    """Longueur de la lacune à laquelle appartient chaque point manquant (0 si valide)."""
    grp = (isna != isna.shift()).cumsum()
    return isna.groupby(grp).transform("sum").where(isna, 0)


def detect_regime_break(vib: pd.Series):
    """Détecte un saut de niveau de la médiane journalière de vibration (bas -> haut)."""
    d = vib.resample("D").median().dropna()
    for i in range(7, len(d)):
        if d.iloc[i] > 2 and (d.iloc[i - 7:i] < 1).all():
            return d.index[i]
    return None


def clean(raw: pd.DataFrame, max_interp=MAX_INTERP_MIN):
    """Retourne (df_propre indexé par Date sur grille 1 min, info)."""
    info = {}
    df = raw.dropna(how="all", subset=SENSORS).copy() if False else raw.copy()
    df = df.drop_duplicates(subset="Date", keep="first").sort_values("Date").set_index("Date")
    df = df[~df.index.isna()]
    full = pd.date_range(df.index.min(), df.index.max(), freq="1min")
    df = df.reindex(full)
    df.index.name = "Date"
    df = df.replace([np.inf, -np.inf], np.nan)

    # valeurs physiquement impossibles (hors zéros traités à part)
    viol = {}
    for c, (lo, hi) in PHYSICAL_LIMITS.items():
        bad = (df[c] < lo) | (df[c] > hi)
        viol[c] = int(bad.sum())
        df.loc[bad, c] = np.nan
    info["physical_violations"] = viol

    for c in SENSORS:
        df[c + "_raw"] = df[c]
    # zéros de Temp_Liquid : capteur déconnecté / défaillant (0 °C impossible) -> invalides
    df["Temp_Liquid_zero"] = df["Temp_Liquid"] == 0
    df.loc[df["Temp_Liquid_zero"], "Temp_Liquid"] = np.nan

    # interpolation des SEULES petites lacunes (<= max_interp min), traçage des imputations
    imputed = {}
    for c in SENSORS:
        na = df[c].isna()
        gl = _gap_lengths(na)
        small = na & (gl <= max_interp)
        interp = df[c].interpolate(method="time", limit_area="inside")
        df.loc[small, c] = interp[small]
        df[c + "_imputed"] = small & df[c].notna()
        imputed[c] = int(df[c + "_imputed"].sum())
    info["imputed"] = imputed

    brk = detect_regime_break(df["Vibration"])
    info["regime_break"] = (f"Saut de la vibration (médiane ≈0,3 → >2 mm/s) détecté le {brk.date()}" if brk is not None
                            else "Aucune rupture de régime détectée")
    df["regime"] = 0
    if brk is not None:
        df.loc[df.index >= brk, "regime"] = 1
    info["regime_break_date"] = str(brk) if brk is not None else None

    df["valid_all"] = df[SENSORS].notna().all(axis=1)
    df["running"] = df["Torque"] >= RUNNING_TORQUE_MIN
    df["model_mask"] = df["valid_all"] & df["running"] & (df["regime"] == 1 if brk is not None else True)
    return df, info
