"""Accès aux artefacts du pipeline (mis en cache Streamlit)."""
import pandas as pd
import streamlit as st
from utils.config import DATA_PROC, METRICS
from utils.helpers import load_df, load_json

BOOLS = ["running", "regime", "model_mask", "Temp_Liquid_zero"]


@st.cache_data(show_spinner="Chargement des scores…")
def load_scores():
    p = DATA_PROC / "scores.csv.gz"
    if not p.exists():
        return None
    df = load_df(p)
    for c in ("running", "model_mask", "Temp_Liquid_zero"):
        if c in df:
            df[c] = df[c].astype(bool)
    return df


@st.cache_data(show_spinner="Chargement des données nettoyées…")
def load_clean():
    p = DATA_PROC / "cfg42_clean.csv.gz"
    return load_df(p) if p.exists() else None


@st.cache_data
def load_events():
    p = DATA_PROC / "anomaly_events.csv"
    return pd.read_csv(p, parse_dates=["debut", "fin"]) if p.exists() else pd.DataFrame()


@st.cache_data
def load_metrics(name):
    return load_json(METRICS / name, {})


@st.cache_data
def load_pred(h):
    p = METRICS / f"pred_test_h{h}.csv"
    return pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else None


def require_pipeline():
    sc = load_scores()
    if sc is None:
        st.warning("Les résultats du pipeline sont absents. Exécutez d'abord : `python run_stage1.py` puis `python run_pipeline.py` "
                   "(voir README).")
        st.stop()
    return sc
