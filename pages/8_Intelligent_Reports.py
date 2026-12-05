from pathlib import Path
import pandas as pd
import streamlit as st
from llm import assistant, report_generator as rg
from utils import ui
from utils.config import REPORTS
from utils.data_access import load_metrics, require_pipeline

ui.setup("Intelligent Reports", "📄")
sc = require_pipeline()
facts, exp, expl = load_metrics("facts.json"), load_metrics("experiments.json"), load_metrics("explainability.json")
kind = st.selectbox("Type de rapport", list(rg.KINDS), format_func=lambda k: rg.KINDS[k])
end_def = sc.index.max().normalize()
if kind == "daily":
    s = st.date_input("Jour", end_def.date()); start, end = pd.Timestamp(s), pd.Timestamp(s) + pd.Timedelta(hours=23, minutes=59)
elif kind == "weekly":
    s = st.date_input("Début de semaine", (end_def - pd.Timedelta(days=6)).date()); start, end = pd.Timestamp(s), pd.Timestamp(s) + pd.Timedelta(days=7, minutes=-1)
elif kind == "monthly":
    s = st.date_input("Premier jour du mois", end_def.replace(day=1).date()); start = pd.Timestamp(s); end = start + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23, minutes=59)
elif kind == "anomaly":
    ev = pd.read_csv("data/processed/anomaly_events.csv", parse_dates=["debut", "fin"]).head(20)
    i = st.selectbox("Événement", range(len(ev)), format_func=lambda k: f"{ev.debut[k]} · {ev.duree_min[k]} min")
    start, end = ev.debut[i] - pd.Timedelta(hours=6), ev.fin[i] + pd.Timedelta(hours=6)
elif kind == "health":
    start, end = sc.index.min(), sc.index.max()
else:
    a, b = st.date_input("Période", (sc.index.min().date(), sc.index.max().date()))
    start, end = pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(hours=23, minutes=59)
use_llm = st.checkbox(f"Reformuler le résumé et la conclusion avec le LLM ({assistant.provider() or 'aucune clé configurée'})", value=False, disabled=assistant.provider() is None)
if st.button("Générer le rapport (PDF + Word)", type="primary"):
    with st.spinner("Génération…"):
        files = rg.generate(kind, sc, facts, exp, expl, start, end, out_dir=REPORTS / "generated", use_llm=use_llm)
    for ext, p in files.items():
        st.download_button(f"Télécharger {ext.upper()}", Path(p).read_bytes(), Path(p).name)
