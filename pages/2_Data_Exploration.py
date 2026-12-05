import tempfile
from pathlib import Path
import plotly.express as px
import streamlit as st
from preprocessing.cleaning import clean, load_raw
from preprocessing.validation import quality_report
from utils import ui
from utils.config import SENSORS
from utils.data_access import load_clean, load_metrics
from utils.visualization import sensor_fig, style

ui.setup("Data Management & Exploration", "🗂️")
up = st.file_uploader("Importer un export DCS (Excel .xlsx ou CSV, même structure que CFG_42_EDS_Data)", type=["xlsx", "csv"])
df, rep = None, None
if up is not None:
    with st.spinner("Lecture et nettoyage…"):
        tmp = Path(tempfile.gettempdir()) / up.name
        tmp.write_bytes(up.getvalue())
        raw = load_raw(tmp)
        df, info = clean(raw)
        rep = quality_report(raw, df, info)
else:
    df, rep = load_clean(), load_metrics("quality_report.json")
if df is None:
    st.warning("Aucune donnée : importez un fichier ou exécutez `run_stage1.py`.")
    st.stop()
t1, t2, t3, t4 = st.tabs(["Aperçu & qualité", "Statistiques & corrélations", "Visualisation", "Téléchargement"])
with t1:
    st.dataframe(df[SENSORS].head(200), use_container_width=True, height=250)
    c = st.columns(4)
    ui.kpi(c[0], "Observations", f"{rep['n_observations_grille']:,}")
    ui.kpi(c[1], "Manquants (brut, Torque)", f"{rep['manquants_bruts']['Torque']:,}", f"{rep['manquants_bruts_%']['Torque']} %")
    ui.kpi(c[2], "Zéros Temp_Liquid invalidés", f"{rep['temp_liquid_zeros']['n']:,}", f"{rep['temp_liquid_zeros']['n_blocs']} blocs")
    ui.kpi(c[3], "Lignes modélisables", f"{rep['n_lignes_modelisables']:,}")
    st.markdown("**Rupture de régime :** " + str(rep["rupture_regime_vibration"]))
    miss = df[SENSORS].isna().groupby(df.index.to_period("M")).mean().mul(100)
    miss.index = miss.index.astype(str)
    st.plotly_chart(style(px.bar(miss, barmode="group", labels={"value": "% manquants", "Date": "mois"}), 320), use_container_width=True)
with t2:
    st.dataframe(df[SENSORS].describe().T.round(2), use_container_width=True)
    run = df[df["model_mask"]][SENSORS]
    st.plotly_chart(style(px.imshow(run.corr().round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1), 380, "Corrélations (marche, régime 2)"), use_container_width=True)
with t3:
    s = st.selectbox("Capteur", SENSORS)
    a, b = st.slider("Période", df.index.min().to_pydatetime(), df.index.max().to_pydatetime(), (df.index.min().to_pydatetime(), df.index.max().to_pydatetime()))
    st.plotly_chart(sensor_fig(df.loc[a:b], s), use_container_width=True)
    st.caption("Affichage agrégé pour la lisibilité ; les modèles utilisent les données complètes.")
with t4:
    st.download_button("Télécharger les données nettoyées (CSV)", df[SENSORS + ["running", "regime", "model_mask"]].to_csv().encode(), "cfg42_clean.csv", "text/csv")
