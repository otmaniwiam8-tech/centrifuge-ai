import pandas as pd
import plotly.express as px
import streamlit as st
from explainability import shap_isolation_forest as sx
from models import isolation_forest as ifm
from preprocessing.feature_engineering import build_features, if_feature_names
from utils import ui
from utils.config import SENSORS
from utils.data_access import load_clean, load_events, load_metrics, require_pipeline
from utils.visualization import style

ui.setup("Explainable AI", "🔍")
sc = require_pipeline()
ex = load_metrics("explainability.json")
st.caption(f"Méthode : **{ex.get('methode', 'n/d')}**. Les contributions sont statistiques (score de l'Isolation Forest), pas un diagnostic mécanique certain.")
imp = pd.Series(ex["importance_variables"]).head(15)[::-1]
l, r = st.columns(2)
l.plotly_chart(style(px.bar(x=imp.values, y=imp.index, orientation="h", labels={"x": "|contribution| moyenne", "y": ""}), 420, "Importance des variables"), use_container_width=True)
r.plotly_chart(style(px.bar(pd.Series(ex["importance_capteurs"]), labels={"value": "|contribution| moyenne", "index": ""}), 420, "Importance par capteur"), use_container_width=True)
st.markdown("### Expliquer une anomalie")
ev = load_events().head(30)
if ev.empty:
    st.info("Aucun événement.")
    st.stop()
lab = [f"{r.debut} · {r.duree_min} min · score {r.score_max:.3f}" for r in ev.itertuples()]
i = st.selectbox("Événement", range(len(ev)), format_func=lambda k: lab[k])
row = ev.iloc[i]
seg = sc.loc[row["debut"]:row["fin"]]
peak = seg["if_score"].idxmax()
clean = load_clean()
win = clean.loc[peak - pd.Timedelta(minutes=120):peak]
X = pd.concat([win[SENSORS], build_features(win)], axis=1)[if_feature_names()].iloc[[-1]].fillna(0)
C, method = sx.contributions(ifm.load(), X)
S = sx.by_sensor(C).iloc[0]
st.success(sx.explain_text(C.iloc[0]))
st.plotly_chart(style(px.bar(x=S.index, y=S.values, labels={"x": "", "y": "contribution au score"}), 300, f"Contributions au pic ({peak})"), use_container_width=True)
st.plotly_chart(style(px.bar(C.iloc[0].sort_values().tail(12), orientation="h", labels={"value": "contribution", "index": ""}), 380, "Variables les plus contributives"), use_container_width=True)
st.caption("Les graphiques SHAP complets (summary, waterfall, dependence) s'activent si le paquet `shap` est installé (voir requirements.txt).")
