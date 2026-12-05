import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from models.pca_health_index import PCAHealthIndex
from utils import ui
from utils.config import HORIZONS_H, SENSORS
from utils.data_access import load_metrics, load_pred, require_pipeline
from utils.visualization import hi_fig, style

ui.setup("Health Index & Prediction", "❤️")
sc = require_pipeline()
exp = load_metrics("experiments.json")
hx = exp["health_index"]
st.warning("Le HI mesure l'**écart statistique** au comportement de référence (PCA sur 4 capteurs), pas une santé mécanique mesurée. "
           "Il est sensible aux changements saisonniers/de charge. Zones 80/60/40 = paramètres indicatifs à valider.")
t1, t2, t3 = st.tabs(["Health Index", "Indicateurs individuels", "Prévision"])
with t1:
    st.plotly_chart(hi_fig(sc["HI"].dropna()), use_container_width=True)
    m = sc["HI"].resample("MS").mean().dropna()
    c1, c2 = st.columns(2)
    c1.plotly_chart(style(px.bar(x=m.index.strftime("%Y-%m"), y=m.values, labels={"x": "mois", "y": "HI moyen"}), 300, "Évolution mensuelle"), use_container_width=True)
    c2.plotly_chart(style(px.histogram(sc["HI"].dropna(), nbins=60), 300, "Distribution du HI"), use_container_width=True)
    c = st.columns(4)
    ui.kpi(c[0], "Composantes PCA", hx["n_composantes"])
    ui.kpi(c[1], "Variance cumulée", f"{hx['variance_cumulee'][hx['n_composantes'] - 1] * 100:.0f} %")
    ui.kpi(c[2], "Monotonicité (jour)", f"{hx['monotonicity_daily']:.2f}")
    ui.kpi(c[3], "Trendabilité (jour)", f"{hx['trendability_daily']:.2f}")
    st.caption("Prognosabilité : " + hx["note_prognosability"])
    st.plotly_chart(style(px.bar(x=[f"PC{i + 1}" for i in range(len(hx["variance_expliquee"]))], y=hx["variance_expliquee"], labels={"x": "", "y": "variance expliquée"}), 280), use_container_width=True)
with t2:
    st.info("Ces indicateurs mesurent l'écart de chaque capteur à sa référence (|z|). Ils ne représentent **pas** la santé mécanique indépendante d'un composant.")
    hm = PCAHealthIndex.load()
    run = sc[sc["model_mask"]]
    si = hm.individual_indicators(run.iloc[:: max(1, len(run) // 4000)])
    st.plotly_chart(style(px.line(si), 360), use_container_width=True)
with t3:
    H = st.selectbox("Horizon (h)", HORIZONS_H)
    r = exp["health_prediction"][str(H)]
    pr = load_pred(H)
    c = st.columns(4)
    mt = r["test_final_apres_reentrainement"]
    for col, (k, v) in zip(c, [("MAE", mt["MAE"]), ("RMSE", mt["RMSE"]), ("R²", mt["R2"]), ("MAPE %", mt["MAPE_%"])]):
        ui.kpi(col, k, f"{v:.2f}" if v is not None else "n/d")
    st.markdown(f"Modèle retenu (sur la validation) : **{r['modele_retenu']}** — backend : {r['backend']} — bat la persistance sur le test : **{r['bat_la_persistance_test']}**")
    for msg in r["diagnostic"]:
        st.caption("• " + msg)
    if pr is not None:
        fig = go.Figure([go.Scatter(x=pr.index, y=pr["y_true"], name="HI réel"), go.Scatter(x=pr.index, y=pr["y_pred"], name="HI prédit")])
        st.plotly_chart(style(fig, 330, f"Réel vs prédit (test, +{H} h)"), use_container_width=True)
        st.plotly_chart(style(px.histogram(pr["residual"], nbins=50), 250, "Résidus"), use_container_width=True)
    f = exp["prevision_future"]
    st.markdown(f"**Prévision statistique à partir de {f['base_heure']}** (HI courant {f['HI_courant']:.1f}) : " + ", ".join(f"+{h} h : {v:.1f}" for h, v in f["previsions"].items()))
    st.caption(f["avertissement"])
