import pandas as pd
import plotly.express as px
import streamlit as st
from models import health_prediction as hp
from models import isolation_forest as ifm
from preprocessing.feature_engineering import build_features, chrono_split, if_feature_names
from utils import ui
from utils.config import HORIZONS_H, METRICS, SENSORS
from utils.data_access import load_clean, load_metrics, require_pipeline
from utils.helpers import load_json, save_json
from utils.visualization import style

ui.setup("Model Performance & Optimization", "🎯")
require_pipeline()
exp = load_metrics("experiments.json")
st.warning(exp["isolation_forest"]["avertissement"])
t1, t2, t3, t4, t5 = st.tabs(["Isolation Forest", "LSTM Autoencoder", "Health Index", "Prédiction", "Optimisation"])
with t1:
    f = exp["isolation_forest"]
    rows = []
    for ver in ("initial", "optimise"):
        for sp in ("val", "test", "test_alarme_DCS"):
            m = f[ver].get(sp) if sp != "test_alarme_DCS" else f[ver].get(sp)
            if m:
                rows.append({"version": ver, "jeu": sp, **{k: v for k, v in m.items() if k not in ("confusion_matrix", "note")}})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    cm = f["optimise"]["test"].get("confusion_matrix")
    if cm:
        st.plotly_chart(style(px.imshow(cm, text_auto=True, x=["pred 0", "pred 1"], y=["réel 0", "réel 1"], color_continuous_scale="Blues"), 300, "Matrice de confusion (test, pseudo-labels)"), use_container_width=True)
    st.markdown(f"Version retenue (sélection sur validation) : **{f['retenu']}** · Paramètres : `{f['optimise']['params']}`")
    for m in f["diagnostic"]:
        st.caption("• " + m)
with t2:
    L = exp["lstm_autoencoder"]
    if L.get("statut") == "exécuté":
        st.json({k: v for k, v in L.items() if k not in ("initial", "optimise", "essais")})
        for ver in ("initial", "optimise"):
            h = L[ver]["history"]
            st.plotly_chart(style(px.line(pd.DataFrame({"Training loss": h["loss"], "Validation loss": h["val_loss"]})), 300, f"Courbes d'apprentissage ({ver})"), use_container_width=True)
    else:
        st.info(L.get("statut"))
with t3:
    h = exp["health_index"]
    st.json({k: v for k, v in h.items() if k not in ("variance_expliquee", "variance_cumulee")})
    st.caption(h["avertissement"])
with t4:
    rows = []
    for H in HORIZONS_H:
        r = exp["health_prediction"][str(H)]
        rows.append({"horizon_h": H, "retenu": r["modele_retenu"], "cible": r["mode_cible_retenu"], **{f"{k}_test": v for k, v in r["test_final_apres_reentrainement"].items()},
                     "RMSE_persistance_test": r["persistence"]["test"]["RMSE"], "bat_persistance": r["bat_la_persistance_test"]})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    H = st.selectbox("Détail horizon", HORIZONS_H)
    r = exp["health_prediction"][str(H)]
    for k, c in r["candidats"].items():
        st.markdown(f"**Cible {k}** — RMSE val/test (initial) {c['initial']['val']['RMSE']:.2f}/{c['initial']['test']['RMSE']:.2f} · (optimisé) {c['optimise']['val']['RMSE']:.2f}/{c['optimise']['test']['RMSE']:.2f}")
    for m in r["diagnostic"]:
        st.caption("• " + m)
    cle = r["mode_cible_retenu"] if r["mode_cible_retenu"] in r["candidats"] else min(r["candidats"], key=lambda c: r["candidats"][c]["val_rmse_retenu"])
    st.dataframe(pd.DataFrame(r["candidats"][cle]["essais"]), use_container_width=True)
with t5:
    st.markdown("Optimisation chronologique (Optuna si installé, sinon recherche aléatoire). Sélection sur la **validation**, jamais sur le test.")
    n = st.slider("Nombre d'essais", 4, 40, 10)
    target = st.radio("Modèle", ["Isolation Forest", "Prédiction du HI (+1 h)"], horizontal=True)
    if st.button("RUN HYPERPARAMETER OPTIMIZATION", type="primary"):
        bar, box = st.progress(0.0), st.empty()
        log = []
        def prog(i, tot, t):
            bar.progress(i / tot); log.append(t); box.dataframe(pd.DataFrame(log), use_container_width=True)
        clean = load_clean()
        if target == "Isolation Forest":
            mm = clean["model_mask"].astype(bool)
            idx = clean.index[mm]; tr, va, _ = chrono_split(idx)
            Xf = pd.concat([clean[SENSORS], build_features(clean)], axis=1)[if_feature_names()]
            Xtr, Xva = Xf.loc[tr].dropna(), Xf.loc[va].dropna()
            yva = ifm.weak_labels(clean, "warning").loc[Xva.index]
            best, trials = ifm.optimize(Xtr, Xva, yva, n_trials=n, progress=prog)
            score_key = "pr_auc_val"
        else:
            sc = require_pipeline()
            h = hp.build_hourly(clean, sc["HI"]); hf = hp.hourly_features(h)
            y = h["HI"].shift(-1); D = hf.join(y.rename("y")).dropna(subset=["y", "HI_lag0"])
            tr = D.iloc[: int(len(D) * 0.6)]
            best, trials = hp.optimize(tr.drop(columns="y"), tr["y"], n_trials=n, progress=prog)
            score_key = "cv_rmse"
        st.success(f"Meilleure configuration ({score_key} = {best[score_key]:.4f})")
        st.json(best)
        hist = load_json(METRICS / "experiments_history.json", [])
        hist.append({"modele": target, "meilleur": best, "n_essais": n})
        save_json(hist, METRICS / "experiments_history.json")
        st.caption("Pour adopter cette configuration, relancez `python run_pipeline.py --trials N` (la sélection finale se fait sur la validation, puis test indépendant).")
    hist = load_json(METRICS / "experiments_history.json", [])
    if hist:
        st.markdown("#### Historique des expériences")
        st.dataframe(pd.json_normalize(hist), use_container_width=True)
