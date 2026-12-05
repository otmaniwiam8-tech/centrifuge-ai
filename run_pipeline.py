"""Pipeline scientifique complet (phases 2-8). Usage : python run_pipeline.py [--lstm] [--trials N]"""
import argparse, time
import numpy as np
import pandas as pd
from models import isolation_forest as ifm
from models import health_prediction as hp
from models.pca_health_index import PCAHealthIndex
from preprocessing.feature_engineering import build_features, chrono_split, if_feature_names
from utils.config import ALARMS, DATA_PROC, HORIZONS_H, METRICS, SENSORS, ensure_dirs
from utils.helpers import get_logger, load_df, save_df, save_json
from utils.metrics import diagnose_detection, monotonicity, trendability, classification_metrics

log = get_logger()
ap = argparse.ArgumentParser(); ap.add_argument("--lstm", action="store_true"); ap.add_argument("--trials", type=int, default=12)
args = ap.parse_args(); ensure_dirs(); T0 = time.time()

df = load_df(DATA_PROC / "cfg42_clean.csv.gz")
for c in df.columns:
    if df[c].dtype == object:
        df[c] = df[c].astype(bool)
mm = df["model_mask"].astype(bool)
feats = build_features(df)
idx = df.index[mm]
tr_i, va_i, te_i = chrono_split(idx)
split = pd.Series("none", index=df.index); split[tr_i] = "train"; split[va_i] = "val"; split[te_i] = "test"
log.info("lignes modèle train/val/test : %d/%d/%d", len(tr_i), len(va_i), len(te_i))
EXP = {"splits": {"train": [str(tr_i[0]), str(tr_i[-1])], "val": [str(va_i[0]), str(va_i[-1])], "test": [str(te_i[0]), str(te_i[-1])]}}

# ---------------- Isolation Forest ----------------
Xf = pd.concat([df[SENSORS], feats], axis=1)[if_feature_names()]
y_alarm = ifm.weak_labels(df, "alarm")
y_weak = ifm.weak_labels(df, "warning")
Xtr, Xva, Xte = Xf.loc[tr_i].dropna(), Xf.loc[va_i].dropna(), Xf.loc[te_i].dropna()
ytr_, yva, yte = y_weak.loc[Xtr.index], y_weak.loc[Xva.index], y_weak.loc[Xte.index]
log.info("pseudo-labels (surveillance) positifs train/val/test : %d/%d/%d ; alarme DCS test: %d", ytr_.sum(), yva.sum(), yte.sum(), y_alarm.loc[Xte.index].sum())

def run_if(params):
    sc, m, p = ifm.fit(Xtr, params)
    s_tr = ifm.score(sc, m, Xtr); thr = ifm.threshold(s_tr, p["contamination"])
    s_va, s_te = ifm.score(sc, m, Xva), ifm.score(sc, m, Xte)
    return sc, m, p, thr, {"val": ifm.evaluate(s_va, yva, thr), "test": ifm.evaluate(s_te, yte, thr), "test_alarme_DCS": ifm.evaluate(s_te, y_alarm.loc[Xte.index], thr), "train_taux_alertes_%": float((s_tr >= thr).mean() * 100)}

sc0, m0, p0, thr0, met0 = run_if({})
best, trials = ifm.optimize(Xtr, Xva, yva, n_trials=args.trials)
bp = {k: v for k, v in best.items() if k != "pr_auc_val"}
sc1, m1, p1, thr1, met1 = run_if(bp)
keep_opt = (met1["val"].get("pr_auc") or 0) >= (met0["val"].get("pr_auc") or 0)   # sélection sur validation
sc, m, p, thr = (sc1, m1, p1, thr1) if keep_opt else (sc0, m0, p0, thr0)
ifm.save(sc, m, p, thr)
diag = diagnose_detection(met1["val"], met1["val"].get("taux_alertes_%"))
EXP["isolation_forest"] = {"initial": {"params": p0, **met0}, "optimise": {"params": p1, **met1}, "retenu": "optimise" if keep_opt else "initial",
                          "essais": trials, "diagnostic": diag,
                          "avertissement": "Métriques calculées contre des PSEUDO-LABELS de seuil (vibration/température ≥ seuils de surveillance indicatifs pour val/test ; seuils DCS en test_alarme_DCS), non contre des pannes confirmées. "
                                           "Ces pseudo-labels sont des fonctions des capteurs d'entrée : PR-AUC/F1 mesurent l'accord avec les seuils, pas la capacité à détecter des défaillances."}
Xall = Xf.loc[idx].dropna()
df["if_score"] = np.nan; df.loc[Xall.index, "if_score"] = ifm.score(sc, m, Xall)
df["if_anomaly"] = (df["if_score"] >= thr).astype(int)
log.info("IF terminé %.0fs", time.time() - T0)

# ---------------- PCA Health Index ----------------
ref_idx = tr_i   # référence = période d'entraînement complète (supposée saine, à valider)
hi_model = PCAHealthIndex().fit(df.loc[ref_idx])
res = hi_model.transform(df.loc[idx]); df[["T2", "Q", "D", "HI_raw"]] = np.nan; df.loc[idx, ["T2", "Q", "D", "HI_raw"]] = res.values
df["HI"] = hi_model.smooth(df["HI_raw"])
hi_model.save()
dm = df["HI"].resample("D").mean().dropna()
mon = {"monotonicity_daily": monotonicity(dm.values), "trendability_daily": trendability(dm.values),
       "prognosability": None, "note_prognosability": "Non calculable : une seule unité, aucune défaillance confirmée (il faut plusieurs trajectoires run-to-failure)."}
dd = df.loc[idx]
wk = y_weak.loc[idx]
rel = {"HI_moyen_pseudo_alarme": float(dd.loc[wk == 1, "HI"].mean()) if (wk == 1).any() else None,
       "HI_moyen_hors_alarme": float(dd.loc[wk == 0, "HI"].mean()),
       "HI_moyen_reference": float(df.loc[ref_idx, "HI"].mean()), "HI_moyen_test": float(df.loc[te_i, "HI"].mean()),
       "HI_pct5_test": float(df.loc[te_i, "HI"].quantile(0.05)),
       "AUC_D_vs_pseudo_labels_test": None}
from sklearn.metrics import roc_auc_score
yt = y_alarm.loc[te_i]
if yt.sum() and yt.sum() < len(yt):
    rel["AUC_D_vs_pseudo_labels_test"] = float(roc_auc_score(yt, df.loc[te_i, "D"]))
cm = dd[SENSORS].corr()
rel["corr_HI_capteurs"] = {c: float(dd["HI"].corr(dd[c])) for c in SENSORS}
EXP["health_index"] = {"n_composantes": hi_model.k, "variance_expliquee": hi_model.explained_variance_ratio_.tolist(),
                       "variance_cumulee": np.cumsum(hi_model.explained_variance_ratio_).tolist(),
                       "alpha_beta": [hi_model.alpha, hi_model.beta], "t2_ref_p99": hi_model.t2_ref, "q_ref_p99": hi_model.q_ref,
                       "reference": [str(ref_idx[0]), str(ref_idx[-1])], **mon, "pertinence": rel,
                       "avertissement": "HI = écart statistique au comportement de référence (4 capteurs), pas une santé mécanique mesurée. La référence est supposée saine (non validée). "
                                        "La dérive saisonnière (article) peut abaisser le HI sans défaut."}
log.info("PCA/HI terminé %.0fs", time.time() - T0)

# ---------------- LSTM Autoencoder (optionnel, nécessite TensorFlow) ----------------
if args.lstm:
    from models import lstm_autoencoder as lae
    EXP["lstm_autoencoder"] = lae.run_stage(df, tr_i, va_i, te_i, trials=args.trials)
    ls = load_df(DATA_PROC / "lstm_scores.csv.gz")
    df = df.join(ls)
else:
    EXP["lstm_autoencoder"] = {"statut": "non exécuté : TensorFlow absent de cet environnement. Lancer `python run_pipeline.py --lstm` après `pip install tensorflow optuna`."}

# ---------------- Prévision du HI ----------------
h = hp.build_hourly(df, df["HI"])
hf = hp.hourly_features(h)
pred_res, models, preds = {}, {}, {}
for H in HORIZONS_H:
    r, fm, cols, pr = hp.run_horizon(h, hf, H, n_trials=max(6, args.trials // 2))
    pred_res[str(H)] = r; models[H] = (fm, cols); preds[H] = pr
    pr.to_csv(METRICS / f"pred_test_h{H}.csv"); log.info("horizon %dh: test RMSE %.2f (persistance %.2f)", H, r["test_final_apres_reentrainement"]["RMSE"], r["persistence"]["test"]["RMSE"])
hp.save(models)
EXP["health_prediction"] = pred_res
last = hf.dropna(subset=["HI_lag0"]).iloc[[-1]]
EXP["prevision_future"] = {"base_heure": str(last.index[0]), "HI_courant": float(last["HI_lag0"].iloc[0]),
                           "previsions": {str(H): (float(last["HI_lag0"].iloc[0]) if models[H][0][1] == "persistance" else float(models[H][0][0].predict(last[models[H][1]])[0] + (last["HI_lag0"].iloc[0] if models[H][0][1] == "delta" else 0.0))) for H in HORIZONS_H},
                           "avertissement": "Prévision statistique du HI, pas une prédiction de panne ni un RUL (aucune défaillance confirmée dans les données)."}

# ---------------- Détection combinée + événements ----------------
df["lstm_anomaly"] = df["lstm_anomaly"].fillna(0).astype(int) if "lstm_anomaly" in df else 0
df["combined"] = np.select([(df["if_anomaly"] == 1) & (df["lstm_anomaly"] == 1), df["if_anomaly"] == 1, df["lstm_anomaly"] == 1],
                           ["both", "if_only", "lstm_only"], "none") if args.lstm else np.where(df["if_anomaly"] == 1, "if_only", "none")
df["weak_label"] = y_weak
df["split"] = split


def events(d, flag="if_anomaly", gap=5):
    a = d[d[flag] == 1]
    if a.empty:
        return pd.DataFrame()
    grp = (a.index.to_series().diff() > pd.Timedelta(minutes=gap)).cumsum()
    rows = []
    for _, g in a.groupby(grp.values):
        z = {c: abs((g[c].mean() - dd[c].mean()) / dd[c].std()) for c in SENSORS}
        rows.append({"debut": g.index[0], "fin": g.index[-1], "duree_min": len(g), "score_max": g["if_score"].max(),
                     **{f"{c}_max": g[c].max() for c in SENSORS}, "capteur_dominant": max(z, key=z.get), "HI_min": g["HI"].min()})
    return pd.DataFrame(rows).sort_values("score_max", ascending=False)

ev = events(df)
ev.to_csv(DATA_PROC / "anomaly_events.csv", index=False)
keep_cols = SENSORS + ["running", "regime", "model_mask", "Temp_Liquid_zero", "if_score", "if_anomaly", "lstm_anomaly", "combined", "T2", "Q", "HI_raw", "HI", "weak_label", "split"] + [c for c in df.columns if c.startswith("lstm_") and c not in ("lstm_anomaly",)]
save_df(df[keep_cols], DATA_PROC / "scores.csv.gz")
EXP["evenements_anomalies"] = {"n_evenements": int(len(ev)), "n_minutes_anomalies_IF": int(df["if_anomaly"].sum()), "taux_%_des_minutes_scorees": float(df.loc[idx, "if_anomaly"].mean() * 100)}
save_json(EXP, METRICS / "experiments.json")

# ---------------- Faits structurés (entrée du LLM / des rapports) ----------------
now = df.loc[df["Torque"].notna()].iloc[-1]
lastrun = df[df["model_mask"]].iloc[-1]
facts = {"dernier_instant_donnees": str(df["Torque"].last_valid_index()), "dernieres_valeurs": {c: float(now[c]) for c in SENSORS if pd.notna(now[c])},
         "derniere_mesure_en_marche": {"date": str(lastrun.name), **{c: float(lastrun[c]) for c in SENSORS}, "HI": float(lastrun["HI"]) if pd.notna(lastrun["HI"]) else None},
         "HI_moyen_periode_test": rel["HI_moyen_test"], "n_evenements_anomalies": int(len(ev)),
         "top_evenements": ev.head(5).astype(str).to_dict(orient="records") if len(ev) else [], "prevision": EXP["prevision_future"],
         "metriques": {"IF": EXP["isolation_forest"]["optimise"]["test"], "HI": {k: EXP["health_index"][k] for k in ("monotonicity_daily", "trendability_daily", "n_composantes")},
                       "prediction": {k: v["test_final_apres_reentrainement"] for k, v in pred_res.items()}},
         "limites": ["Aucune panne confirmée dans les données : pas de RUL.", "Seuils DCS = références, pas des preuves de défaillance.", "Rupture de régime de la vibration le 2022-11-08.", EXP["lstm_autoencoder"].get("statut", "LSTM exécuté")]}
save_json(facts, METRICS / "facts.json")
log.info("PIPELINE TERMINÉ en %.0fs", time.time() - T0)
