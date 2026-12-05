"""Métriques d'évaluation et diagnostic automatique (sans jamais modifier artificiellement les résultats)."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)


def regression_metrics(y_true, y_pred, mape_min_abs=1.0):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mse = mean_squared_error(y_true, y_pred)
    ok = np.abs(y_true) >= mape_min_abs
    mape = float(np.mean(np.abs((y_true[ok] - y_pred[ok]) / y_true[ok])) * 100) if ok.any() else None
    return {"MAE": float(mean_absolute_error(y_true, y_pred)), "MSE": float(mse), "RMSE": float(np.sqrt(mse)),
            "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None, "MAPE_%": mape, "n": int(len(y_true))}


def classification_metrics(y_true, y_pred, scores=None):
    """Métriques de classification. Retourne seulement les comptes si une seule classe est présente."""
    y_true, y_pred = np.asarray(y_true).astype(int), np.asarray(y_pred).astype(int)
    out = {"n": int(len(y_true)), "n_positifs_ref": int(y_true.sum()), "n_alertes": int(y_pred.sum()),
           "taux_alertes_%": float(y_pred.mean() * 100) if len(y_pred) else None}
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        out["note"] = "Une seule classe dans les labels de référence : métriques supervisées non calculées."
        return out
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out.update({"accuracy": float(accuracy_score(y_true, y_pred)),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "FPR": float(fp / (fp + tn)) if fp + tn else None, "FNR": float(fn / (fn + tp)) if fn + tp else None,
                "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]})
    if scores is not None:
        out["roc_auc"] = float(roc_auc_score(y_true, scores))
        out["pr_auc"] = float(average_precision_score(y_true, scores))
    return out


def monotonicity(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 3:
        return None
    d = np.diff(x)
    return float(abs((d > 0).sum() - (d < 0).sum()) / (len(x) - 1))


def trendability(x):
    """|corrélation de Spearman| entre l'indicateur et le temps."""
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    if ok.sum() < 3:
        return None
    r, _ = spearmanr(np.arange(len(x))[ok], x[ok])
    return float(abs(r))


def diagnose_regression(train_m, val_m, test_m=None):
    """Diagnostic automatique : sur/sous-apprentissage, mauvaise généralisation."""
    msgs = []
    if train_m["R2"] is not None and val_m["R2"] is not None:
        gap = train_m["R2"] - val_m["R2"]
        if gap > 0.15:
            msgs.append(f"Surapprentissage probable (R² train {train_m['R2']:.2f} vs val {val_m['R2']:.2f}).")
        if train_m["R2"] < 0.3:
            msgs.append("Sous-apprentissage probable (R² train faible) : enrichir les variables ou la complexité.")
    if test_m and val_m["RMSE"] and test_m["RMSE"] > 1.5 * val_m["RMSE"]:
        msgs.append(f"Mauvaise généralisation : RMSE test {test_m['RMSE']:.2f} > 1.5 × RMSE val {val_m['RMSE']:.2f} "
                    "(dérive saisonnière possible).")
    return msgs or ["Aucun problème majeur détecté par les règles automatiques."]


def diagnose_detection(cls_val, anomaly_rate_pct):
    msgs = []
    if anomaly_rate_pct is not None and anomaly_rate_pct > 5:
        msgs.append(f"Taux d'alertes élevé ({anomaly_rate_pct:.1f} %) : seuil trop bas / trop de faux positifs probables.")
    if anomaly_rate_pct is not None and anomaly_rate_pct < 0.05:
        msgs.append("Taux d'alertes très faible : risque de faux négatifs.")
    if "recall" in cls_val and cls_val["recall"] < 0.5:
        msgs.append(f"Rappel faible ({cls_val['recall']:.2f}) vs pseudo-labels : trop de faux négatifs.")
    if "precision" in cls_val and cls_val["precision"] < 0.2:
        msgs.append(f"Précision faible ({cls_val['precision']:.2f}) vs pseudo-labels : trop de faux positifs "
                    "(les pseudo-labels de seuil ne couvrent pas les anomalies de comportement).")
    return msgs or ["Aucun problème majeur détecté par les règles automatiques."]
