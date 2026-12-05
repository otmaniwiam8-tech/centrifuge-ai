"""Explicabilité de l'Isolation Forest : SHAP (TreeExplainer) si disponible, sinon méthode d'occlusion (fallback documenté)."""
import numpy as np
import pandas as pd
from utils.config import LABELS, SENSORS

try:
    import shap
    HAS_SHAP = True
except ImportError:
    shap = None
    HAS_SHAP = False


def contributions(bundle, X: pd.DataFrame, background: pd.DataFrame = None, max_rows=2000):
    """Contribution de chaque variable au score d'anomalie (>0 : pousse vers l'anomalie).
    Retourne (DataFrame contributions, nom de la méthode)."""
    X = X.iloc[:max_rows]
    sc, model = bundle["scaler"], bundle["model"]
    Z = sc.transform(X)
    if HAS_SHAP:
        ex = shap.TreeExplainer(model)
        sv = -ex.shap_values(Z)  # IsolationForest : valeurs SHAP du score de normalité -> signe inversé
        return pd.DataFrame(sv, index=X.index, columns=X.columns), "SHAP TreeExplainer"
    base = -model.score_samples(Z)
    out = np.zeros_like(Z)
    for j in range(Z.shape[1]):
        Zj = Z.copy(); Zj[:, j] = 0.0   # remplacement par la moyenne du train (0 après standardisation)
        out[:, j] = base - (-model.score_samples(Zj))
    return pd.DataFrame(out, index=X.index, columns=X.columns), "occlusion (SHAP indisponible)"


def by_sensor(contrib: pd.DataFrame) -> pd.DataFrame:
    """Agrège les contributions des variables dérivées par capteur d'origine."""
    res = {s: contrib[[c for c in contrib.columns if c.startswith(s)]].sum(axis=1) for s in SENSORS}
    return pd.DataFrame(res)


def explain_text(row_contrib: pd.Series, top=2) -> str:
    """Explication en langage clair. Contribution statistique, PAS un diagnostic mécanique certain."""
    s = by_sensor(row_contrib.to_frame().T).iloc[0].sort_values(ascending=False)
    pos = [LABELS[k].lower() for k, v in s.items() if v > 0][:top]
    if not pos:
        return "Aucune variable ne contribue nettement à l'anomalie de ce point."
    return ("L'anomalie est principalement associée à des valeurs inhabituelles de : " + " et de ".join(pos) +
            ". (Contribution statistique au score ; ce n'est pas un diagnostic mécanique.)")
