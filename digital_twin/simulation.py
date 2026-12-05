"""SIMULATION NUMÉRIQUE (pas une simulation physique) : on perturbe les valeurs de capteurs et on évalue statuts + HI estimé
avec le modèle PCA calibré. Aucune donnée moteur ni paramètre mécanique n'est supposée."""
import numpy as np
import pandas as pd
from utils.config import ALARMS, SENSORS, WARNINGS

SCENARIOS = {
    "Fonctionnement normal": {},
    "Augmentation des vibrations": {"Vibration": 4.0},
    "Augmentation de la température": {"Temp_Solid": 12.0, "Temp_Liquid": 12.0},
    "Augmentation du couple": {"Torque": 15.0},
    "Dégradation simultanée": {"Torque": 10.0, "Vibration": 3.0, "Temp_Solid": 8.0, "Temp_Liquid": 8.0},
}
RANK = {"unknown": -1, "ok": 0, "watch": 1, "critical": 2}


def sensor_status(name, value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "unknown"
    if value >= ALARMS[name]:
        return "critical"
    if value >= WARNINGS[name]:
        return "watch"
    return "ok"


def baseline_values(scores: pd.DataFrame) -> dict:
    """Valeurs de départ : médiane des mesures en marche (régime 2)."""
    d = scores[scores["model_mask"].astype(bool)]
    return {c: float(d[c].median()) for c in SENSORS}


def apply_scenario(base: dict, name: str, intensity=1.0, overrides: dict = None) -> dict:
    v = dict(base)
    for c, delta in SCENARIOS[name].items():
        v[c] = v[c] + delta * intensity
    if overrides:
        v.update(overrides)
    v["Torque"] = min(v["Torque"], 110.0)
    return v


def estimate_hi(hi_model, values: dict) -> float:
    X = pd.DataFrame([values], columns=SENSORS)
    return float(hi_model.transform(X)["HI_raw"].iloc[0])


def _worst(*s):
    return max(s, key=lambda k: RANK[k])


def component_states(values: dict, hi: float = None) -> dict:
    st = {c: sensor_status(c, values.get(c)) for c in SENSORS}
    comp = {"Corps principal (bol)": st["Vibration"], "Moteur": st["Torque"], "Arbre de transmission": _worst(st["Torque"], st["Vibration"]),
            "Accouplement": st["Torque"], "Roulement côté solide": _worst(st["Temp_Solid"], st["Vibration"]),
            "Roulement côté liquide": _worst(st["Temp_Liquid"], st["Vibration"]) if st["Temp_Liquid"] != "unknown" else "unknown",
            "Carter": st["Vibration"]}
    if hi is not None and hi < 60:   # le HI global influence l'état visuel général
        comp = {k: ("watch" if v == "ok" else v) for k, v in comp.items()}
    return comp


def global_status(hi, comp):
    worst = _worst(*comp.values())
    if worst == "critical" or (hi is not None and hi < 40):
        return "critical"
    if worst == "watch" or (hi is not None and hi < 60):
        return "watch"
    return "ok"


def alerts(values: dict):
    out = []
    for c in SENSORS:
        s = sensor_status(c, values.get(c))
        if s == "critical":
            out.append(f"{c} = {values[c]:.1f} >= seuil d'alarme {ALARMS[c]:g}")
        elif s == "watch":
            out.append(f"{c} = {values[c]:.1f} >= seuil de surveillance indicatif {WARNINGS[c]:g}")
    return out


def simulate(hi_model, base, name, intensity=1.0, overrides=None):
    after = apply_scenario(base, name, intensity, overrides)
    hb, ha = estimate_hi(hi_model, base), estimate_hi(hi_model, after)
    cb, ca = component_states(base, hb), component_states(after, ha)
    return {"scenario": name, "avant": base, "apres": after, "HI_avant": hb, "HI_apres": ha, "alertes": alerts(after),
            "composants_avant": cb, "composants_apres": ca, "statut_global_apres": global_status(ha, ca),
            "nature": "simulation numérique (valeurs de capteurs perturbées) — pas une simulation physique"}
