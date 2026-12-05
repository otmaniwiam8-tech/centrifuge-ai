"""Validation et rapport de qualité des données."""
import numpy as np
import pandas as pd
from utils.config import ALARMS, PHYSICAL_LIMITS, SENSORS


def _runs(mask: pd.Series) -> pd.DataFrame:
    m = mask.values.astype(int)
    d = np.diff(np.r_[0, m, 0])
    s, e = np.where(d == 1)[0], np.where(d == -1)[0]
    return pd.DataFrame({"start": mask.index[s], "end": mask.index[np.minimum(e - 1, len(mask) - 1)], "len_min": e - s})


def quality_report(raw: pd.DataFrame, clean: pd.DataFrame, info: dict) -> dict:
    """raw : données brutes (colonne Date + capteurs) ; clean : sortie de cleaning.clean."""
    r = {}
    r["n_observations_brutes"] = int(len(raw))
    r["n_observations_grille"] = int(len(clean))
    r["date_min"], r["date_max"] = str(clean.index.min()), str(clean.index.max())
    d = raw["Date"].dropna().sort_values().diff().dt.total_seconds()
    r["frequence_s"] = d.value_counts().head(3).to_dict()
    r["doublons_date"] = int(raw["Date"].duplicated().sum())
    r["doublons_lignes"] = int(raw.duplicated().sum())
    nums = raw[SENSORS].apply(pd.to_numeric, errors="coerce")
    r["valeurs_infinies"] = {c: int(np.isinf(nums[c]).sum()) for c in SENSORS}
    r["manquants_bruts"] = {c: int(nums[c].isna().sum()) for c in SENSORS}
    r["manquants_bruts_%"] = {c: round(float(nums[c].isna().mean() * 100), 3) for c in SENSORS}
    r["stats_brutes"] = nums.describe().T.round(3).to_dict(orient="index")
    allnan = nums[["Torque", "Vibration", "Temp_Solid"]].isna().all(axis=1)
    allnan.index = clean.index[: len(allnan)] if len(allnan) == len(clean) else allnan.index
    blocks = _runs(clean[["Torque_raw", "Vibration_raw", "Temp_Solid_raw"]].isna().all(axis=1))
    r["blocs_manquants_3_capteurs"] = [
        {"debut": str(b.start), "fin": str(b.end), "duree_min": int(b.len_min)}
        for b in blocks.sort_values("len_min", ascending=False).itertuples()]
    zb = _runs(clean["Temp_Liquid_zero"])
    r["temp_liquid_zeros"] = {"n": int(clean["Temp_Liquid_zero"].sum()), "n_blocs": int(len(zb)),
                              "plus_long_bloc_min": int(zb.len_min.max()) if len(zb) else 0,
                              "plus_long_bloc_debut": str(zb.sort_values("len_min").iloc[-1].start) if len(zb) else None}
    r["valeurs_hors_limites_physiques"] = info.get("physical_violations", {})
    r["imputees"] = info.get("imputed", {})
    r["manquants_apres_nettoyage"] = {c: int(clean[c].isna().sum()) for c in SENSORS}
    r["depassements_seuils_alarme"] = {
        c: {"seuil": ALARMS[c], "n": int((clean[c] >= ALARMS[c]).sum()),
            "%_valides": round(float((clean[c] >= ALARMS[c]).sum() / max(clean[c].notna().sum(), 1) * 100), 3)} for c in SENSORS}
    r["rupture_regime_vibration"] = info.get("regime_break")
    r["part_en_marche_%"] = round(float(clean["running"].mean() * 100), 2)
    r["n_lignes_modelisables"] = int(clean["model_mask"].sum())
    r["stats_nettoyees"] = clean[SENSORS].describe().T.round(3).to_dict(orient="index")
    return r


def report_markdown(r: dict) -> str:
    L = ["# Rapport de qualité des données — CFG-42", ""]
    L += [f"- Observations (grille 1 min) : **{r['n_observations_grille']:,}**", f"- Période : {r['date_min']} → {r['date_max']}",
          f"- Doublons de date : {r['doublons_date']} | lignes dupliquées : {r['doublons_lignes']}",
          f"- Valeurs infinies : {r['valeurs_infinies']}", f"- Manquants bruts : {r['manquants_bruts']} ({r['manquants_bruts_%']} %)", ""]
    L.append("## Blocs manquants (3 capteurs)")
    for b in r["blocs_manquants_3_capteurs"][:10]:
        L.append(f"- {b['debut']} → {b['fin']} ({b['duree_min']} min)")
    z = r["temp_liquid_zeros"]
    L += ["", "## Zéros suspects Temp_Liquid", f"- {z['n']} valeurs à 0 en {z['n_blocs']} blocs (plus long : {z['plus_long_bloc_min']} min "
          f"depuis {z['plus_long_bloc_debut']}). Traitées comme invalides (NaN + indicateur).", ""]
    L += ["## Rupture de régime de la vibration", f"- {r['rupture_regime_vibration']}", ""]
    L += ["## Dépassements des seuils d'alarme DCS"]
    for c, v in r["depassements_seuils_alarme"].items():
        L.append(f"- {c} ≥ {v['seuil']} : {v['n']} ({v['%_valides']} % des valeurs valides)")
    L += ["", "## Traitement", f"- Imputations (lacunes ≤ 10 min) : {r['imputees']}", f"- Manquants après nettoyage : {r['manquants_apres_nettoyage']}",
          f"- Part en marche (torque ≥ 10 %) : {r['part_en_marche_%']} %", f"- Lignes modélisables : {r['n_lignes_modelisables']:,}",
          "", "Les valeurs extrêmes n'ont **pas** été supprimées (anomalies industrielles potentielles)."]
    return "\n".join(L)
