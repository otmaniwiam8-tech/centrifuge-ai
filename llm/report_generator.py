"""Génération de rapports (PDF via ReportLab, Word via python-docx) à partir de résultats réels. Le LLM (optionnel) ne fait que reformuler."""
import json
from datetime import datetime
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from llm import assistant
from utils.config import ALARMS, FIGS, LABELS, REPORTS, SENSORS, UNITS

KINDS = {"daily": "Rapport journalier", "weekly": "Rapport hebdomadaire", "monthly": "Rapport mensuel", "custom": "Rapport personnalisé",
         "anomaly": "Rapport d'anomalie", "health": "Rapport de santé"}
SAFE = {"≥": ">=", "≤": "<=", "→": "->", "≈": "~", "−": "-", "²": "2", "×": "x", "’": "'", "—": "-", "–": "-", "•": "-"}


def _s(t):
    t = str(t)
    for a, b in SAFE.items():
        t = t.replace(a, b)
    return t.encode("latin-1", "replace").decode("latin-1")


def period_facts(scores: pd.DataFrame, start, end) -> dict:
    d = scores.loc[start:end]
    run = d[d["model_mask"].astype(bool)]
    out = {"debut": str(start), "fin": str(end), "n_minutes": int(len(d)), "n_minutes_en_marche_valides": int(len(run)),
           "capteurs": {c: {"moyenne": _f(d[c].mean()), "min": _f(d[c].min()), "max": _f(d[c].max()), "ecart_type": _f(d[c].std()),
                            "depassements_alarme": int((d[c] >= ALARMS[c]).sum()), "derniere_valeur": _f(d[c].dropna().iloc[-1]) if d[c].notna().any() else None}
                        for c in SENSORS},
           "HI": {"moyen": _f(run["HI"].mean()), "min": _f(run["HI"].min()), "dernier": _f(run["HI"].dropna().iloc[-1]) if run["HI"].notna().any() else None},
           "anomalies_IF_minutes": int(d["if_anomaly"].sum()), "taux_anomalies_%": _f(run["if_anomaly"].mean() * 100) if len(run) else None}
    return out


def _f(x):
    return None if pd.isna(x) else round(float(x), 2)


def make_figure(scores, start, end, path):
    d = scores.loc[start:end]
    step = max(1, len(d) // 3000)
    d = d.iloc[::step]
    fig, ax = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True)
    ax[0].plot(d.index, d["HI"], lw=.8); ax[0].set_ylabel("HI (0-100)"); ax[0].axhline(60, ls="--", c="orange", lw=.6)
    ax[1].plot(d.index, d["Vibration"], lw=.7); ax[1].axhline(ALARMS["Vibration"], c="r", ls="--", lw=.6); ax[1].set_ylabel("Vibration mm/s")
    ax[2].plot(d.index, d["Temp_Solid"], lw=.7, label="solide"); ax[2].plot(d.index, d["Temp_Liquid"].where(d["Temp_Liquid"] > 0), lw=.7, label="liquide")
    ax[2].legend(fontsize=7); ax[2].set_ylabel("Temp. C")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
    return str(path)


def recommendations(pf, facts):
    rec = []
    hi = pf["HI"]["moyen"]
    if hi is not None and hi < 60:
        rec.append("Le HI moyen de la période est bas : vérifier s'il s'agit d'un changement de régime de charge/saison avant d'y voir une dégradation.")
    for c, v in pf["capteurs"].items():
        if v["depassements_alarme"]:
            rec.append(f"{LABELS[c]} : {v['depassements_alarme']} minute(s) au-dessus du seuil DCS ({ALARMS[c]:g}) : examiner le contexte (démarrage/arrêt, surcharge).")
    rec.append("Valider les seuils de surveillance indicatifs et la période de référence du HI avec le service maintenance de l'exploitant.")
    rec.append("Aucune panne confirmée n'existe dans les données : ces résultats servent d'aide à la surveillance, pas de diagnostic ni de RUL.")
    return rec


def build_sections(kind, pf, facts, exp, expl, use_llm=False):
    m = exp.get("isolation_forest", {}).get("optimise", {}).get("test", {})
    hp = exp.get("health_prediction", {})
    pr = facts.get("prevision", {})
    S = []
    S.append(("Résumé exécutif", [f"Période analysée : {pf['debut']} au {pf['fin']} ({pf['n_minutes']} minutes, dont {pf['n_minutes_en_marche_valides']} en marche avec 4 capteurs valides).",
                                  f"HI moyen : {pf['HI']['moyen']} (min {pf['HI']['min']}). Anomalies Isolation Forest : {pf['anomalies_IF_minutes']} minutes ({pf['taux_anomalies_%']} % des minutes en marche).",
                                  "Observations = mesures réelles ; prédictions = modèles statistiques ; aucune panne confirmée dans les données."]))
    S.append(("Présentation de la centrifugeuse", ["Centrifugeuse Sulzer CFG-42, Arab Potash Company (Jordanie), supervisée par DCS ABB 800xA. Quatre capteurs publiés : torque (% charge nominale), "
                                                  "vibration (mm/s RMS), température de roulement côté solide et côté liquide (°C), au pas d'une minute."]))
    S.append(("État global", [f"Dernier HI de la période : {pf['HI']['dernier']}. Zones indicatives (à valider) : 80-100 bon, 60-80 surveillance, 40-60 dégradation, <40 critique."]))
    S.append(("Analyse des capteurs", [("table", [["Capteur", "Moy.", "Min", "Max", "Écart-type", "Dépass. alarme"]] +
                                       [[LABELS[c], v["moyenne"], v["min"], v["max"], v["ecart_type"], v["depassements_alarme"]] for c, v in pf["capteurs"].items()])]))
    S.append(("Anomalies détectées", [f"{facts.get('n_evenements_anomalies')} événements sur l'ensemble du jeu de données (Isolation Forest). Principaux : " +
                                      "; ".join(f"{e.get('debut')} (durée {e.get('duree_min')} min, capteur dominant {e.get('capteur_dominant')})" for e in facts.get("top_evenements", [])[:3])]))
    S.append(("Health Index", [f"HI par PCA (T² de Hotelling + Q/SPE) calibré sur la période de référence ; monotonicité journalière {exp.get('health_index', {}).get('monotonicity_daily')}, "
                               f"trendabilité {exp.get('health_index', {}).get('trendability_daily')}. Prognosabilité non calculable (une seule unité, pas de défaillance confirmée). "
                               "Le HI est un écart statistique, sensible aux changements saisonniers/de charge."]))
    S.append(("Prévisions", [f"[PRÉDICTION] Base {pr.get('base_heure')} : HI courant {pr.get('HI_courant')}. " + ", ".join(f"+{h} h : {v:.1f}" for h, v in pr.get("previsions", {}).items()) +
                             ". Statistiques, pas une prévision de panne ni un RUL."] +
                            [f"Horizon {h} h : modèle retenu {r.get('modele_retenu')}, RMSE test {r['test_final_apres_reentrainement']['RMSE']:.2f}, R2 {r['test_final_apres_reentrainement']['R2']:.2f}, "
                             f"bat la persistance : {r.get('bat_la_persistance_test')}." for h, r in hp.items()]))
    S.append(("Explications SHAP", [f"Méthode : {expl.get('methode', 'n/d')}."] + [e["texte"] for e in expl.get("explications_top_evenements", [])[:3]]))
    S.append(("Métriques des modèles", [f"Isolation Forest (test, pseudo-labels de surveillance) : {json.dumps({k: m.get(k) for k in ('precision', 'recall', 'f1', 'roc_auc', 'pr_auc', 'taux_alertes_%')})}. "
                                        "Ces pseudo-labels dérivent des seuils (pas des pannes réelles). LSTM Autoencoder : " + str(exp.get("lstm_autoencoder", {}).get("statut", "n/d"))]))
    S.append(("Recommandations", recommendations(pf, facts)))
    S.append(("Conclusion", ["Cette synthèse repose exclusivement sur les données mesurées et les modèles entraînés ; les limites (absence de défaillance confirmée, dérive saisonnière, rupture de régime de vibration au 2022-11-08) "
                             "doivent être prises en compte avant toute décision de maintenance."]))
    if use_llm and assistant.provider():
        try:
            for i, (t, items) in enumerate(S):
                txt = [x for x in items if isinstance(x, str)]
                if txt and t in ("Résumé exécutif", "Conclusion"):
                    S[i] = (t, [assistant._llm("Reformule en français professionnel, sans rien ajouter ni inventer :\n" + "\n".join(txt))])
        except Exception:
            pass
    return S


def to_pdf(title, sections, fig_path, path):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    st = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm)
    el = [Spacer(1, 6 * cm), Paragraph("CENTRIFUGE AI", st["Title"]), Paragraph(_s(title), st["Heading1"]),
          Paragraph(_s(f"Centrifugeuse Sulzer CFG-42 - généré le {datetime.now():%Y-%m-%d %H:%M}"), st["Normal"]), PageBreak()]
    for t, items in sections:
        el.append(Paragraph(_s(t), st["Heading2"]))
        for it in items:
            if isinstance(it, tuple) and it[0] == "table":
                tb = Table([[_s(c) for c in r] for r in it[1]])
                tb.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#172438")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                                        ("GRID", (0, 0), (-1, -1), .4, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
                el += [tb, Spacer(1, 6)]
            else:
                el.append(Paragraph(_s(it), st["BodyText"]))
        if t == "État global" and fig_path:
            el.append(Image(fig_path, width=16 * cm, height=11.5 * cm))
    doc.build(el)
    return str(path)


def to_docx(title, sections, fig_path, path):
    from docx import Document
    from docx.shared import Cm
    d = Document()
    d.add_heading("CENTRIFUGE AI", 0)
    d.add_heading(title, 1)
    d.add_paragraph(f"Centrifugeuse Sulzer CFG-42 - généré le {datetime.now():%Y-%m-%d %H:%M}")
    d.add_page_break()
    for t, items in sections:
        d.add_heading(t, 2)
        for it in items:
            if isinstance(it, tuple) and it[0] == "table":
                tb = d.add_table(rows=len(it[1]), cols=len(it[1][0])); tb.style = "Light Grid Accent 1"
                for i, r in enumerate(it[1]):
                    for j, c in enumerate(r):
                        tb.cell(i, j).text = str(c)
            else:
                d.add_paragraph(str(it))
        if t == "État global" and fig_path:
            d.add_picture(fig_path, width=Cm(15))
    d.save(str(path))
    return str(path)


def generate(kind, scores, facts, exp, expl, start, end, out_dir=None, use_llm=False, fmt=("pdf", "docx")):
    out_dir = Path(out_dir or REPORTS)
    out_dir.mkdir(parents=True, exist_ok=True)
    pf = period_facts(scores, start, end)
    fig = make_figure(scores, start, end, out_dir / f"fig_{kind}.png")
    secs = build_sections(kind, pf, facts, exp, expl, use_llm)
    title = f"{KINDS[kind]} - {str(start)[:10]} au {str(end)[:10]}"
    stem = f"{kind}_{str(start)[:10]}_{str(end)[:10]}"
    res = {}
    if "pdf" in fmt:
        res["pdf"] = to_pdf(title, secs, fig, out_dir / f"{stem}.pdf")
    if "docx" in fmt:
        res["docx"] = to_docx(title, secs, fig, out_dir / f"{stem}.docx")
    return res
