"""Assistant de maintenance : LLM (Gemini/OpenAI) alimenté UNIQUEMENT par des faits structurés réels ; repli par règles sans clé."""
import json
import os
from llm import gemini_client, openai_client
from utils.config import ALARMS

SYSTEM = ("Tu es l'assistant de maintenance de CENTRIFUGE AI (centrifugeuse Sulzer CFG-42, Arab Potash Company). "
          "Réponds en français, uniquement à partir des FAITS JSON fournis. N'invente jamais de mesure, de panne, de performance ou de cause mécanique. "
          "Si une information est absente des faits, dis-le. Distingue explicitement : [OBSERVATION] (mesures réelles), [PRÉDICTION] (modèles statistiques, "
          "jamais une certitude de panne ni un RUL) et [SIMULATION] (scénarios numériques). Les seuils DCS sont des références, pas des preuves de défaillance.")


def provider():
    p = os.environ.get("LLM_PROVIDER", "").lower()
    if p == "gemini" and gemini_client.available():
        return "gemini"
    if p == "openai" and openai_client.available():
        return "openai"
    if gemini_client.available():
        return "gemini"
    if openai_client.available():
        return "openai"
    return None


def _llm(prompt, system=SYSTEM):
    p = provider()
    return (gemini_client if p == "gemini" else openai_client).generate(prompt, system)


def rule_based(question: str, facts: dict, exp: dict = None) -> str:
    q = question.lower()
    exp = exp or {}
    v = facts.get("dernieres_valeurs", {})
    m = facts.get("derniere_mesure_en_marche", {})
    if any(k in q for k in ("prévision", "prevision", "24", "futur", "prochaine")):
        pr = facts.get("prevision", {})
        return (f"[PRÉDICTION] Dernier HI utilisé : {pr.get('HI_courant', float('nan')):.1f} (heure {pr.get('base_heure')}). Prévisions du HI : "
                + ", ".join(f"+{h} h : {x:.1f}" for h, x in pr.get("previsions", {}).items())
                + ". Attention : ces prévisions sont statistiques ; les modèles ML ne battent pas toujours la persistance (voir page Model Performance). Ce n'est pas une prévision de panne.")
    if "anomal" in q:
        return (f"[OBSERVATION] {facts.get('n_evenements_anomalies')} événements d'anomalie détectés par l'Isolation Forest sur le jeu de données. "
                "Principaux événements : " + "; ".join(f"{e.get('debut')} (durée {e.get('duree_min')} min, capteur dominant {e.get('capteur_dominant')})" for e in facts.get("top_evenements", [])[:3]) + ".")
    if "hi" in q or "santé" in q or "sante" in q or "état" in q or "etat" in q:
        return (f"[OBSERVATION] Dernière mesure en marche ({m.get('date')}) : HI = {m.get('HI')}. Dernières valeurs : "
                + ", ".join(f"{k} = {x:.1f}" for k, x in v.items()) + ". Le HI mesure un écart statistique au comportement de référence, pas une santé mécanique certaine.")
    if "capteur" in q or "préoccup" in q:
        ratios = {k: v[k] / ALARMS[k] for k in v}
        k = max(ratios, key=ratios.get)
        return f"[OBSERVATION] Capteur le plus proche de son seuil d'alarme DCS sur les dernières valeurs : {k} ({v[k]:.1f} pour un seuil de {ALARMS[k]:g})."
    if "modèle" in q or "modele" in q or "compar" in q or "métrique" in q:
        mt = facts.get("metriques", {})
        return "[OBSERVATION sur le jeu de test] Métriques disponibles : " + json.dumps(mt, ensure_ascii=False)[:900]
    return ("Je peux répondre sur l'état actuel, les anomalies, le HI, un capteur préoccupant, les prévisions à 24 h, la comparaison des modèles et les simulations. "
            "(Mode sans LLM : définissez GEMINI_API_KEY ou OPENAI_API_KEY pour des réponses rédigées.)")


def answer(question: str, facts: dict, history=None, extra: dict = None, exp: dict = None) -> str:
    if provider() is None:
        return rule_based(question, facts, exp)
    ctx = {"faits": facts, "contexte_supplementaire": extra or {}}
    hist = "\n".join(f"{r}: {t}" for r, t in (history or [])[-6:])
    prompt = f"FAITS JSON:\n{json.dumps(ctx, ensure_ascii=False)[:14000]}\n\nHistorique:\n{hist}\n\nQuestion: {question}"
    try:
        return _llm(prompt)
    except Exception as e:  # réseau/clé invalide : repli explicite
        return f"(LLM indisponible : {type(e).__name__}) " + rule_based(question, facts, exp)
