import streamlit as st
from llm import assistant
from utils import ui
from utils.data_access import load_metrics, require_pipeline

ui.setup("AI Maintenance Assistant", "🤖")
require_pipeline()
facts, exp = load_metrics("facts.json"), load_metrics("experiments.json")
p = assistant.provider()
st.caption(f"Fournisseur LLM : **{p or 'aucun (mode règles)'}** — clés via variables d'environnement. L'assistant ne répond qu'à partir des résultats réels du projet.")
st.session_state.setdefault("chat", [])
for role, text in st.session_state["chat"]:
    st.chat_message(role).write(text)
sug = ["Quel est l'état actuel de la centrifugeuse ?", "Quelles sont les anomalies détectées ?", "Quel capteur est le plus préoccupant ?", "Quelles sont les prévisions des prochaines 24 heures ?", "Compare les modèles."]
cols = st.columns(len(sug))
clicked = next((q for c, q in zip(cols, sug) if c.button(q, use_container_width=True)), None)
q = st.chat_input("Posez votre question…") or clicked
if q:
    st.session_state["chat"].append(("user", q))
    st.chat_message("user").write(q)
    with st.spinner("…"):
        a = assistant.answer(q, facts, st.session_state["chat"], st.session_state.get("sim_context"), exp)
    st.session_state["chat"].append(("assistant", a))
    st.chat_message("assistant").write(a)
