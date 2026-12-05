"""Design system CENTRIFUGE AI (thème sombre industriel)."""
from datetime import datetime
import streamlit as st
from utils.config import THEME as T

STATUS_COL = {"ok": T["success"], "watch": T["warning"], "critical": T["critical"], "unknown": "#6B7280"}
STATUS_LAB = {"ok": "Normal", "watch": "Surveillance", "critical": "Critique", "unknown": "n/d"}

CSS = f"""<style>
.stApp {{background:{T['bg']};color:{T['text']}}}
section[data-testid="stSidebar"] {{background:{T['sidebar']}}}
.kpi {{background:{T['card']};border-radius:12px;padding:16px 18px;box-shadow:0 2px 8px rgba(0,0,0,.35);border-left:4px solid {T['primary']}}}
.kpi .l {{color:{T['muted']};font-size:.78rem;text-transform:uppercase;letter-spacing:.05em}}
.kpi .v {{font-size:1.9rem;font-weight:700;color:{T['text']}}}
.kpi .s {{color:{T['muted']};font-size:.8rem}}
.badge {{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.78rem;font-weight:600;color:#0B1220}}
.card {{background:{T['card']};border-radius:12px;padding:14px 18px;margin-bottom:10px}}
h1,h2,h3 {{color:{T['text']}}}
div[data-testid="stMetric"] {{background:{T['card']};padding:10px;border-radius:10px}}
</style>"""


def setup(title, icon="⚙️", status=None):
    st.set_page_config(page_title=f"CENTRIFUGE AI — {title}", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(f"### ⚙️ CENTRIFUGE AI\n<span style='color:{T['muted']}'>Industrial Intelligence · Predictive Maintenance</span>", unsafe_allow_html=True)
        st.markdown("---")
        if status:
            st.markdown(f"État général : {badge(STATUS_LAB[status], status)}", unsafe_allow_html=True)
        st.markdown(f"<span style='color:{T['success']}'>●</span> Données locales chargées", unsafe_allow_html=True)
        st.caption(datetime.now().strftime("%Y-%m-%d %H:%M"))
    st.title(f"{icon} {title}")


def badge(text, status="ok"):
    return f"<span class='badge' style='background:{STATUS_COL.get(status, T['primary'])}'>{text}</span>"


def kpi(col, label, value, sub="", color=None):
    c = color or T["primary"]
    col.markdown(f"<div class='kpi' style='border-left-color:{c}'><div class='l'>{label}</div><div class='v'>{value}</div><div class='s'>{sub}</div></div>",
                 unsafe_allow_html=True)
