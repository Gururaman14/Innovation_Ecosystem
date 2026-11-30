import streamlit as st

from src.utils.logger import get_logger
from dashboard.styles import apply_custom_styles
from dashboard.data_loader import load_cached_data
from dashboard.views.overview import render_overview
from dashboard.views.trajectories import render_trajectories
from dashboard.views.siting import render_enterprise_siting
from dashboard.views.policy_simulator import render_policy_simulator
from dashboard.views.decision_analytics import render_decision_analytics

logger = get_logger("dashboard")

st.set_page_config(
    page_title="Innovation Ecosystem Intelligence",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

try:
    if "app_initialized" not in st.session_state:
        st.session_state["app_initialized"] = True
        logger.info("Innovation Ecosystem Intelligence dashboard session initialized")
except Exception:
    pass

apply_custom_styles()


df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json = load_cached_data()


st.sidebar.markdown(
    """
    <div class="brand">Innovation Ecosystem<br>Intelligence</div>
    <div class="brand-note">A research platform for understanding technological capability and high-technology product entry</div>
    """,
    unsafe_allow_html=True,
)

nav = st.sidebar.radio(
    "EXPLORE THE RESEARCH",
    [
        "Overview",
        "Enterprise Siting",
        "R&D Policy Simulator",
        "Decision Analytics",
        "Innovation Trajectories",
    ],
    label_visibility="visible",
)

st.sidebar.markdown('<hr class="soft-rule">', unsafe_allow_html=True)

st.sidebar.markdown(
    """
    <div class="small-note">
    <b>Study coverage</b><br>
    18 economies · 2009–2024<br>
    324 reference products<br>
    24 high-technology products
    <br><br>
    <b>Methods</b><br>
    PPML · Firth logistic regression<br>
    Spatial validation · TreeSHAP<br>
    Dynamic Time Warping
    </div>
    """,
    unsafe_allow_html=True,
)


if nav == "Overview":

    render_overview()


elif nav == "Enterprise Siting":

    render_enterprise_siting()


elif nav == "R&D Policy Simulator":

    render_policy_simulator()


elif nav == "Decision Analytics":

    render_decision_analytics(df_preds, df_eval, df_audit, frozen_json)


elif nav == "Innovation Trajectories":

    render_trajectories(df_dist, df_dtw)


st.markdown(
    '<hr class="soft-rule">',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="small-note">Innovation Ecosystem Intelligence · Research analysis platform · Results should be interpreted in the context of the study design and its limitations.</div>',
    unsafe_allow_html=True,
)
