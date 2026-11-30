import json
import streamlit as st
import pandas as pd
import plotly.express as px

from config import (
    METADATA_DIR,
    RESULTS_DIR,
    SECTOR_DISTRIBUTION,
    DTW_DISTANCE_MATRIX,
    DTW_ASSIGNMENTS,
    B7_TEST_PREDICTIONS,
)
from src.decision_analytics.siting_advisor import HighTechSitingAdvisor
from src.decision_analytics.counterfactual_simulator import CounterfactualPolicySimulator
from src.utils.logger import get_logger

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

BG = "#F6F5F1"
SURFACE = "#FFFFFF"
INK = "#252B2A"
MUTED = "#737B76"
LINE = "#E7E6DF"
GREEN = "#557568"
BLUE = "#71899A"
AMBER = "#B88A4A"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@500;600&display=swap');

    :root {{
        --page: {BG};
        --surface: {SURFACE};
        --ink: {INK};
        --muted: {MUTED};
        --line: {LINE};
        --green: {GREEN};
    }}

    html, body, [class*="css"] {{
        font-family: 'DM Sans', sans-serif;
        color: var(--ink);
    }}

    .stApp {{
        background: var(--page);
    }}

    [data-testid="stHeader"] {{
        background: rgba(246,245,241,0.95);
    }}

    [data-testid="stSidebar"] {{
        background: #F0F0E9;
        border-right: 1px solid var(--line);
    }}

    [data-testid="stSidebar"] > div:first-child {{
        padding-top: 2rem;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {{
        color: #46534C !important;
        font-weight: 600 !important;
        font-size: .72rem !important;
        letter-spacing: .08em;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {{
        color: #37433D !important;
        opacity: 1 !important;
        padding: .55rem .7rem !important;
        border-radius: 6px;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label p {{
        color: #37433D !important;
        font-size: .9rem !important;
        font-weight: 500 !important;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {{
        background: #E3E9E3 !important;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {{
        background: #E1EAE3 !important;
    }}

    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {{
        color: #355B4B !important;
        font-weight: 700 !important;
    }}

    [data-testid="stSidebar"] .small-note {{
        color: #56635C !important;
    }}

    .brand {{
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.35rem;
        line-height: 1.2;
        color: var(--ink);
        margin-bottom: .35rem;
    }}

    .brand-note {{
        font-size: .76rem;
        line-height: 1.5;
        color: var(--muted);
        margin-bottom: 1.8rem;
    }}

    .eyebrow {{
        color: var(--green);
        text-transform: uppercase;
        letter-spacing: .13em;
        font-size: .68rem;
        font-weight: 700;
        margin-bottom: .65rem;
    }}

    .hero-title {{
        font-family: 'Playfair Display', Georgia, serif;
        color: var(--ink);
        font-size: clamp(2rem, 3.4vw, 3.1rem);
        line-height: 1.12;
        font-weight: 500;
        margin: 0 0 .7rem 0;
    }}

    .hero-copy {{
        color: #46534C !important;
        font-size: 1rem;
        line-height: 1.7;
        max-width: 850px;
        margin-bottom: 1.5rem;
    }}

    .section-title {{
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.55rem;
        font-weight: 500;
        color: var(--ink);
        margin: 1.1rem 0 .25rem 0;
    }}

    .section-copy {{
        color: #46534C !important;
        line-height: 1.65;
        font-size: .91rem;
        margin-bottom: 1rem;
    }}

    .soft-rule {{
        border: 0;
        border-top: 1px solid var(--line);
        margin: 1.5rem 0;
    }}

    .stat-card {{
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 1.05rem 1.15rem;
        min-height: 112px;
    }}

    .stat-label {{
        color: #46534C !important;
        font-size: .77rem;
        margin-bottom: .55rem;
    }}

    .stat-value {{
        color: #26332D !important;
        font-size: 1.75rem;
        font-weight: 600;
        letter-spacing: -.04em;
    }}

    .stat-note {{
        color: #64736A !important;
        font-size: .72rem;
        margin-top: .4rem;
    }}

    .insight {{
        background: #EEF2EE;
        border-left: 3px solid {GREEN};
        border-radius: 0 8px 8px 0;
        padding: .9rem 1.05rem;
        color: #35483F !important;
        font-size: .88rem;
        line-height: 1.6;
        margin: .7rem 0 1rem 0;
    }}

    .layer-number {{
        color: {GREEN};
        font-size: .72rem;
        letter-spacing: .12em;
        font-weight: 700;
        margin-bottom: .35rem;
    }}

    .layer-heading {{
        font-weight: 700;
        color: #26332D !important;
        font-size: 1rem;
        margin-bottom: .4rem;
    }}

    .layer-copy {{
        color: #46534C !important;
        font-size: .86rem;
        line-height: 1.65;
    }}

    div[data-testid="stMetric"] {{
        background: #FFFFFF !important;
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: .9rem 1rem;
    }}

    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p {{
        color: #46534C !important;
    }}

    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] div {{
        color: #26332D !important;
        font-weight: 600;
    }}

    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li,
    .stCaption,
    .stText,
    .stAlert,
    .stSelectbox label,
    .stSlider label,
    .stMultiSelect label,
    [data-testid="stCaptionContainer"] p {{
        color: #37433D !important;
    }}

    .small-note {{
        color: #46534C !important;
        font-size: .76rem;
        line-height: 1.55;
    }}



    .stButton button,
    .stDownloadButton button {{
        border-radius: 7px;
    }}

    [data-testid="stDataFrame"] {{
        background: #FFFFFF !important;
        border: 1px solid #E7E6DF !important;
        border-radius: 8px;
        overflow: hidden;
    }}

    [data-testid="stDataFrame"] [role="columnheader"] {{
        background: #EDF0EA !important;
        color: #35443B !important;
    }}

    [data-testid="stDataFrame"] [role="gridcell"] {{
        background: #FFFFFF !important;
        color: #303936 !important;
    }}

    [data-testid="stPlotlyChart"] {{
        background: transparent !important;
    }}

    [data-testid="stMetric"] {{
        background: #FFFFFF !important;
        color: #26332D !important;
    }}

    [data-testid="stMetric"] *,
    [data-testid="stMetricLabel"] *,
    [data-testid="stMetricValue"] *,
    [data-testid="stMetricDelta"] * {{
        color: #26332D !important;
        opacity: 1 !important;
    }}

    [data-testid="stMetricLabel"] {{
        color: #46534C !important;
    }}

    [data-testid="stMetricValue"] {{
        color: #26332D !important;
    }}

    [data-testid="stSelectbox"] label,
    [data-testid="stSlider"] label,
    [data-testid="stMultiSelect"] label,
    [data-testid="stNumberInput"] label,
    [data-testid="stTextInput"] label {{
        color: #303936 !important;
    }}


    [data-testid="stSelectbox"] [data-baseweb="select"] {{
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        border-radius: 8px !important;
    }}

    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div > div > div {{
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        border-color: #D8DCD5 !important;
        box-shadow: none !important;
    }}

    [data-testid="stSelectbox"] [data-baseweb="select"] *,
    [data-testid="stSelectbox"] [data-baseweb="select"] input,
    [data-testid="stSelectbox"] [data-baseweb="select"] [role="combobox"] {{
        color: #26332D !important;
        -webkit-text-fill-color: #26332D !important;
        opacity: 1 !important;
    }}

    [data-testid="stSelectbox"] [data-baseweb="select"] svg,
    [data-testid="stSelectbox"] [data-baseweb="select"] path {{
        fill: #52675B !important;
        color: #52675B !important;
        opacity: 1 !important;
    }}

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"],
    [role="option"] {{
        background: #FFFFFF !important;
        color: #26332D !important;
    }}

    [data-testid="stExpander"] {{
        background: #FFFFFF !important;
        border: 1px solid #D8DCD5 !important;
        border-radius: 8px !important;
    }}

    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary *,
    [data-testid="stExpander"] svg {{
        color: #303936 !important;
        fill: #303936 !important;
        opacity: 1 !important;
    }}

    [data-testid="stExpander"] summary:hover {{
        color: #26332D !important;
    }}

    [data-testid="stCaptionContainer"] *,
    .stCaption *,
    [data-testid="stMarkdownContainer"] p {{
        color: #46534C !important;
    }}

    [data-testid="stSlider"] *,
    [data-testid="stSlider"] label,
    [data-testid="stSlider"] [data-testid="stMarkdownContainer"] {{
        color: #303936 !important;
    }}

    [data-testid="stDataFrame"] {{
        display: none !important;
    }}

    .research-table-wrap {{
        width: 100%;
        overflow-x: auto;
        background: #FFFFFF;
        border: 1px solid #E2E3DC;
        border-radius: 9px;
        margin: .35rem 0 1rem 0;
    }}

    table.research-table {{
        width: 100%;
        border-collapse: collapse;
        background: #FFFFFF;
        color: #303936;
        font-family: 'DM Sans', sans-serif;
        font-size: .84rem;
    }}

    table.research-table thead th {{
        background: #EAEFE9;
        color: #26332D !important;
        font-weight: 700;
        text-align: left;
        padding: 12px 13px;
        border-bottom: 1px solid #D8DED6;
        white-space: nowrap;
    }}

    table.research-table tbody td {{
        background: #FFFFFF;
        color: #303936 !important;
        padding: 11px 13px;
        border-bottom: 1px solid #ECEDE8;
        white-space: nowrap;
    }}

    table.research-table tbody tr:nth-child(even) td {{
        background: #F8F9F6;
    }}

    table.research-table tbody tr:last-child td {{
        border-bottom: 0;
    }}

    table.research-table tbody tr:hover td {{
        background: #EFF3EE;
    }}

    .stAlert *,
    [data-testid="stAlert"] * {{
        color: #303936 !important;
    }}


    [data-testid="stSelectbox"] label,
    [data-testid="stSelectbox"] label p {{
        color: #26332D !important;
        opacity: 1 !important;
    }}

    [data-testid="stSelectbox"] [data-baseweb="select"] {{
        background: #FFFFFF !important;
        border-radius: 8px !important;
    }}

    [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        border: 1px solid #D8DCD5 !important;
        border-radius: 8px !important;
        box-shadow: none !important;
    }}

    [data-testid="stSelectbox"] [data-baseweb="select"] div,
    [data-testid="stSelectbox"] [data-baseweb="select"] span,
    [data-testid="stSelectbox"] [data-baseweb="select"] input {{
        color: #26332D !important;
        -webkit-text-fill-color: #26332D !important;
        opacity: 1 !important;
    }}

    [data-testid="stSelectbox"] [data-baseweb="select"] svg {{
        color: #52675B !important;
        fill: #52675B !important;
    }}

    [data-baseweb="popover"] {{
        background: #FFFFFF !important;
        border: 1px solid #D8DCD5 !important;
    }}

    [data-baseweb="popover"] *,
    [data-baseweb="menu"] *,
    [role="listbox"] *,
    [role="option"] {{
        color: #26332D !important;
        opacity: 1 !important;
    }}

    [role="option"] {{
        background: #FFFFFF !important;
    }}

    [role="option"]:hover,
    [aria-selected="true"] {{
        background: #EAF0EA !important;
        color: #26332D !important;
    }}

    [data-testid="stSlider"] label,
    [data-testid="stSlider"] label p,
    [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p {{
        color: #26332D !important;
        opacity: 1 !important;
    }}

 
  [data-testid="stIconMaterial"] {{
    color: #000000 !important;
    -webkit-text-fill-color: #000000 !important;
    opacity: 1 !important;
}}

    footer {{visibility: hidden;}}
    #MainMenu {{visibility: hidden;}}
    </style>
    """,
    unsafe_allow_html=True,
)

def page_header(kicker, title, description):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hero-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="hero-copy">{description}</div>', unsafe_allow_html=True)


def section_header(title, description=None):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if description:
        st.markdown(f'<div class="section-copy">{description}</div>', unsafe_allow_html=True)


def stat_card(label, value, note=""):
    note_html = f'<div class="stat-note">{note}</div>' if note else ""
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_figure(fig, height=390):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=BG,
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="DM Sans, sans-serif",
            color="#303936",
            size=13,
        ),
        title=dict(
            font=dict(
                family="DM Sans, sans-serif",
                size=18,
                color="#26332D",
            ),
            x=0.02,
            xanchor="left",
        ),
        margin=dict(l=65, r=35, t=65, b=55),
        height=height,
        legend=dict(
            bgcolor="rgba(255,255,255,0)",
            borderwidth=0,
            font=dict(
                family="DM Sans, sans-serif",
                color="#303936",
                size=13,
            ),
            title=dict(font=dict(color="#26332D", size=13)),
            itemclick=False,
            itemdoubleclick=False,
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            linecolor="#D8DCD5",
            tickfont=dict(color="#303936", size=12),
            title_font=dict(color="#303936", size=13),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="#EAEAE5",
            zeroline=False,
            linecolor="#D8DCD5",
            tickfont=dict(color="#303936", size=12),
            title_font=dict(color="#303936", size=13),
        ),
    )

    fig.update_annotations(font=dict(color="#303936"))

    fig.update_coloraxes(
        colorbar=dict(
            tickfont=dict(color="#303936"),
            title_font=dict(color="#303936"),
        )
    )

    return fig


def show_table(dataframe):
    if dataframe is None or dataframe.empty:
        st.info("No records are available to display.")
        return
    html = dataframe.to_html(
        index=False,
        escape=True,
        border=0,
        classes="research-table",
        na_rep="—",
    )
    st.markdown(
        f'<div class="research-table-wrap">{html}</div>',
        unsafe_allow_html=True,
    )


@st.cache_data
def load_cached_data():
    """
    Safely load analytical artifacts and datasets required for the dashboard.
    Returns None for individual datasets that are missing or fail to parse,
    preventing full application crashes.
    """
    logger.info("Loading cached analytical datasets and model artifacts")

    df_sectors = None
    if SECTOR_DISTRIBUTION.exists():
        try:
            df_sectors = pd.read_csv(SECTOR_DISTRIBUTION)
        except Exception as exc:
            logger.error("Failed to read sector distribution from %s: %s", SECTOR_DISTRIBUTION, exc, exc_info=True)
            df_sectors = None
    else:
        logger.warning("Sector distribution file not found at %s", SECTOR_DISTRIBUTION)

    df_dist = None
    if DTW_DISTANCE_MATRIX.exists():
        try:
            df_dist = pd.read_csv(DTW_DISTANCE_MATRIX, index_col=0)
        except Exception as exc:
            logger.error("Failed to read DTW distance matrix from %s: %s", DTW_DISTANCE_MATRIX, exc, exc_info=True)
            df_dist = None
    else:
        logger.warning("DTW distance matrix not found at %s", DTW_DISTANCE_MATRIX)

    df_dtw = None
    if DTW_ASSIGNMENTS.exists():
        try:
            df_dtw = pd.read_csv(DTW_ASSIGNMENTS)
        except Exception as exc:
            logger.error("Failed to read DTW assignments from %s: %s", DTW_ASSIGNMENTS, exc, exc_info=True)
            df_dtw = None
    else:
        logger.warning("DTW assignments file not found at %s", DTW_ASSIGNMENTS)

    test_file = RESULTS_DIR / "machine_learning" / "test_predictions_untouched.csv"
    preds_target = test_file if test_file.exists() else B7_TEST_PREDICTIONS
    df_preds = None
    if preds_target.exists():
        try:
            df_preds = pd.read_csv(preds_target)
        except Exception as exc:
            logger.error("Failed to read predictions from %s: %s", preds_target, exc, exc_info=True)
            df_preds = None
    else:
        logger.warning("Predictions dataset not found at %s", preds_target)

    eval_file = RESULTS_DIR / "decision_analytics" / "test_evaluation_frozen_thresholds.csv"
    audit_file = RESULTS_DIR / "decision_analytics" / "threshold_leakage_audit_comparison.csv"
    artifact_file = RESULTS_DIR.parent / "artifacts" / "threshold_selection.json"

    df_eval = None
    if eval_file.exists():
        try:
            df_eval = pd.read_csv(eval_file)
        except Exception as exc:
            logger.error("Failed to read frozen evaluation results from %s: %s", eval_file, exc, exc_info=True)
            df_eval = None
    else:
        logger.warning("Frozen evaluation results not found at %s", eval_file)

    df_audit = None
    if audit_file.exists():
        try:
            df_audit = pd.read_csv(audit_file)
        except Exception as exc:
            logger.error("Failed to read threshold audit comparison from %s: %s", audit_file, exc, exc_info=True)
            df_audit = None
    else:
        logger.warning("Threshold audit comparison file not found at %s", audit_file)

    frozen = None
    if artifact_file.exists():
        try:
            with open(artifact_file, encoding="utf-8") as f:
                frozen = json.load(f)
        except Exception as exc:
            logger.error("Failed to parse threshold selection JSON from %s: %s", artifact_file, exc, exc_info=True)
            frozen = None
    else:
        logger.warning("Threshold selection JSON not found at %s", artifact_file)

    logger.info(
        "Cached artifact loading complete (sectors=%s, dist=%s, dtw=%s, preds=%s, eval=%s, audit=%s, frozen=%s)",
        df_sectors is not None,
        df_dist is not None,
        df_dtw is not None,
        df_preds is not None,
        df_eval is not None,
        df_audit is not None,
        frozen is not None,
    )

    return df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen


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

    page_header(
        "Research overview",
        "Understanding how economies build technological capability",
        "This platform brings together trade structure, high-technology product entry, predictive modelling and innovation trajectories. It is designed to help explore where capabilities exist, how they develop and what the evidence can—and cannot—tell us.",
    )

    st.markdown(
        '<div class="insight">The central question is not simply which economies export high-technology products. It is how existing capabilities, research investment and technological relatedness shape the possibility of entering new products—and whether those entries persist.</div>',
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(4)

    metrics = [
        ("Trade observations", "79,704", "PPML estimation sample"),
        ("Entry observations", "4,147", "166 observed entry events"),
        ("Observed entry rate", "4.003%", "Rare-event outcome"),
        ("Trajectory groups", "3", "DTW-based country clusters"),
    ]

    for col, (label, value, note) in zip(metric_cols, metrics):
        with col:
            stat_card(label, value, note)

    section_header(
        "Four ways of looking at innovation",
        "Each analytical layer answers a different part of the research question.",
    )

    layer_cols = st.columns(2, gap="large")

    layers = [
        (
            "01 / TRADE STRUCTURE",
            "How is production distributed?",
            "The PPML analysis examines export values across economies and products, accounting for persistent differences between trading relationships.",
        ),
        (
            "02 / PRODUCT ENTRY",
            "What makes a new product attainable?",
            "The entry models examine whether technological relatedness and national R&D are associated with the emergence of new high-technology specialisations.",
        ),
        (
            "03 / PREDICTIVE EVIDENCE",
            "How well does the evidence generalise?",
            "Chronological holdout and leave-one-country-out validation assess predictive performance across time and across economies.",
        ),
        (
            "04 / DEVELOPMENT PATHS",
            "Do economies follow similar trajectories?",
            "Dynamic Time Warping compares changes in capability density, R&D intensity and high-technology export breadth over time.",
        ),
    ]

    for i, layer in enumerate(layers):
        with layer_cols[i % 2]:
            st.markdown(
                f"""
                <div style="background:#FFFFFF;border:1px solid {LINE};border-radius:10px;padding:1.2rem 1.25rem;margin-bottom:1rem;min-height:178px">
                    <div class="layer-number">{layer[0]}</div>
                    <div class="layer-heading">{layer[1]}</div>
                    <div class="layer-copy">{layer[2]}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    section_header("What the current evidence suggests")

    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.markdown(
            """
            **Related capabilities matter.** Product entry is studied in relation to the capabilities an economy already possesses.

            **Prediction is not explanation.** The best-performing predictive model is not automatically evidence of a causal mechanism.

            **Country pathways differ.** The trajectory analysis groups economies by the shape of their development over time, rather than by income or export size alone.
            """
        )

    with right:
        st.markdown(
            """
            <div style="background:#F0F0E9;border-radius:10px;padding:1.2rem 1.3rem">
                <div class="layer-number">A NOTE ON INTERPRETATION</div>
                <div class="layer-heading">Evidence before certainty</div>
                <div class="layer-copy">The results are observational. Statistical associations, model predictions and simulated policy scenarios should be interpreted separately. A non-significant interaction is not proof that an effect does not exist.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )



elif nav == "Enterprise Siting":

    page_header(
        "Decision support",
        "Where might a high-technology opportunity exist?",
        "Explore a country–product combination using the project's capability, entry-probability and persistence-risk assessments. The output is a structured decision aid, not a guarantee of commercial success.",
    )

    try:
        advisor = HighTechSitingAdvisor()
    except Exception as e:
        logger.error("Enterprise Siting Advisor initialization failed: %s", e, exc_info=True)
        st.error(f"Enterprise Siting Advisor could not be initialized: {e}")
        st.info("Please verify that metadata and sector distribution files exist in 'data/' and 'results/'.")
        st.stop()

    c1, c2, c3 = st.columns([1, 1.6, 1])

    countries = sorted(advisor.country_macro.keys()) if hasattr(advisor, "country_macro") and advisor.country_macro else []

    if not countries:
        logger.warning("No economy data available for Enterprise Siting Advisor")
        st.error("No economy data is available.")
        st.stop()

    default_country_index = (
        countries.index("FRA") if "FRA" in countries else 0
    )

    selected_country = c1.selectbox(
        "Target economy",
        countries,
        index=default_country_index,
    )

    products = (
        list(advisor.prod_names.keys())
        if hasattr(advisor, "prod_names") and advisor.prod_names
        else ["8542", "8479", "3004", "8802", "9018", "8517"]
    )

    if not products:
        logger.warning("No high-technology products available for Enterprise Siting Advisor")
        st.error("No high-technology products are available.")
        st.stop()

    product_labels = [
        f"{p} — {advisor.prod_names.get(p, 'High-technology product')[:55]}"
        for p in products
    ]

    selected_idx = c2.selectbox(
        "Product to assess",
        range(len(products)),
        format_func=lambda i: product_labels[i],
    )

    selected_product = products[selected_idx]

    risk_profile = c3.selectbox(
        "Risk appetite",
        ["Conservative", "Balanced", "Aggressive"],
        index=1,
    )

    try:
        result = advisor.evaluate_entry_opportunity(
            selected_country,
            selected_product,
            risk_appetite=risk_profile.lower(),
        )
        logger.info(
            "Enterprise Siting evaluation successful (country=%s, product=%s, risk=%s, tier=%s, action=%s)",
            selected_country,
            selected_product,
            risk_profile,
            result.get("strategic_tier"),
            result.get("action_code"),
        )
    except Exception as e:
        logger.error(
            "Enterprise Siting evaluation failed (country=%s, product=%s, risk=%s): %s",
            selected_country,
            selected_product,
            risk_profile,
            e,
            exc_info=True,
        )
        st.error(f"Failed to assess entry opportunity for {selected_country} / {selected_product}: {e}")
        st.stop()

    st.markdown('<hr class="soft-rule">', unsafe_allow_html=True)

    section_header(
        "Assessment",
        f"{selected_country} · Product {selected_product}",
    )

    tier = result["strategic_tier"]
    tier_text = str(tier).replace("_", " ").title()

    st.markdown(
        f"""
        <div style="background:#FFFFFF;border:1px solid {LINE};border-radius:10px;padding:1.15rem 1.3rem">
            <div class="layer-number">STRATEGIC ASSESSMENT</div>
            <div style="font-family:'Playfair Display',Georgia,serif;font-size:1.65rem;color:{INK};margin-bottom:.3rem">{tier_text}</div>
            <div style="color:{MUTED};font-size:.84rem">Suggested action: <b>{result['action_code']}</b></div>
            <div style="color:{INK};font-size:.92rem;line-height:1.65;margin-top:.85rem">{result['actionable_recommendation']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    metric_cols = st.columns(4)

    values = [
        ("Capability density", f"{result['capability_density']:.4f}"),
        ("Estimated entry probability", f"{result['calibrated_entry_probability']*100:.2f}%"),
        ("One-year reversion risk", f"{result['one_year_reversion_hazard_pct']:.1f}%"),
        ("Sector entry mobility", f"{result['sector_entry_mobility_pct']:.2f}%"),
    ]

    for col, (label, value) in zip(metric_cols, values):
        with col:
            st.metric(label, value)

    st.caption(
        f"Decision threshold applied: {result['decision_threshold_applied']*100:.2f}% · "
        "Probability and risk estimates are model-based assessments."
    )

    section_header(
        "What is influencing this assessment?",
        "The SHAP ranking shows which model inputs contributed most to this individual assessment.",
    )

    shap_ranking = result.get("shap_driver_ranking", [])
    shap_data = pd.DataFrame(shap_ranking)

    if not shap_data.empty and "weight" in shap_data.columns and "factor" in shap_data.columns:
        fig = px.bar(
            shap_data.sort_values("weight"),
            x="weight",
            y="factor",
            orientation="h",
            color="direction" if "direction" in shap_data.columns else None,
            color_discrete_sequence=[GREEN, BLUE, AMBER],
            labels={
                "weight": "SHAP contribution",
                "factor": "Model factor",
                "direction": "Direction",
            },
        )

        st.plotly_chart(
            style_figure(fig, 360),
            use_container_width=True,
        )
    else:
        logger.warning("SHAP driver ranking unavailable or empty for %s / %s", selected_country, selected_product)
        st.info("No SHAP driver ranking available for this assessment.")


elif nav == "R&D Policy Simulator":

    page_header(
        "Scenario exploration",
        "What could different R&D strategies imply?",
        "Adjust a hypothetical R&D investment shock and compare three policy approaches. These are model-based counterfactual scenarios, not forecasts or guaranteed policy outcomes.",
    )

    try:
        sim = CounterfactualPolicySimulator()
    except Exception as e:
        logger.error("R&D Policy Simulator initialization failed: %s", e, exc_info=True)
        st.error(f"R&D Policy Simulator could not be initialized: {e}")
        st.info("Please verify that Layer A panel data exists in 'data/processed/layer_a/'.")
        st.stop()

    available_countries = (
        sim.get_available_countries()
        if hasattr(sim, "get_available_countries")
        else sorted(sim.df_2024["country"].dropna().unique().tolist())
    )
    if not available_countries:
        available_countries = [
            "BRA", "CHN", "CZE", "DEU", "FRA", "GBR", "IND", "IRL",
            "ISR", "JPN", "KOR", "MEX", "MYS", "NLD", "POL", "SGP", "TUR", "USA"
        ]

    country_file = METADATA_DIR / "country_list.csv"
    country_names = {
        "BRA": "Brazil",
        "CHN": "China",
        "CZE": "Czechia",
        "DEU": "Germany",
        "FRA": "France",
        "GBR": "United Kingdom",
        "IND": "India",
        "IRL": "Ireland",
        "ISR": "Israel",
        "JPN": "Japan",
        "KOR": "South Korea",
        "MEX": "Mexico",
        "MYS": "Malaysia",
        "NLD": "Netherlands",
        "POL": "Poland",
        "SGP": "Singapore",
        "TUR": "Türkiye",
        "USA": "United States",
    }
    if country_file.exists():
        try:
            df_cm = pd.read_csv(country_file)
            country_names.update(dict(zip(df_cm["iso3"], df_cm["country"])))
        except Exception:
            pass

    default_index = (
        available_countries.index("POL")
        if "POL" in available_countries
        else 0
    )

    c1, c2 = st.columns([1, 1])

    country = c1.selectbox(
        "Economy",
        available_countries,
        index=default_index,
        format_func=lambda x: f"{country_names.get(x, x)} ({x})",
    )

    shock = c2.slider(
        "Hypothetical increase in R&D expenditure (% of GDP)",
        min_value=0.10,
        max_value=2.00,
        value=0.50,
        step=0.10,
    )

    try:
        results = {
            "Smart specialisation": sim.simulate_rd_shock(
                country,
                delta_rd_pct_gdp=shock,
                strategy="smart_specialization",
            ),
            "Broad-based subsidies": sim.simulate_rd_shock(
                country,
                delta_rd_pct_gdp=shock,
                strategy="broad_brush",
            ),
            "Distal high-tech entry": sim.simulate_rd_shock(
                country,
                delta_rd_pct_gdp=shock,
                strategy="distal_leap",
            ),
        }
        logger.info(
            "R&D counterfactual simulation executed successfully (country=%s, shock=+%.2f%% GDP)",
            country,
            shock,
        )
    except Exception as e:
        logger.error(
            "R&D counterfactual simulation failed for %s (shock=+%.2f%% GDP): %s",
            country,
            shock,
            e,
            exc_info=True,
        )
        st.error(f"Counterfactual simulation failed for {country}: {e}")
        st.stop()

    comp_df = pd.DataFrame(
        [
            {
                "Policy approach": name,
                "New entries": result.get("total_new_entries_induced", 0),
                "Expected persistent entries": result.get("expected_persistent_entries", 0.0),
                "Export gain ($M)": result.get("total_export_gain_m_usd", 0.0),
                "Policy cost ($M)": result.get("cost_of_rd_subsidy_m_usd", 0.0),
            }
            for name, result in results.items()
        ]
    )

    df_smart = results.get("Smart specialisation", {}).get("details_dataframe")
    df_broad = results.get("Broad-based subsidies", {}).get("details_dataframe")

    n_adjacent = int((df_smart["capability_density"] >= 0.20).sum()) if df_smart is not None and "capability_density" in df_smart.columns else 0
    max_dens = float(df_smart["capability_density"].max()) if df_smart is not None and "capability_density" in df_smart.columns and not df_smart.empty else 0.0
    max_p_counter = float(df_broad["counterfactual_prob"].max()) if df_broad is not None and "counterfactual_prob" in df_broad.columns and not df_broad.empty else 0.0
    n_base_mastered = int((df_broad["baseline_prob"] >= 0.0493).sum()) if df_broad is not None and "baseline_prob" in df_broad.columns else 0

    total_max_entries = max(
        (r.get("total_new_entries_induced", 0) for r in results.values()),
        default=0,
    )

    c_display = f"{country_names.get(country, country)} ({country})"
    if total_max_entries > 0:
        insight_html = (
            f'<div class="insight">Scenario: <b>{c_display}</b> · R&D shock: <b>+{shock:.2f} percentage points of GDP</b>. '
            f'Under Smart Specialisation, <b>{results["Smart specialisation"]["total_new_entries_induced"]} adjacent products</b> cross the 4.93% threshold '
            f'({results["Smart specialisation"]["expected_persistent_entries"]:.1f} expected persistent entries). Compare the estimated portfolio implications below.</div>'
        )
    elif n_adjacent == 0:
        insight_html = (
            f'<div class="insight">Scenario: <b>{c_display}</b> · R&D shock: <b>+{shock:.2f} percentage points of GDP</b>. '
            f'Maximum capability density in the product space is <b>{max_dens:.3f} (< 0.20)</b>. Under Smart Specialisation (Ω ≥ 0.20), zero candidate products qualify for targeted subsidies ($0.00 gain). '
            f'Under Broad-based and Distal subsidies, peak counterfactual probability reaches <b>{max_p_counter*100:.2f}%</b>, remaining below the 4.93% entry threshold.</div>'
        )
    elif n_base_mastered > 300:
        insight_html = (
            f'<div class="insight">Scenario: <b>{c_display}</b> · R&D shock: <b>+{shock:.2f} percentage points of GDP</b>. '
            f'Frontier benchmark: <b>{n_base_mastered} of 324 products</b> already exceed the 4.93% entry threshold at baseline (p_base ≥ 4.93%). '
            f'Additional R&D expands continuous export volume ($M) rather than inducing initial product entries.</div>'
        )
    else:
        insight_html = (
            f'<div class="insight">Scenario: <b>{c_display}</b> · R&D shock: <b>+{shock:.2f} percentage points of GDP</b>. '
            f'Peak counterfactual entry probability reaches <b>{max_p_counter*100:.2f}%</b>, which does not cross the 4.93% operating threshold under this shock magnitude.</div>'
        )

    st.markdown(
        insight_html,
        unsafe_allow_html=True,
    )

    section_header("Scenario comparison")

    show_table(comp_df)

    chart_df = comp_df.melt(
        id_vars="Policy approach",
        value_vars=["New entries", "Expected persistent entries"],
        var_name="Outcome",
        value_name="Estimated entries",
    )

    max_entries = float(chart_df["Estimated entries"].max())
    y_upper = max(5.0, max_entries * 1.15) if max_entries > 0 else 5.0

    fig = px.bar(
        chart_df,
        x="Policy approach",
        y="Estimated entries",
        color="Outcome",
        barmode="group",
        color_discrete_map={
            "New entries": GREEN,
            "Expected persistent entries": BLUE,
        },
        category_orders={
            "Outcome": ["New entries", "Expected persistent entries"]
        },
        labels={
            "Policy approach": "",
            "Estimated entries": "Estimated number of entries",
        },
    )

    fig.update_traces(
        texttemplate="%{y}",
        textposition="outside",
        cliponaxis=False,
    )

    fig = style_figure(fig, 390)

    if max_entries == 0:
        if n_adjacent == 0:
            note_msg = (
                f"No candidate products cross the 4.93% entry threshold (Peak probability: {max_p_counter*100:.2f}%)<br>"
                f"For {country_names.get(country, country)}, all products have density < 0.20 (max: {max_dens:.3f}), so Smart Specialisation targets 0 products ($0.00 gain)."
            )
        elif n_base_mastered > 300:
            note_msg = (
                f"Frontier benchmark: {n_base_mastered}/324 products already exceed the 4.93% threshold at baseline.<br>"
                f"Incremental R&D expands continuous exports ($M) rather than inducing initial product entries."
            )
        else:
            note_msg = (
                f"No candidate products cross the 4.93% entry threshold under this shock.<br>"
                f"Peak counterfactual entry probability reached is {max_p_counter*100:.2f}% (Threshold: 4.93%)."
            )

        fig.add_annotation(
            text=note_msg,
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.55,
            showarrow=False,
            font=dict(size=13, color="#46534C"),
            align="center",
            bgcolor="#F6F5F1",
            bordercolor="#D8DCD5",
            borderwidth=1,
            borderpad=12,
        )

    fig.update_layout(
        legend=dict(
            title=dict(
                text="Outcome",
                font=dict(color="#26332D", size=13),
            ),
            font=dict(color="#303936", size=13),
            itemclick=False,
            itemdoubleclick=False,
        ),
        yaxis=dict(
            range=[0, y_upper],
            rangemode="tozero",
            showgrid=True,
            gridcolor="#EAEAE5",
            linecolor="#D8DCD5",
            tickfont=dict(color="#303936", size=12),
            title_font=dict(color="#303936", size=13),
        ),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    if max_entries == 0:
        st.caption(
            "Econometric context: Under this hypothetical shock, no candidate products crossed the 4.93% entry threshold. "
            "For frontier economies, baseline entry probabilities already exceed 4.93% across most products; for emerging economies with lower baseline capabilities, a larger shock or complementary relatedness investments are needed to cross the threshold."
        )

    st.markdown(
        '<div class="small-note">Interpretation: the simulator translates an assumed R&D shock into model-based scenario outputs. It does not establish that the same outcomes would occur if a government implemented the policy.</div>',
        unsafe_allow_html=True,
    )


elif nav == "Decision Analytics":

    page_header(
        "Model evaluation",
        "How should a rare entry event be identified?",
        "High-technology product entry is uncommon in the estimation sample. This section separates official out-of-sample evaluation from exploratory threshold choices, so that model performance is not confused with a user's preferred decision rule.",
    )

    fingerprint = (
        frozen_json.get("artifact_metadata", {}).get("validation_data_sha256", "Not available")
        if isinstance(frozen_json, dict)
        else "Not available"
    )

    st.markdown(
        f"""
        <div class="insight">
        <b>Evaluation safeguard.</b> Decision thresholds are selected using training-period out-of-fold predictions and then held fixed for the 2019–2024 test period. This avoids selecting a threshold by looking at the test outcomes.
        <div class="small-note" style="margin-top:.5rem">Validation data fingerprint: {fingerprint}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_header(
        "Official holdout performance",
        "Results below refer to the untouched 2019–2024 holdout sample, evaluated using thresholds selected before test evaluation.",
    )

    if df_eval is not None:

        columns = [
            "Model",
            "Test_ROC_AUC",
            "Test_PR_AUC",
            "Frozen_F1_Threshold",
            "Test_Precision_at_F1",
            "Test_Recall_at_F1",
            "Test_F1_Score",
            "Test_TP_at_F1",
            "Test_FP_at_F1",
            "Frozen_F2_Threshold",
            "Test_Precision_at_F2",
            "Test_Recall_at_F2",
            "Test_F2_Score",
            "Test_TP_at_F2",
            "Test_FP_at_F2",
        ]

        available_columns = [
            c for c in columns if c in df_eval.columns
        ]

        show_table(df_eval[available_columns])

    elif frozen_json is not None:

        st.json(frozen_json.get("selected_thresholds", {}))

    else:

        st.warning(
            "The official frozen-threshold evaluation file was not found."
        )

    with st.expander(
        "Methodological audit: test-tuned versus frozen thresholds"
    ):

        st.markdown(
            "This comparison documents the effect of selecting a threshold on the test set versus selecting it from training out-of-fold predictions. The frozen approach is the appropriate result to report as the official holdout evaluation."
        )

        if df_audit is not None:
            show_table(df_audit)
        else:
            st.info(
                "The threshold audit comparison file was not found."
            )

    st.markdown('<hr class="soft-rule">', unsafe_allow_html=True)

    section_header(
        "Explore a decision threshold",
        "Change the operating threshold to see how the balance between missed entries and false alarms changes. This is an exploratory simulation and does not replace the official frozen evaluation.",
    )

    model_options = {
        "Elastic Net logistic model (B6)": "pred_prob_b6_elasticnet",
        "Firth penalised logistic model (B4)": "pred_prob_b4_firth",
        "Macro logistic model (B2)": "pred_prob_b2_macro",
        "XGBoost model (B7)": "pred_prob_b7_xgboost",
    }

    col_left, col_right = st.columns([1, 1.8], gap="large")

    with col_left:

        selected_model = st.selectbox(
            "Model",
            list(model_options.keys()),
        )

        selected_col = model_options[selected_model]

        defaults = {
            "B6": 0.1213,
            "B4": 0.0803,
            "B2": 0.0774,
            "B7": 0.1330,
        }

        model_code = selected_model.split("(")[-1].replace(")", "")
        default_tau = defaults.get(model_code, 0.1213)

        tau = st.slider(
            "Operating threshold",
            min_value=0.01,
            max_value=0.35,
            value=default_tau,
            step=0.005,
        )

        cost_ratio = st.slider(
            "Penalty for a missed entry relative to a false alarm",
            min_value=1.0,
            max_value=20.0,
            value=10.0,
            step=1.0,
        )

    if df_preds is None or df_preds.empty:
        logger.error("Decision analytics: prediction dataset (df_preds) is missing or unreadable")
        st.error(
            "Holdout prediction dataset is missing or unreadable."
        )

    elif selected_col not in df_preds.columns:
        logger.warning("Decision analytics: prediction column '%s' not found in dataset", selected_col)
        st.error(
            f"Prediction column not found: {selected_col}"
        )

    elif "actual_entry" not in df_preds.columns:
        logger.error("Decision analytics: ground-truth column 'actual_entry' not found in dataset")
        st.error(
            "Ground-truth column 'actual_entry' not found in prediction dataset."
        )

    else:

        y_true = df_preds["actual_entry"].values
        y_prob = df_preds[selected_col].values
        y_pred = (y_prob >= tau).astype(int)

        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        f2 = (
            5 * precision * recall / (4 * precision + recall)
            if 4 * precision + recall else 0
        )

        total_cost = fp + cost_ratio * fn

        specificity = (
            tn / (tn + fp)
            if tn + fp else 0
        )

        with col_right:

            result_cols = st.columns(4)

            result_cols[0].metric(
                "Precision",
                f"{precision*100:.1f}%",
            )

            result_cols[1].metric(
                "Recall",
                f"{recall*100:.1f}%",
            )

            result_cols[2].metric(
                "F1 score",
                f"{f1:.3f}",
            )

            result_cols[3].metric(
                "Specificity",
                f"{specificity*100:.1f}%",
            )

            matrix = pd.DataFrame(
                [[tn, fp], [fn, tp]],
                index=[
                    "Observed: no entry",
                    "Observed: entry",
                ],
                columns=[
                    "Predicted: no entry",
                    "Predicted: entry",
                ],
            )

            fig = px.imshow(
                matrix,
                text_auto=True,
                color_continuous_scale=[
                    "#F2F1EB",
                    "#C8D8CF",
                    GREEN,
                ],
                labels={
                    "x": "Model assessment",
                    "y": "Observed outcome",
                    "color": "Count",
                },
                aspect="auto",
            )

            fig.update_layout(
                title="Predictions compared with observed outcomes"
            )

            st.plotly_chart(
                style_figure(fig, 340),
                use_container_width=True,
            )

        st.caption(
            f"Threshold: {tau:.3f} · F2 score: {f2:.3f} · "
            f"Asymmetric cost units: {total_cost:,.0f} · "
            f"True positives: {tp} · False positives: {fp} · "
            f"False negatives: {fn} · True negatives: {tn}"
        )


elif nav == "Innovation Trajectories":

    page_header(
        "Country development pathways",
        "Economies do not all follow the same innovation path",
        "Dynamic Time Warping compares the shape of each economy's 2009–2024 trajectory across capability density, R&D intensity and high-technology export breadth. Similarity here refers to trajectory patterns, not identical economic conditions.",
    )

    section_header(
        "How similar are the observed trajectories?",
        "The heatmap presents pairwise DTW distances. Lower values indicate more similar multivariate trajectories.",
    )

    if df_dist is not None and not df_dist.empty:

        fig = px.imshow(
            df_dist.values,
            x=df_dist.columns,
            y=df_dist.index,
            color_continuous_scale=[
                "#F3F1E9",
                "#B7C9BE",
                GREEN,
            ],
            labels={
                "x": "Economy",
                "y": "Economy",
                "color": "DTW distance",
            },
            aspect="auto",
        )

        fig.update_layout(
            title="Pairwise trajectory dissimilarity"
        )

        st.plotly_chart(
            style_figure(fig, 570),
            use_container_width=True,
        )

    else:
        logger.warning("Innovation trajectories: trajectory distance matrix (df_dist) is missing or unreadable")
        st.warning(
            "Trajectory distance matrix dataset is missing or unreadable."
        )

    section_header(
        "Three trajectory groups",
        "The table shows the assigned cluster and the indicators used to describe each economy's position in 2024.",
    )

    if df_dtw is not None and not df_dtw.empty:

        display_cols = [
            "Country",
            "Cluster_ID",
            "Cluster_Archetype",
            "Mean_Density_2024",
            "RD_Expenditure_2024",
            "Active_HighTech_Products_2024",
        ]

        available_cols = [
            c for c in display_cols if c in df_dtw.columns
        ]

        if available_cols:
            show_table(
                df_dtw[available_cols].sort_values(
                    "Cluster_ID"
                    if "Cluster_ID" in available_cols
                    else available_cols[0]
                )
            )

        if (
            "Cluster_Archetype" in df_dtw.columns
            and "Cluster_ID" in df_dtw.columns
        ):

            summary = (
                df_dtw.groupby(
                    ["Cluster_ID", "Cluster_Archetype"],
                    dropna=False,
                )
                .agg(
                    Economies=("Country", "count"),
                    Mean_density_2024=("Mean_Density_2024", "mean"),
                    Mean_RD_2024=("RD_Expenditure_2024", "mean"),
                )
                .reset_index()
            )

            section_header("A closer look at each group")

            show_table(summary)

    else:
        logger.warning("Innovation trajectories: trajectory cluster assignment dataset (df_dtw) is missing or unreadable")
        st.warning(
            "Trajectory cluster assignment dataset is missing or unreadable."
        )

    st.markdown(
        '<div class="small-note">Cluster labels are descriptive summaries of the observed groups. They should not be interpreted as rankings of national innovation performance.</div>',
        unsafe_allow_html=True,
    )


st.markdown(
    '<hr class="soft-rule">',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="small-note">Innovation Ecosystem Intelligence · Research analysis platform · Results should be interpreted in the context of the study design and its limitations.</div>',
    unsafe_allow_html=True,
)
