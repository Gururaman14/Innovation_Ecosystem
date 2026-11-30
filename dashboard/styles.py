"""
Theme and custom CSS styling for the Innovation Ecosystem Intelligence dashboard.
Provides color constants and DOM style injection.
"""

import streamlit as st

BG = "#F6F5F1"
SURFACE = "#FFFFFF"
INK = "#252B2A"
MUTED = "#737B76"
LINE = "#E7E6DF"
GREEN = "#557568"
BLUE = "#71899A"
AMBER = "#B88A4A"


def get_custom_css() -> str:
    """Return the complete custom CSS styling template verbatim."""
    return f"""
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
    """


def apply_custom_styles() -> None:
    """Inject custom CSS theme into the Streamlit document."""
    st.markdown(get_custom_css(), unsafe_allow_html=True)
