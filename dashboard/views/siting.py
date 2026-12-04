import re

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components import page_header, section_header, style_figure
from dashboard.data_loader import load_cached_siting_advisor
from dashboard.styles import AMBER, BLUE, GREEN, INK, LINE, MUTED
from src.storage import is_data_repository_error, is_layer_a_excluded_error
from src.utils.logger import get_logger

logger = get_logger("dashboard")


def _extract_weight_value(weight_label):
    if weight_label is None:
        return 0.0
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(weight_label))
    return float(m.group(1)) if m else 0.0

def _fmt_metric(val, fmt_str="{:.2f}", scale=1.0, suffix=""):
    if val is None or pd.isna(val):
        return "N/A"
    return f"{fmt_str.format(float(val) * scale)}{suffix}"

def _init_siting_advisor(repository, research_repository, year):
    try:
        return load_cached_siting_advisor(_repository=repository, _research_repository=research_repository, year=year)
    except FileNotFoundError as e:
        if is_layer_a_excluded_error(repository, e) and research_repository is None:
            logger.warning("Enterprise Siting unavailable on selected backend (Layer A excluded): %s", e)
            st.warning(
                "Enterprise Siting requires the Layer A gravity panel (`layer_a_gravity_panel`), "
                "which is intentionally excluded from the PostgreSQL mirror."
            )
            st.info(
                "No fallback to local filesystem was performed. "
                "Use the default `filesystem` backend (`INNOVATION_STORAGE_BACKEND=filesystem`) to access Enterprise Siting."
            )
        else:
            logger.error("Enterprise Siting Advisor initialization failed: %s", e, exc_info=True)
            st.error(f"Enterprise Siting Advisor could not be initialized: {e}")
            st.info("Please verify that Layer A gravity panel, metadata and sector distribution files exist.")
        st.stop()
        return None
    except Exception as e:
        if is_data_repository_error(e):
            logger.error("Enterprise Siting Advisor database error: %s", e)
            st.error(
                "Enterprise Siting Advisor failed to access the selected PostgreSQL backend. "
                "No fallback to local filesystem was performed."
            )
        else:
            logger.error("Enterprise Siting Advisor initialization failed: %s", e, exc_info=True)
            st.error(f"Enterprise Siting Advisor could not be initialized: {e}")
            st.info("Please verify that metadata and sector distribution files exist in 'data/' and 'results/'.")
        st.stop()
        return None

def render_enterprise_siting(repository=None, research_repository=None):
    page_header(
        "Decision support",
        "Where might a high-technology opportunity exist?",
        "Explore a country–product combination using the project's capability, entry-probability and persistence-risk assessments. The output is a structured decision aid, not a guarantee of commercial success.",
    )

    advisor = _init_siting_advisor(repository, research_repository, year=2024)
    if advisor is None:
        return

    f1, f2, f3 = st.columns([0.8, 1.3, 1.1])
    year_choices = list(range(2024, 2010, -1))
    selected_year = f1.selectbox("Panel year", year_choices, index=0)
    if int(selected_year) != int(getattr(advisor, "year", 2024)):
        advisor = _init_siting_advisor(repository, research_repository, year=int(selected_year))
        if advisor is None:
            return

    sectors = ["All Sectors"] + (advisor.get_available_sectors() if hasattr(advisor, "get_available_sectors") else [])
    selected_sector = f2.selectbox("Sector filter", sectors, index=0)
    risk_profile = f3.selectbox("Risk appetite", ["Conservative", "Balanced", "Aggressive"], index=1)

    c1, c2 = st.columns([1, 1.8])
    countries = sorted(advisor.country_macro.keys()) if hasattr(advisor, "country_macro") and advisor.country_macro else []
    if not countries:
        logger.warning("No economy data available for Enterprise Siting Advisor")
        st.error("No economy data is available.")
        st.stop()
        return

    default_country_index = countries.index("FRA") if "FRA" in countries else 0
    selected_country = c1.selectbox("Target economy", countries, index=default_country_index)

    if hasattr(advisor, "get_products_for_sector"):
        products = advisor.get_products_for_sector(selected_sector)
    else:
        products = list(advisor.prod_names.keys()) if hasattr(advisor, "prod_names") and advisor.prod_names else ["8542", "8479", "3004", "8802", "9018", "8517"]

    if not products:
        logger.warning("No high-technology products available for Enterprise Siting Advisor (sector=%s)", selected_sector)
        st.error("No high-technology products are available for the selected filters.")
        st.stop()
        return

    product_labels = [f"{p} — {advisor.prod_names.get(p, 'High-technology product')[:55]}" for p in products]
    selected_idx = c2.selectbox("Product to assess", range(len(products)), format_func=lambda i: product_labels[i])
    selected_product = products[selected_idx]

    try:
        result = advisor.evaluate_entry_opportunity(selected_country, selected_product, risk_appetite=risk_profile.lower())
        logger.info(
            "Enterprise Siting evaluation successful (year=%s, country=%s, product=%s, risk=%s, tier=%s, action=%s)",
            selected_year,
            selected_country,
            selected_product,
            risk_profile,
            result.get("strategic_tier"),
            result.get("action_code"),
        )
    except Exception as e:
        logger.error("Enterprise Siting evaluation failed (country=%s, product=%s, risk=%s): %s", selected_country, selected_product, risk_profile, e, exc_info=True)
        st.error(f"Failed to assess entry opportunity for {selected_country} / {selected_product}: {e}")
        st.stop()
        return

    st.markdown('<hr class="soft-rule">', unsafe_allow_html=True)
    section_header("Assessment", f"{selected_country} · Product {selected_product} · Year {selected_year}")

    tier = result["strategic_tier"]
    tier_text = str(tier).replace("_", " ").title()

    st.markdown(
        f"""
        <div style="background:#FFFFFF;border:1px solid {LINE};border-radius:10px;padding:1.15rem 1.3rem">
            <div class="layer-number">STRATEGIC ASSESSMENT</div>
            <div style="font-family:'Playfair Display',Georgia,serif;font-size:1.65rem;color:{INK};margin-bottom:.3rem">{tier_text}</div>
            <div style="color:{MUTED};font-size:.84rem">Suggested action: <b>{result['action_code']}</b> · Sector: <b>{result.get('sector', 'N/A')}</b> · Archetype: <b>{result.get('cluster_archetype', 'N/A')}</b></div>
            <div style="color:{INK};font-size:.92rem;line-height:1.65;margin-top:.85rem">{result['actionable_recommendation']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    metric_cols = st.columns(4)
    values = [
        ("Capability density", _fmt_metric(result.get("capability_density"), "{:.4f}")),
        ("Estimated entry probability", _fmt_metric(result.get("calibrated_entry_probability"), "{:.2f}", scale=100.0, suffix="%")),
        ("One-year reversion risk", _fmt_metric(result.get("one_year_reversion_hazard_pct"), "{:.1f}", suffix="%")),
        ("Sector entry mobility", _fmt_metric(result.get("sector_entry_mobility_pct"), "{:.2f}", suffix="%")),
    ]
    for col, (label, value) in zip(metric_cols, values):
        with col:
            col.metric(label, value)

    st.caption(
        f"Decision threshold applied: {result['decision_threshold_applied']*100:.2f}% · "
        f"National R&D intensity: {_fmt_metric(result.get('national_rd_intensity_pct'), '{:.2f}', suffix='% of GDP')} · "
        "Probability and risk estimates are model-based assessments."
    )

    section_header(
        "What is influencing this assessment?",
        "The SHAP ranking shows which model inputs contributed most to this individual assessment.",
    )

    shap_ranking = result.get("shap_driver_ranking", [])
    shap_data = pd.DataFrame(shap_ranking)

    if not shap_data.empty and "weight" in shap_data.columns and "factor" in shap_data.columns:
        shap_data["weight_numeric"] = shap_data["weight"].map(_extract_weight_value)
        fig = px.bar(
            shap_data.sort_values("weight_numeric"),
            x="weight_numeric",
            y="factor",
            text="weight",
            orientation="h",
            color="direction" if "direction" in shap_data.columns else None,
            color_discrete_sequence=[GREEN, BLUE, AMBER],
            labels={"weight_numeric": "Mean |SHAP| contribution", "factor": "Model factor", "direction": "Direction"},
            title=f"SHAP driver ranking ({selected_country} · Product {selected_product})",
        )
        fig.update_traces(textposition="outside", cliponaxis=False)
        st.plotly_chart(style_figure(fig, 360), width="stretch")
    else:
        logger.warning("SHAP driver ranking unavailable or empty for %s / %s", selected_country, selected_product)
        st.info("No SHAP driver ranking available for this assessment.")
