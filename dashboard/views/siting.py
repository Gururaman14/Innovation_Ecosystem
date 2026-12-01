"""
Enterprise Siting view for the Innovation Ecosystem Intelligence dashboard.
Provides decision support for high-technology product expansion, risk profiling,
and SHAP driver ranking analysis.
"""

from typing import Optional
import streamlit as st
import pandas as pd
import plotly.express as px

from src.decision_analytics.siting_advisor import HighTechSitingAdvisor
from src.storage import is_data_repository_error, is_layer_a_excluded_error
from src.storage.interface import DataRepository
from dashboard.components import page_header, section_header, style_figure
from dashboard.styles import AMBER, BLUE, GREEN, INK, LINE, MUTED
from src.utils.logger import get_logger

logger = get_logger("dashboard")


def render_enterprise_siting(repository: Optional[DataRepository] = None):
    """Render the Enterprise Siting Decision Support view."""
    page_header(
        "Decision support",
        "Where might a high-technology opportunity exist?",
        "Explore a country–product combination using the project's capability, entry-probability and persistence-risk assessments. The output is a structured decision aid, not a guarantee of commercial success.",
    )

    try:
        advisor = HighTechSitingAdvisor(repository=repository)
    except FileNotFoundError as e:
        if is_layer_a_excluded_error(repository, e):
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
            st.info("Please verify that metadata and sector distribution files exist in 'data/' and 'results/'.")
        st.stop()
        return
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
        return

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
