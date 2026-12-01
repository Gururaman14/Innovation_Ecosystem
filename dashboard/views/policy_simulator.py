"""
R&D Policy Simulator view for the Innovation Ecosystem Intelligence dashboard.
Provides counterfactual scenario analysis across smart specialisation, broad-based
subsidies, and distal high-tech entry strategies under hypothetical R&D shocks.
"""

from typing import Optional
import streamlit as st
import pandas as pd
import plotly.express as px

from src.storage import is_data_repository_error, is_layer_a_excluded_error
from src.storage.filesystem import FileSystemDataRepository
from src.storage.interface import DataRepository
from src.decision_analytics.counterfactual_simulator import CounterfactualPolicySimulator
from dashboard.components import page_header, section_header, show_table, style_figure
from dashboard.styles import BLUE, GREEN
from src.utils.logger import get_logger

logger = get_logger("dashboard")


def render_policy_simulator(repository: Optional[DataRepository] = None):
    """Render the R&D Policy Simulator Counterfactual Exploration view."""
    page_header(
        "Scenario exploration",
        "What could different R&D strategies imply?",
        "Adjust a hypothetical R&D investment shock and compare three policy approaches. These are model-based counterfactual scenarios, not forecasts or guaranteed policy outcomes.",
    )

    try:
        sim = CounterfactualPolicySimulator(repository=repository)
    except FileNotFoundError as e:
        if is_layer_a_excluded_error(repository, e):
            logger.warning("R&D Policy Simulator unavailable on selected backend (Layer A excluded): %s", e)
            st.warning(
                "R&D Policy Simulator requires the Layer A gravity panel (`layer_a_gravity_panel`), "
                "which is intentionally excluded from the PostgreSQL mirror."
            )
            st.info(
                "No fallback to local filesystem was performed. "
                "Use the default `filesystem` backend (`INNOVATION_STORAGE_BACKEND=filesystem`) to run counterfactual simulations."
            )
        else:
            logger.error("R&D Policy Simulator initialization failed: %s", e, exc_info=True)
            st.error(f"R&D Policy Simulator could not be initialized: {e}")
            st.info("Please verify that Layer A panel data exists in 'data/processed/layer_a/'.")
        st.stop()
        return
    except Exception as e:
        if is_data_repository_error(e):
            logger.error("R&D Policy Simulator database error: %s", e)
            st.error(
                "R&D Policy Simulator failed to access the selected PostgreSQL backend. "
                "No fallback to local filesystem was performed."
            )
        else:
            logger.error("R&D Policy Simulator initialization failed: %s", e, exc_info=True)
            st.error(f"R&D Policy Simulator could not be initialized: {e}")
            st.info("Please verify that Layer A panel data exists in 'data/processed/layer_a/'.")
        st.stop()
        return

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
    repo = (
        repository
        if repository is not None
        else (
            sim.repo
            if hasattr(sim, "repo") and sim.repo is not None
            else FileSystemDataRepository()
        )
    )
    try:
        df_cm = repo.get_country_metadata()
        if "iso3" in df_cm.columns and "country" in df_cm.columns:
            country_names.update(dict(zip(df_cm["iso3"], df_cm["country"])))
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Country metadata unavailable from repository: %s; using default mapping", exc)
    except Exception as exc:
        if is_data_repository_error(exc):
            logger.error("Database error loading country metadata: %s", exc)
            st.error(
                "Failed to load country metadata from the selected PostgreSQL backend. "
                "No fallback to local filesystem was performed."
            )
            st.stop()
            return
        logger.error("Unexpected error loading country metadata: %s; using default mapping", exc, exc_info=True)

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
