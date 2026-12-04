import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components import page_header, section_header, show_table, style_figure
from dashboard.data_loader import load_cached_policy_simulator
from dashboard.styles import AMBER, BLUE, GREEN
from src.storage import is_data_repository_error, is_layer_a_excluded_error
from src.storage.filesystem import FileSystemDataRepository
from src.utils.logger import get_logger

logger = get_logger("dashboard")


def render_policy_simulator(repository=None, research_repository=None, analytics_bundle=None):
    page_header(
        "Scenario exploration",
        "What could different R&D strategies imply?",
        "Adjust a hypothetical R&D investment shock and compare three policy approaches. These are model-based counterfactual scenarios, not forecasts or guaranteed policy outcomes.",
    )

    try:
        sim = load_cached_policy_simulator(_repository=repository, _research_repository=research_repository)
    except FileNotFoundError as e:
        if is_layer_a_excluded_error(repository, e) and research_repository is None:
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
            "ISR", "JPN", "KOR", "MEX", "MYS", "NLD", "POL", "SGP", "TUR", "USA",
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
    repo = repository if repository is not None else (sim.repo if hasattr(sim, "repo") and sim.repo is not None else FileSystemDataRepository())
    try:
        df_cm = repo.get_country_metadata() if hasattr(repo, "get_country_metadata") else research_repository.get_country_reference()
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

    policy_ctx = sim.get_policy_context_summary(analytics_bundle=analytics_bundle) if hasattr(sim, "get_policy_context_summary") else {"threshold_options": {"Baseline Entry Rate (4.93%)": 0.0493}}
    threshold_options = policy_ctx.get("threshold_options", {"Baseline Entry Rate (4.93%)": 0.0493})
    sectors = ["All Sectors"] + (sim.get_available_sectors() if hasattr(sim, "get_available_sectors") else [])

    default_index = available_countries.index("POL") if "POL" in available_countries else 0
    c1, c2 = st.columns([1, 1])
    country = c1.selectbox("Economy", available_countries, index=default_index, format_func=lambda x: f"{country_names.get(x, x)} ({x})")
    shock = c2.slider("Hypothetical increase in R&D expenditure (% of GDP)", min_value=0.10, max_value=2.00, value=0.50, step=0.10)

    c3, c4 = st.columns([1, 1])
    selected_sector = c3.selectbox("Sector scope", sectors, index=0)
    thresh_label = c4.selectbox("Operating entry threshold", list(threshold_options.keys()), index=0)
    operating_threshold = float(threshold_options[thresh_label])
    thresh_pct = operating_threshold * 100.0

    try:
        results = {
            "Smart specialisation": sim.simulate_rd_shock(country, delta_rd_pct_gdp=shock, strategy="smart_specialization", operating_threshold=operating_threshold, sector_filter=selected_sector),
            "Broad-based subsidies": sim.simulate_rd_shock(country, delta_rd_pct_gdp=shock, strategy="broad_brush", operating_threshold=operating_threshold, sector_filter=selected_sector),
            "Distal high-tech entry": sim.simulate_rd_shock(country, delta_rd_pct_gdp=shock, strategy="distal_leap", operating_threshold=operating_threshold, sector_filter=selected_sector),
        }
        logger.info("R&D counterfactual simulation executed successfully (country=%s, shock=+%.2f%% GDP, sector=%s)", country, shock, selected_sector)
    except Exception as e:
        logger.error("R&D counterfactual simulation failed for %s (shock=+%.2f%% GDP): %s", country, shock, e, exc_info=True)
        st.error(f"Counterfactual simulation failed for {country}: {e}")
        st.stop()
        return

    comp_df = pd.DataFrame(
        [
            {
                "Policy approach": name,
                "New entries": result.get("total_new_entries_induced", 0),
                "Expected persistent entries": result.get("expected_persistent_entries", 0.0),
                "Export gain ($M)": result.get("total_export_gain_m_usd", 0.0),
                "Policy cost ($M)": result.get("cost_of_rd_subsidy_m_usd", 0.0),
                "Portfolio ROI": result.get("portfolio_roi_ratio", 0.0),
            }
            for name, result in results.items()
        ]
    )

    df_smart = results.get("Smart specialisation", {}).get("details_dataframe")
    df_broad = results.get("Broad-based subsidies", {}).get("details_dataframe")
    n_adjacent = int((df_smart["capability_density"] >= 0.20).sum()) if df_smart is not None and "capability_density" in df_smart.columns else 0
    max_dens = float(df_smart["capability_density"].max()) if df_smart is not None and "capability_density" in df_smart.columns and not df_smart.empty else 0.0
    max_p_counter = float(df_broad["counterfactual_prob"].max()) if df_broad is not None and "counterfactual_prob" in df_broad.columns and not df_broad.empty else 0.0
    n_base_mastered = int((df_broad["baseline_prob"] >= operating_threshold).sum()) if df_broad is not None and "baseline_prob" in df_broad.columns else 0
    total_max_entries = max((r.get("total_new_entries_induced", 0) for r in results.values()), default=0)

    c_display = f"{country_names.get(country, country)} ({country})"
    if total_max_entries > 0:
        insight_html = (
            f'<div class="insight">Scenario: <b>{c_display}</b> · R&D shock: <b>+{shock:.2f} percentage points of GDP</b> · Threshold: <b>{thresh_pct:.2f}%</b>. '
            f'Under Smart Specialisation, <b>{results["Smart specialisation"]["total_new_entries_induced"]} adjacent products</b> cross the {thresh_pct:.2f}% threshold '
            f'({results["Smart specialisation"]["expected_persistent_entries"]:.1f} expected persistent entries). Compare the estimated portfolio implications below.</div>'
        )
    elif n_adjacent == 0:
        insight_html = (
            f'<div class="insight">Scenario: <b>{c_display}</b> · R&D shock: <b>+{shock:.2f} percentage points of GDP</b>. '
            f'Maximum capability density in the product space is <b>{max_dens:.3f} (&lt; 0.20)</b>. Under Smart Specialisation (Ω &ge; 0.20), zero candidate products qualify for targeted subsidies ($0.00 gain). '
            f'Under Broad-based and Distal subsidies, peak counterfactual probability reaches <b>{max_p_counter*100:.2f}%</b>, remaining below the {thresh_pct:.2f}% entry threshold.</div>'
        )
    elif n_base_mastered > 300:
        insight_html = (
            f'<div class="insight">Scenario: <b>{c_display}</b> · R&D shock: <b>+{shock:.2f} percentage points of GDP</b>. '
            f'Frontier benchmark: <b>{n_base_mastered} of {len(df_broad)} products</b> already exceed the {thresh_pct:.2f}% entry threshold at baseline. '
            f'Additional R&D affects continuous export volume ($M) — including negative interaction effects where density exceeds the PPML turning point (Ω &gt; 0.215) — rather than inducing initial product entries.</div>'
        )
    else:
        insight_html = (
            f'<div class="insight">Scenario: <b>{c_display}</b> · R&D shock: <b>+{shock:.2f} percentage points of GDP</b>. '
            f'Peak counterfactual entry probability reaches <b>{max_p_counter*100:.2f}%</b>, which does not cross the {thresh_pct:.2f}% operating threshold under this shock magnitude.</div>'
        )

    st.markdown(insight_html, unsafe_allow_html=True)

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
        color_discrete_map={"New entries": GREEN, "Expected persistent entries": BLUE},
        category_orders={"Outcome": ["New entries", "Expected persistent entries"]},
        labels={"Policy approach": "", "Estimated entries": "Estimated number of entries"},
        title=f"Entry response by policy approach ({c_display} · {thresh_pct:.2f}% threshold)",
    )
    fig.update_traces(texttemplate="%{y}", textposition="outside", cliponaxis=False)
    fig = style_figure(fig, 380)

    if max_entries == 0:
        if n_adjacent == 0:
            note_msg = (
                f"No candidate products cross the {thresh_pct:.2f}% entry threshold (Peak probability: {max_p_counter*100:.2f}%)<br>"
                f"For {country_names.get(country, country)}, all products have density < 0.20 (max: {max_dens:.3f}), so Smart Specialisation targets 0 products ($0.00 gain)."
            )
        elif n_base_mastered > 300:
            note_msg = (
                f"Frontier benchmark: {n_base_mastered}/{len(df_broad)} products already exceed the {thresh_pct:.2f}% threshold at baseline.<br>"
                "Incremental R&D affects continuous exports ($M) rather than inducing initial product entries."
            )
        else:
            note_msg = (
                f"No candidate products cross the {thresh_pct:.2f}% entry threshold under this shock.<br>"
                f"Peak counterfactual entry probability reached is {max_p_counter*100:.2f}% (Threshold: {thresh_pct:.2f}%)."
            )
        fig.add_annotation(text=note_msg, xref="paper", yref="paper", x=0.5, y=0.55, showarrow=False, font=dict(size=13, color="#46534C"), align="center", bgcolor="#F6F5F1", bordercolor="#D8DCD5", borderwidth=1, borderpad=12)

    fig.update_layout(
        legend=dict(title=dict(text="Outcome", font=dict(color="#26332D", size=13)), font=dict(color="#303936", size=13), itemclick=False, itemdoubleclick=False),
        yaxis=dict(range=[0, y_upper], rangemode="tozero", showgrid=True, gridcolor="#EAEAE5", linecolor="#D8DCD5", tickfont=dict(color="#303936", size=12), title_font=dict(color="#303936", size=13)),
    )
    st.plotly_chart(fig, width="stretch")

    section_header(
        "Estimated export effects ($M) and policy costs",
        "Continuous PPML export volume response alongside estimated fiscal R&D outlay. Negative export effects reflect diminishing/negative interaction returns in already dense products.",
    )
    econ_df = comp_df.melt(
        id_vars="Policy approach",
        value_vars=["Export gain ($M)", "Policy cost ($M)"],
        var_name="Financial metric",
        value_name="Million USD",
    )
    fig_econ = px.bar(
        econ_df,
        x="Policy approach",
        y="Million USD",
        color="Financial metric",
        barmode="group",
        color_discrete_map={"Export gain ($M)": GREEN, "Policy cost ($M)": AMBER},
        labels={"Policy approach": "", "Million USD": "USD (Millions)"},
    )
    fig_econ.update_traces(texttemplate="%{y:,.2f}", textposition="outside", cliponaxis=False)
    fig_econ = style_figure(fig_econ, 380)
    fig_econ.update_yaxes(zeroline=True, zerolinecolor="#46534C", zerolinewidth=1.5)
    st.plotly_chart(fig_econ, width="stretch")

    if policy_ctx.get("layer_b_n_obs") or policy_ctx.get("ppml_spec3"):
        with st.expander("Research pipeline context: Layer B, PPML parameters & frozen thresholds"):
            ppml3 = policy_ctx.get("ppml_spec3", {})
            ctx_parts = []
            if policy_ctx.get("layer_b_n_obs"):
                ctx_parts.append(f"Layer B estimation sample: {int(policy_ctx['layer_b_n_obs']):,} observations ({int(policy_ctx.get('layer_b_n_events', 0)):,} entries)")
            if ppml3:
                ctx_parts.append(f"PPML Spec 3 parameters: Density={ppml3['density_coef']:.4f}, R&D={ppml3['rd_coef']:.4f}, Interaction={ppml3['inter_coef']:.4f} (p={ppml3['inter_p']:.4f})")
            ctx_parts.append(f"Connected ML models: {policy_ctx.get('ml_models_count', 0)} · Frozen artifact present: {policy_ctx.get('frozen_sha256_present', False)}")
            st.write(" · ".join(ctx_parts))

    if max_entries == 0:
        st.caption(
            f"Econometric context: Under this hypothetical shock, no candidate products crossed the {thresh_pct:.2f}% entry threshold. "
            "For frontier economies, baseline entry probabilities already exceed the threshold across most products; for emerging economies with lower baseline capabilities, a larger shock or complementary relatedness investments are needed."
        )

    st.markdown(
        '<div class="small-note">Interpretation: the simulator translates an assumed R&D shock into model-based scenario outputs. It does not establish that the same outcomes would occur if a government implemented the policy.</div>',
        unsafe_allow_html=True,
    )
