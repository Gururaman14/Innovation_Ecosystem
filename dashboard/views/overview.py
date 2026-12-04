import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components import page_header, section_header, show_table, stat_card, style_figure
from dashboard.styles import AMBER, BLUE, GREEN, LINE


def render_overview(repository=None, analytics_bundle=None, research_repository=None):
    page_header(
        "Research overview",
        "Understanding how economies build technological capability",
        "This platform brings together trade structure, high-technology product entry, predictive modelling and innovation trajectories. It is designed to help explore where capabilities exist, how they develop and what the evidence can—and cannot—tell us.",
    )

    st.markdown(
        '<div class="insight">The central question is not simply which economies export high-technology products. It is how existing capabilities, research investment and technological relatedness shape the possibility of entering new products—and whether those entries persist.</div>',
        unsafe_allow_html=True,
    )

    tables = (analytics_bundle or {}).get("tables", {})
    cap_summary = (analytics_bundle or {}).get("capability_summary", {})
    layer_b_summary = (analytics_bundle or {}).get("layer_b_summary", {})

    ppml_df = tables.get("ppml_estimation_results")
    dtw_clusters = tables.get("dtw_run_clusters")

    trade_obs_val = "79,704"
    if isinstance(ppml_df, pd.DataFrame) and not ppml_df.empty and "n_obs" in ppml_df.columns:
        trade_obs_val = f"{int(pd.to_numeric(ppml_df['n_obs'], errors='coerce').max()):,}"

    entry_obs_val = f"{int(layer_b_summary['n_obs']):,}" if layer_b_summary.get("n_obs") else "4,147"
    entry_events_note = (
        f"{int(layer_b_summary['n_events']):,} observed entry events"
        if layer_b_summary.get("n_events") is not None
        else "166 observed entry events"
    )
    entry_rate_val = (
        f"{float(layer_b_summary['entry_rate_pct']):.3f}%"
        if layer_b_summary.get("entry_rate_pct") is not None
        else "4.003%"
    )
    cluster_count_val = (
        str(int(dtw_clusters["cluster_id"].nunique()))
        if isinstance(dtw_clusters, pd.DataFrame) and not dtw_clusters.empty and "cluster_id" in dtw_clusters.columns
        else "3"
    )

    metric_cols = st.columns(4)
    metrics = [
        ("Trade observations", trade_obs_val, "PPML estimation sample"),
        ("Entry observations", entry_obs_val, entry_events_note),
        ("Observed entry rate", entry_rate_val, "Rare-event outcome"),
        ("Trajectory groups", cluster_count_val, "DTW-based country clusters"),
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

    cap_df = cap_summary.get("country_year_summary")
    sec_df = layer_b_summary.get("sector_summary")
    firth_hyp = tables.get("firth_hypothesis_results")
    firth_params = tables.get("firth_parameter_estimates")

    if isinstance(cap_df, pd.DataFrame) and not cap_df.empty:
        section_header(
            "Ecosystem capability, RCA and export performance",
            "Explore active technological capabilities (RCA >= 1) and merchandise vs high-tech exports across study economies.",
        )
        all_countries = sorted(cap_df["country"].dropna().astype(str).unique().tolist())
        all_years = sorted(cap_df["year"].dropna().astype(int).unique().tolist())
        f1, f2 = st.columns([1.4, 1])
        defaults = [c for c in ("DEU", "KOR", "MYS", "POL", "USA") if c in all_countries] or all_countries[:4]
        selected_countries = f1.multiselect("Economies to compare", all_countries, default=defaults)
        selected_year = f2.selectbox("Snapshot year for sector & RCA view", list(reversed(all_years)), index=0)

        plot_df = cap_df[cap_df["country"].isin(selected_countries)] if selected_countries else cap_df
        c_left, c_right = st.columns(2, gap="large")
        with c_left:
            fig_cap = px.line(
                plot_df,
                x="year",
                y="target_active_capabilities",
                color="country",
                markers=True,
                color_discrete_sequence=[GREEN, BLUE, AMBER, "#7A4E48", "#6C7D47"],
                labels={"year": "Year", "target_active_capabilities": "Active high-tech products (RCA >= 1)", "country": "Economy"},
                title="High-technology capability breadth over time",
            )
            st.plotly_chart(style_figure(fig_cap, 360), width="stretch")

        with c_right:
            snap_df = plot_df[plot_df["year"] == int(selected_year)].copy()
            fig_exp = px.bar(
                snap_df.sort_values("total_exports_billion_usd", ascending=False),
                x="country",
                y="target_exports_billion_usd",
                color="mean_rca",
                color_continuous_scale=["#EAE7DC", GREEN],
                labels={"country": "Economy", "target_exports_billion_usd": "High-tech exports ($B)", "mean_rca": "Mean RCA"},
                title=f"High-technology export volume & mean RCA ({selected_year})",
            )
            st.plotly_chart(style_figure(fig_exp, 360), width="stretch")

    if isinstance(sec_df, pd.DataFrame) and not sec_df.empty:
        section_header(
            "LOCO capability density and entry mobility by sector",
            "Sector-level observation counts, mean capability density and observed entry frequency from Layer B.",
        )
        sec_cols = [c for c in ("sector", "n_obs", "n_events", "entry_rate_pct", "mean_density") if c in sec_df.columns]
        show_table(sec_df[sec_cols].rename(columns={"sector": "Sector", "n_obs": "At-risk observations", "n_events": "Entry events", "entry_rate_pct": "Entry rate (%)", "mean_density": "Mean LOCO density"}))

    if (isinstance(ppml_df, pd.DataFrame) and not ppml_df.empty) or (isinstance(firth_hyp, pd.DataFrame) and not firth_hyp.empty):
        section_header(
            "Econometric estimation evidence (PPML and Firth logit)",
            "Exact regression coefficients, fixed-effects progression and hypothesis tests persisted from the research pipeline.",
        )
        tab_ppml, tab_firth = st.tabs(["PPML Trade Value Specifications", "Firth Logit & Hypothesis Matrix"])
        with tab_ppml:
            if isinstance(ppml_df, pd.DataFrame) and not ppml_df.empty:
                coef_melt = ppml_df.melt(
                    id_vars=["specification"],
                    value_vars=["density_coef", "rd_coef", "inter_coef"],
                    var_name="Term",
                    value_name="Coefficient",
                )
                coef_melt["Term"] = coef_melt["Term"].map({"density_coef": "Density", "rd_coef": "R&D Intensity", "inter_coef": "Density x R&D"})
                fig_ppml = px.bar(
                    coef_melt,
                    x="specification",
                    y="Coefficient",
                    color="Term",
                    barmode="group",
                    color_discrete_sequence=[GREEN, BLUE, AMBER],
                    title="PPML coefficient progression across fixed-effects specifications",
                )
                fig_ppml.update_yaxes(zeroline=True, zerolinecolor="#46534C", zerolinewidth=1.2)
                st.plotly_chart(style_figure(fig_ppml, 360), width="stretch")
                show_cols = [c for c in ("model_id", "specification", "fixed_effects", "n_obs", "deviance_reduction_pct", "density_coef", "rd_coef", "inter_coef", "inter_p") if c in ppml_df.columns]
                show_table(ppml_df[show_cols])
            else:
                st.info("PPML estimation table not available in the selected repository.")
        with tab_firth:
            if isinstance(firth_hyp, pd.DataFrame) and not firth_hyp.empty:
                show_table(firth_hyp)
            if isinstance(firth_params, pd.DataFrame) and not firth_params.empty:
                show_table(firth_params)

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
