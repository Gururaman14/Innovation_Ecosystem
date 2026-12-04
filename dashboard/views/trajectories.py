import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.components import page_header, section_header, show_table, style_figure
from dashboard.styles import AMBER, BLUE, GREEN
from src.utils.logger import get_logger

logger = get_logger("dashboard")


def render_trajectories(df_dist, df_dtw, analytics_bundle=None):
    page_header(
        "Country development pathways",
        "Economies do not all follow the same innovation path",
        "Dynamic Time Warping compares the shape of each economy's 2009–2024 trajectory across capability density, R&D intensity and high-technology export breadth. Similarity here refers to trajectory patterns, not identical economic conditions.",
    )

    tables = (analytics_bundle or {}).get("tables", {})
    traj_features = tables.get("dtw_trajectory_features")
    run_clusters = tables.get("dtw_run_clusters")

    section_header(
        "How similar are the observed trajectories?",
        "The heatmap presents pairwise DTW distances. Lower values indicate more similar multivariate trajectories.",
    )

    if df_dist is not None and not df_dist.empty:
        fig = px.imshow(
            df_dist.values,
            x=df_dist.columns,
            y=df_dist.index,
            color_continuous_scale=["#F3F1E9", "#B7C9BE", GREEN],
            labels={"x": "Economy", "y": "Economy", "color": "DTW distance"},
            aspect="auto",
        )
        fig.update_layout(title="Pairwise trajectory dissimilarity")
        st.plotly_chart(style_figure(fig, 570), width="stretch")
    else:
        logger.warning("Innovation trajectories: trajectory distance matrix (df_dist) is missing or unreadable")
        st.warning("Trajectory distance matrix dataset is missing or unreadable.")

    if isinstance(traj_features, pd.DataFrame) and not traj_features.empty:
        section_header(
            "Multivariate innovation trajectories (2009–2024)",
            "Inspect annual capability density, R&D intensity and active high-technology products computed during DTW alignment.",
        )
        countries = sorted(traj_features["country"].dropna().astype(str).unique().tolist())
        defaults = [c for c in ("DEU", "KOR", "MYS", "POL", "USA") if c in countries] or countries[:5]
        metric_options = {
            "Mean capability density": "mean_density",
            "R&D intensity (% of GDP)": "rd_intensity",
            "Active high-tech products": "active_products",
            "Normalised density (Z-score)": "mean_density_norm",
            "Normalised R&D intensity (Z-score)": "rd_intensity_norm",
            "Normalised active products (Z-score)": "active_products_norm",
        }
        available_metrics = {k: v for k, v in metric_options.items() if v in traj_features.columns}
        t1, t2 = st.columns([1.4, 1])
        sel_countries = t1.multiselect("Select economies", countries, default=defaults)
        sel_metric_label = t2.selectbox("Trajectory dimension", list(available_metrics.keys()), index=0)
        sel_metric_col = available_metrics[sel_metric_label]

        sub_traj = traj_features[traj_features["country"].isin(sel_countries)] if sel_countries else traj_features
        fig_traj = px.line(
            sub_traj.sort_values(["country", "year"]),
            x="year",
            y=sel_metric_col,
            color="country",
            markers=True,
            color_discrete_sequence=[GREEN, BLUE, AMBER, "#7A4E48", "#6C7D47", "#3D5A80"],
            labels={"year": "Year", sel_metric_col: sel_metric_label, "country": "Economy"},
            title=f"Evolution of {sel_metric_label} (2009–2024)",
        )
        st.plotly_chart(style_figure(fig_traj, 380), width="stretch")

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
        available_cols = [c for c in display_cols if c in df_dtw.columns]
        if available_cols:
            show_table(df_dtw[available_cols].sort_values("Cluster_ID" if "Cluster_ID" in available_cols else available_cols[0]))

        if "Cluster_Archetype" in df_dtw.columns and "Cluster_ID" in df_dtw.columns:
            summary = (
                df_dtw.groupby(["Cluster_ID", "Cluster_Archetype"], dropna=False)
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
        st.warning("Trajectory cluster assignment dataset is missing or unreadable.")

    if isinstance(run_clusters, pd.DataFrame) and not run_clusters.empty:
        section_header("DTW PAM clustering diagnostics")
        coph_series = pd.to_numeric(run_clusters["cophenetic_correlation"], errors="coerce").dropna() if "cophenetic_correlation" in run_clusters.columns else pd.Series(dtype=float)
        coph_val = f"{float(coph_series.iloc[0]):.4f}" if not coph_series.empty else "N/A"
        medoids = run_clusters.loc[run_clusters["is_medoid"] == 1, "country"].tolist() if "is_medoid" in run_clusters.columns else []
        medoid_text = ", ".join(medoids) if medoids else "N/A"
        st.caption(f"Cophenetic correlation: {coph_val} · Representative cluster medoids: {medoid_text}")
        diag_cols = [c for c in ("country", "cluster_id", "is_medoid", "cophenetic_correlation", "pam_loss") if c in run_clusters.columns]
        if diag_cols:
            show_table(run_clusters[diag_cols].sort_values(["cluster_id", "country"]))

    st.markdown(
        '<div class="small-note">Cluster labels are descriptive summaries of the observed groups. They should not be interpreted as rankings of national innovation performance.</div>',
        unsafe_allow_html=True,
    )
