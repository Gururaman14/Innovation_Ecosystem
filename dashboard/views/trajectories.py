"""
Innovation Trajectories view for the Innovation Ecosystem Intelligence dashboard.
Presents Dynamic Time Warping pairwise distance heatmaps, PAM medoid clusters,
and 2024 developmental position metrics.
"""

import streamlit as st
import plotly.express as px

from dashboard.components import (
    page_header,
    section_header,
    style_figure,
    show_table,
)
from dashboard.styles import GREEN
from src.utils.logger import get_logger

logger = get_logger("dashboard")


def render_trajectories(df_dist, df_dtw):
    """
    Render the Innovation Trajectories view.

    Parameters
    ----------
    df_dist : pd.DataFrame or None
        Pairwise DTW trajectory distance matrix (18x18).
    df_dtw : pd.DataFrame or None
        Cluster assignments and 2024 indicators per economy.
    """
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
