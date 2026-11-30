"""
Overview view for the Innovation Ecosystem Intelligence dashboard.
Presents high-level research questions, estimation sample metrics,
analytical layers, and core empirical takeaways.
"""

import streamlit as st

from dashboard.components import (
    page_header,
    section_header,
    stat_card,
)
from dashboard.styles import LINE


def render_overview():
    """Render the Research Overview view."""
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
