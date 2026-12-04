import streamlit as st

from dashboard.styles import BG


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
    raw_title = getattr(getattr(fig.layout, "title", None), "text", None)
    has_title = isinstance(raw_title, str) and bool(raw_title.strip()) and raw_title.strip().lower() != "undefined"
    title_cfg = (
        dict(
            font=dict(
                family="DM Sans, sans-serif",
                size=18,
                color="#26332D",
            ),
            x=0.02,
            xanchor="left",
        )
        if has_title
        else dict(text="")
    )
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor=BG,
        plot_bgcolor="#FFFFFF",
        font=dict(
            family="DM Sans, sans-serif",
            color="#303936",
            size=13,
        ),
        title=title_cfg,
        margin=dict(l=65, r=35, t=65 if has_title else 28, b=55),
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
