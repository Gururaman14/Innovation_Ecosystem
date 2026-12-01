from typing import Optional
import streamlit as st

from src.storage import (
    create_repository, get_storage_backend_name,
    is_data_repository_connection_error, is_data_repository_error,
)
from src.storage.interface import DataRepository
from src.utils.logger import get_logger
from dashboard.styles import apply_custom_styles
from dashboard.data_loader import load_cached_data
from dashboard.views.overview import render_overview
from dashboard.views.trajectories import render_trajectories
from dashboard.views.siting import render_enterprise_siting
from dashboard.views.policy_simulator import render_policy_simulator
from dashboard.views.decision_analytics import render_decision_analytics

logger = get_logger("dashboard")


def resolve_dashboard_repository(backend: Optional[str] = None) -> Optional[DataRepository]:
    """
    Resolve and return the explicitly configured DataRepository backend once per run.
    Stops execution safely on invalid backend configuration without falling back.
    """
    try:
        backend_name = get_storage_backend_name(backend)
        repo = create_repository(backend=backend_name)
        logger.info("Dashboard repository backend selected: %s", backend_name)
        return repo
    except ValueError as exc:
        logger.error("Invalid dashboard storage backend configuration: %s", exc)
        st.error(
            "Invalid storage backend configuration. "
            "Set `INNOVATION_STORAGE_BACKEND` to `filesystem` or `postgresql`."
        )
        st.stop()
        return None


def load_dashboard_datasets(repo: DataRepository):
    """
    Load cached dashboard datasets from the selected repository, failing explicitly
    and safely without credentials if the PostgreSQL backend is unavailable.
    """
    try:
        return load_cached_data(_repository=repo)
    except Exception as exc:
        if is_data_repository_connection_error(exc):
            logger.error("Selected PostgreSQL backend connection failed: %s", exc)
            st.error(
                "PostgreSQL storage backend is selected, but the database connection failed. "
                "Verify PostgreSQL is running and environment variables (`INNOVATION_DB_*`) are configured. "
                "No fallback to local filesystem was performed."
            )
            st.stop()
            return None
        if is_data_repository_error(exc):
            logger.error("Selected PostgreSQL backend query failed: %s", exc)
            st.error(
                "PostgreSQL storage backend encountered a query error while loading data. "
                "Verify the target schema and tables. No fallback to local filesystem was performed."
            )
            st.stop()
            return None
        raise


def dispatch_view(nav_choice: str, repo: DataRepository, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json):
    """Route active navigation choice to the corresponding view using the shared repository."""
    if nav_choice == "Overview":
        render_overview()
    elif nav_choice == "Enterprise Siting":
        render_enterprise_siting(repository=repo)
    elif nav_choice == "R&D Policy Simulator":
        render_policy_simulator(repository=repo)
    elif nav_choice == "Decision Analytics":
        render_decision_analytics(df_preds, df_eval, df_audit, frozen_json)
    elif nav_choice == "Innovation Trajectories":
        render_trajectories(df_dist, df_dtw)


def main():
    """Run the Streamlit dashboard entrypoint."""
    st.set_page_config(
        page_title="Innovation Ecosystem Intelligence",
        page_icon=None,
        layout="wide",
        initial_sidebar_state="expanded",
    )

    try:
        if "app_initialized" not in st.session_state:
            st.session_state["app_initialized"] = True
            logger.info("Innovation Ecosystem Intelligence dashboard session initialized")
    except Exception:
        pass

    apply_custom_styles()

    repo = resolve_dashboard_repository()
    if repo is None:
        return

    loaded = load_dashboard_datasets(repo)
    if loaded is None:
        return
    df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json = loaded

    st.sidebar.markdown(
        """
        <div class="brand">Innovation Ecosystem<br>Intelligence</div>
        <div class="brand-note">A research platform for understanding technological capability and high-technology product entry</div>
        """,
        unsafe_allow_html=True,
    )

    nav = st.sidebar.radio(
        "EXPLORE THE RESEARCH",
        [
            "Overview",
            "Enterprise Siting",
            "R&D Policy Simulator",
            "Decision Analytics",
            "Innovation Trajectories",
        ],
        label_visibility="visible",
    )

    st.sidebar.markdown('<hr class="soft-rule">', unsafe_allow_html=True)

    st.sidebar.markdown(
        """
        <div class="small-note">
        <b>Study coverage</b><br>
        18 economies · 2009–2024<br>
        324 reference products<br>
        24 high-technology products
        <br><br>
        <b>Methods</b><br>
        PPML · Firth logistic regression<br>
        Spatial validation · TreeSHAP<br>
        Dynamic Time Warping
        </div>
        """,
        unsafe_allow_html=True,
    )

    dispatch_view(nav, repo, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json)

    st.markdown(
        '<hr class="soft-rule">',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="small-note">Innovation Ecosystem Intelligence · Research analysis platform · Results should be interpreted in the context of the study design and its limitations.</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
