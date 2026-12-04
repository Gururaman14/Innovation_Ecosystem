import argparse
import sys

import streamlit as st

from dashboard.data_loader import load_cached_analytics_bundle, load_cached_data, resolve_research_repository
from dashboard.styles import apply_custom_styles
from dashboard.views.decision_analytics import render_decision_analytics
from dashboard.views.overview import render_overview
from dashboard.views.policy_simulator import render_policy_simulator
from dashboard.views.siting import render_enterprise_siting
from dashboard.views.trajectories import render_trajectories
from src.storage import create_repository, get_storage_backend_name, is_data_repository_connection_error, is_data_repository_error
from src.utils.logger import get_logger

logger = get_logger("dashboard")


def parse_cli_backend(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--backend", choices=["filesystem", "postgresql"], default=None)
    args, _ = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    return args.backend

def resolve_dashboard_repository(backend=None):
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

def _handle_repository_exception(exc):
    if is_data_repository_connection_error(exc):
        logger.error("Selected PostgreSQL backend connection failed: %s", exc)
        st.error(
            "PostgreSQL storage backend is selected, but the database connection failed. "
            "Verify PostgreSQL is running and environment variables (`INNOVATION_DB_*`) are configured. "
            "No fallback to local filesystem was performed."
        )
        st.stop()
        return True
    if is_data_repository_error(exc):
        logger.error("Selected PostgreSQL backend query failed: %s", exc)
        st.error(
            "PostgreSQL storage backend encountered a query error while loading data. "
            "Verify the target schema and tables. No fallback to local filesystem was performed."
        )
        st.stop()
        return True
    return False

def load_dashboard_datasets(repo):
    try:
        return load_cached_data(_repository=repo)
    except Exception as exc:
        if _handle_repository_exception(exc):
            return None
        raise

def load_dashboard_analytics(repo, research_repo=None):
    try:
        return load_cached_analytics_bundle(_repository=repo, _research_repository=research_repo)
    except Exception as exc:
        if _handle_repository_exception(exc):
            return None
        raise

def _resolve_repo_backend_name(repo):
    return str(getattr(repo, "backend_name", "") or "").strip().lower()

def _check_pg_layer_a_provisioned(repo, research_repo):
    if _resolve_repo_backend_name(repo) != "postgresql":
        return research_repo
    if getattr(repo, "has_gravity_panel", False):
        return research_repo
    try:
        if hasattr(type(research_repo), "dataset_exists") and research_repo.dataset_exists("layer_a_gravity_panel"):
            return research_repo
    except Exception as exc:
        if _handle_repository_exception(exc):
            return None
        logger.warning("Layer A gravity check unavailable on PostgreSQL research repository: %s", exc)
    return None

def dispatch_view(nav_choice, repo, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json, research_repo=None, analytics_bundle=None):
    if nav_choice == "Overview":
        if research_repo is not None or analytics_bundle is not None:
            render_overview(repository=repo, analytics_bundle=analytics_bundle, research_repository=research_repo)
        else:
            render_overview()
    elif nav_choice == "Enterprise Siting":
        if research_repo is not None:
            render_enterprise_siting(repository=repo, research_repository=research_repo)
        else:
            render_enterprise_siting(repository=repo)
    elif nav_choice == "R&D Policy Simulator":
        if research_repo is not None or analytics_bundle is not None:
            render_policy_simulator(repository=repo, research_repository=research_repo, analytics_bundle=analytics_bundle)
        else:
            render_policy_simulator(repository=repo)
    elif nav_choice == "Decision Analytics":
        if analytics_bundle is not None:
            render_decision_analytics(df_preds, df_eval, df_audit, frozen_json, analytics_bundle=analytics_bundle)
        else:
            render_decision_analytics(df_preds, df_eval, df_audit, frozen_json)
    elif nav_choice == "Innovation Trajectories":
        if analytics_bundle is not None:
            render_trajectories(df_dist, df_dtw, analytics_bundle=analytics_bundle)
        else:
            render_trajectories(df_dist, df_dtw)

def main():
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

    cli_backend = parse_cli_backend()
    repo = resolve_dashboard_repository(backend=cli_backend)
    if repo is None:
        return

    loaded = load_dashboard_datasets(repo)
    if loaded is None:
        return
    df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json = loaded

    research_repo = resolve_research_repository(repository=repo)
    analytics_bundle = load_dashboard_analytics(repo, research_repo=research_repo)
    if analytics_bundle is None:
        return
    siting_research_repo = _check_pg_layer_a_provisioned(repo, research_repo)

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

    backend_label = (_resolve_repo_backend_name(repo) or "custom").upper()
    st.sidebar.caption(f"Data backend: {backend_label}")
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

    dispatch_view(
        nav,
        repo,
        df_dist,
        df_dtw,
        df_preds,
        df_eval,
        df_audit,
        frozen_json,
        research_repo=siting_research_repo,
        analytics_bundle=analytics_bundle,
    )

    st.markdown('<hr class="soft-rule">', unsafe_allow_html=True)
    st.markdown(
        '<div class="small-note">Innovation Ecosystem Intelligence · Research analysis platform · Results should be interpreted in the context of the study design and its limitations.</div>',
        unsafe_allow_html=True,
    )

if __name__ == "__main__":
    main()
