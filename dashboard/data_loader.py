from pathlib import Path

import pandas as pd
import streamlit as st

from src.storage import (
    FileSystemDataRepository,
    FileSystemResearchRepository,
    InMemoryDataRepository,
    InMemoryResearchRepository,
    create_repository,
    create_research_repository,
    get_repository_cache_identity,
    is_data_repository_error,
)
from src.storage.analytics_interface import ANALYTICS_TABLE_SPECS
from src.utils.logger import get_logger

logger = get_logger("dashboard")


def _load_item(loader_fn, label):
    try:
        return loader_fn()
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("%s unavailable: %s", label, exc)
        return None
    except Exception as exc:
        if is_data_repository_error(exc):
            logger.error("Repository backend error loading %s: %s", label, exc)
            raise
        logger.error("Unexpected error loading %s: %s", label, exc, exc_info=True)
        return None

@st.cache_data
def _load_cached_data_for_backend(backend_identity, _repository):
    logger.info("Loading dashboard datasets for backend=%s", backend_identity)
    df_sectors = _load_item(_repository.get_sector_distribution, "Sector distribution")
    df_dist = _load_item(_repository.get_dtw_distance_matrix, "DTW distance matrix")
    df_dtw = _load_item(_repository.get_dtw_assignments, "DTW cluster assignments")
    df_preds = _load_item(_repository.get_test_predictions, "Test predictions")
    df_eval = _load_item(_repository.get_frozen_evaluations, "Frozen threshold evaluations")
    df_audit = _load_item(_repository.get_threshold_leakage_audit, "Threshold leakage audit")
    frozen_json = _load_item(_repository.get_frozen_thresholds, "Frozen threshold selection JSON")
    return df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json

def load_cached_data(_repository=None, backend=None):
    repo = _repository if _repository is not None else create_repository(backend=backend)
    return _load_cached_data_for_backend(get_repository_cache_identity(repo), repo)

load_cached_data.clear = _load_cached_data_for_backend.clear


def resolve_research_repository(repository=None, backend=None, research_repository=None):
    if research_repository is not None:
        return research_repository
    if repository is not None:
        if hasattr(type(repository), "get_analytics_table") and hasattr(type(repository), "get_layer_a_gravity_panel"):
            return repository
        if isinstance(repository, InMemoryDataRepository):
            return InMemoryResearchRepository()
        if hasattr(repository, "host") and hasattr(repository, "database") and hasattr(repository, "schema"):
            from src.storage.research_postgresql import PostgreSQLResearchRepository

            return PostgreSQLResearchRepository(
                host=getattr(repository, "host", None),
                port=getattr(repository, "port", None),
                database=getattr(repository, "database", None),
                user=getattr(repository, "user", None),
                password=getattr(repository, "password", None),
                research_schema=getattr(repository, "schema", None),
                connect_timeout=getattr(repository, "connect_timeout", None),
                sslmode=getattr(repository, "sslmode", None),
                connect_fn=getattr(repository, "_connect_fn", None),
            )
        if isinstance(repository, FileSystemDataRepository):
            return FileSystemResearchRepository()
    return create_research_repository(backend=backend)

def _iter_chunks(chunk_source):
    if isinstance(chunk_source, pd.DataFrame):
        if not chunk_source.empty:
            yield chunk_source
        return
    for chunk in chunk_source:
        if chunk is not None and not chunk.empty:
            yield chunk

def _fs_results_root(research_repo):
    paths = getattr(research_repo, "_paths", {})
    sample = paths.get("layer_b_at_risk_complete")
    if sample is not None:
        return Path(sample).parent.parent
    return Path("results")

def _load_legacy_fs_analytics_table(research_repo, table_id):
    if getattr(research_repo, "backend_name", "") != "filesystem":
        return None
    root = _fs_results_root(research_repo)
    try:
        if table_id == "ppml_estimation_results":
            p = root / "models" / "ppml_final_results.csv"
            if not p.exists():
                return None
            df = pd.read_csv(p)
            rename_map = {
                "Model_ID": "model_id",
                "Specification": "specification",
                "Fixed_Effects": "fixed_effects",
                "N": "n_obs",
                "Separated_Dyads_Dropped": "separated_dyads_dropped",
                "Deviance": "deviance",
                "Deviance_Reduction_Pct": "deviance_reduction_pct",
                "Density_Coef": "density_coef",
                "Density_SE": "density_se",
                "Density_p": "density_p",
                "RD_Coef": "rd_coef",
                "RD_SE": "rd_se",
                "RD_p": "rd_p",
                "Inter_Coef": "inter_coef",
                "Inter_SE": "inter_se",
                "Inter_p": "inter_p",
                "Inter_CI_95": "inter_ci_95",
                "Log_GDP_Coef": "log_gdp_coef",
                "Log_GDP_SE": "log_gdp_se",
                "Log_GDP_p": "log_gdp_p",
                "Openness_Coef": "openness_coef",
                "Openness_SE": "openness_se",
                "Openness_p": "openness_p",
            }
            out = df.rename(columns=rename_map)
            if "sample_diagnostics" not in out.columns:
                out["sample_diagnostics"] = "{}"
            return out
        if table_id == "firth_hypothesis_results":
            p = root / "models" / "authoritative_hypothesis_matrix.csv"
            if not p.exists():
                return None
            return pd.read_csv(p).rename(
                columns={
                    "Test_ID": "test_id",
                    "Target_Hypothesis": "target_hypothesis",
                    "Specification": "specification",
                    "Metric": "metric",
                    "Point_Estimate": "point_estimate",
                    "SE": "se",
                    "p_Value": "p_value",
                    "Verdict": "verdict",
                }
            )
        if table_id == "firth_parameter_estimates":
            p = root / "models" / "entry_final_results.csv"
            if not p.exists():
                return None
            df = pd.read_csv(p)
            rows = []
            for _, r in df.iterrows():
                m_name = str(r.get("Model_Name", r.get("Model_ID", "Model")))
                n_obs = int(r.get("Estimation_N", 0) or 0)
                n_evt = int(r.get("Entry_Events", 0) or 0)
                for term, coef_col, p_col, se_col in (
                    ("density_lag2", "Density_Coef", "Density_p", None),
                    ("rd_lag2", "RD_Coef", "RD_p", None),
                    ("inter", "Inter_Coef", "Inter_p", "Inter_SE"),
                ):
                    if coef_col in df.columns and pd.notna(r.get(coef_col)):
                        rows.append({
                            "model_name": m_name,
                            "term_name": term,
                            "estimate": float(r[coef_col]),
                            "se": float(r[se_col]) if se_col and pd.notna(r.get(se_col)) else float("nan"),
                            "p_value": float(r[p_col]) if p_col in df.columns and pd.notna(r.get(p_col)) else float("nan"),
                            "n_obs": n_obs,
                            "n_events": n_evt,
                        })
            return pd.DataFrame(rows) if rows else None
        if table_id == "ml_cv_folds":
            p = root / "machine_learning" / "nested_cv_hyperparameter_log.csv"
            if not p.exists():
                return None
            df = pd.read_csv(p)
            df.columns = [c.lower() for c in df.columns]
            return df
        if table_id == "ml_model_metrics":
            p = root / "machine_learning" / "ml_metrics.csv"
            if not p.exists():
                return None
            df = pd.read_csv(p)
            return pd.DataFrame({
                "split_type": "oof",
                "model_name": df["Model"],
                "validation_design": df.get("Validation_Design", "Chronological CV"),
                "n_obs": 0,
                "n_events": 0,
                "prevalence": pd.to_numeric(df.get("Prevalence_Base_Rate"), errors="coerce"),
                "roc_auc": pd.to_numeric(df.get("ROC_AUC"), errors="coerce"),
                "pr_auc": pd.to_numeric(df.get("PR_AUC"), errors="coerce"),
                "brier_score": pd.to_numeric(df.get("Brier_Score"), errors="coerce"),
                "log_loss": float("nan"),
            })
        if table_id == "ml_feature_importance":
            p = root / "machine_learning" / "ml_feature_importance.csv"
            if not p.exists():
                return None
            df = pd.read_csv(p)
            rows = []
            if "Mean_Abs_SHAP" in df.columns:
                ranked = df.sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
                for idx, r in ranked.iterrows():
                    rows.append({
                        "model_name": "Model_B7_XGBoost",
                        "feature_name": str(r["Feature"]),
                        "importance_type": "shap_mean_abs",
                        "importance_value": float(r["Mean_Abs_SHAP"]),
                        "rank_order": idx + 1,
                    })
            if "XGB_Weight" in df.columns:
                ranked = df.sort_values("XGB_Weight", ascending=False).reset_index(drop=True)
                for idx, r in ranked.iterrows():
                    rows.append({
                        "model_name": "Model_B7_XGBoost",
                        "feature_name": str(r["Feature"]),
                        "importance_type": "xgb_gain_weight",
                        "importance_value": float(r["XGB_Weight"]),
                        "rank_order": idx + 1,
                    })
            return pd.DataFrame(rows) if rows else None
        if table_id == "threshold_fold_stability":
            p = root / "decision_analytics" / "fold_level_threshold_stability.csv"
            if not p.exists():
                return None
            df = pd.read_csv(p)
            df.columns = [c.lower() for c in df.columns]
            return df
        if table_id == "threshold_optimization_results":
            p = root / "decision_analytics" / "decision_threshold_summary.csv"
            if not p.exists():
                return None
            df = pd.read_csv(p)
            rows = []
            for _, r in df.iterrows():
                rows.append({
                    "split_type": "oof",
                    "model_name": str(r["Model"]),
                    "criterion": "opt_f1",
                    "threshold_value": float(r["Opt_F1_Threshold"]),
                    "precision_val": float(r["Opt_F1_Precision"]),
                    "recall_val": float(r["Opt_F1_Recall"]),
                    "f1_val": float(r["Opt_F1_Score"]),
                    "f2_val": float("nan"),
                    "mcc_val": float("nan"),
                    "enterprise_cost": float("nan"),
                })
            return pd.DataFrame(rows) if rows else None
        if table_id == "dtw_pairwise_distances":
            p = root / "trajectories" / "dtw_distance_matrix.csv"
            if not p.exists():
                return None
            mat = pd.read_csv(p, index_col=0)
            rows = []
            for ci in mat.index:
                for cj in mat.columns:
                    rows.append({"country_i": str(ci), "country_j": str(cj), "dtw_distance": float(mat.loc[ci, cj]), "window_size": 2})
            return pd.DataFrame(rows)
        if table_id == "dtw_run_clusters":
            p_assign = root / "trajectories" / "dtw_cluster_assignments.csv"
            if not p_assign.exists():
                return None
            df_a = pd.read_csv(p_assign)
            coph = float("nan")
            p_diag = root / "trajectories" / "dtw_technical_diagnostics.csv"
            if p_diag.exists():
                diag = pd.read_csv(p_diag)
                if not diag.empty and "Cophenetic_Correlation_Average" in diag.columns:
                    coph = float(pd.to_numeric(diag["Cophenetic_Correlation_Average"].iloc[0], errors="coerce"))
            return pd.DataFrame({
                "country": df_a["Country"].astype(str),
                "cluster_id": pd.to_numeric(df_a["Cluster_ID"], errors="coerce").fillna(0).astype(int),
                "is_medoid": 0,
                "cophenetic_correlation": coph,
                "pam_loss": float("nan"),
                "pam_medoids_json": "{}",
            })
    except Exception as exc:
        logger.warning("Legacy FS analytics fallback failed for %s: %s", table_id, exc)
    return None

def _load_analytics_table_safe(research_repo, table_id, table_errors):
    try:
        return research_repo.get_analytics_table(table_id)
    except (FileNotFoundError, ValueError) as exc:
        if getattr(research_repo, "backend_name", "") == "filesystem":
            legacy = _load_legacy_fs_analytics_table(research_repo, table_id)
            if legacy is not None:
                return legacy
        table_errors[table_id] = str(exc)
        logger.warning("Analytics table %s unavailable: %s", table_id, exc)
        return None
    except Exception as exc:
        if is_data_repository_error(exc):
            logger.error("Repository backend error loading analytics table %s: %s", table_id, exc)
            raise
        table_errors[table_id] = str(exc)
        logger.warning("Unexpected error loading analytics table %s: %s", table_id, exc)
        return None

def _summarize_layer_a_capability(research_repo):
    try:
        chunks = research_repo.get_layer_a_capability_panel(
            columns=["country", "year", "product_code", "export_value_usd", "is_target", "rca", "capability"],
            chunk_size=25000,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Layer A capability summary unavailable: %s", exc)
        return {}
    except Exception as exc:
        if is_data_repository_error(exc):
            raise
        logger.warning("Unexpected error summarizing Layer A capability panel: %s", exc)
        return {}

    agg_parts = []
    total_rows = 0
    years_set = set()
    countries_set = set()
    products_set = set()

    for chunk in _iter_chunks(chunks):
        total_rows += len(chunk)
        frame = chunk.copy()
        frame["country"] = frame["country"].astype(str).str.strip().str.upper()
        frame["year"] = pd.to_numeric(frame["year"], errors="coerce").astype("Int64")
        frame = frame.dropna(subset=["year"])
        if frame.empty:
            continue
        frame["year"] = frame["year"].astype(int)
        frame["export_value_usd"] = pd.to_numeric(frame["export_value_usd"], errors="coerce")
        frame["rca"] = pd.to_numeric(frame["rca"], errors="coerce")
        frame["capability"] = pd.to_numeric(frame["capability"], errors="coerce")
        frame["is_target"] = pd.to_numeric(frame["is_target"], errors="coerce").fillna(0).astype(int)
        frame["active_cap"] = (frame["capability"] == 1).astype(int)
        frame["target_active_cap"] = ((frame["capability"] == 1) & (frame["is_target"] == 1)).astype(int)
        frame["target_export_usd"] = frame["export_value_usd"].where(frame["is_target"] == 1, 0.0)
        frame["rca_sum"] = frame["rca"].fillna(0.0)
        frame["rca_n"] = frame["rca"].notna().astype(int)
        years_set.update(frame["year"].unique().tolist())
        countries_set.update(frame["country"].unique().tolist())
        if "product_code" in frame.columns:
            products_set.update(frame["product_code"].astype(str).unique().tolist())
        grouped = frame.groupby(["country", "year"], as_index=False).agg(
            product_count=("country", "size"),
            active_capabilities=("active_cap", "sum"),
            target_active_capabilities=("target_active_cap", "sum"),
            total_exports_usd=("export_value_usd", "sum"),
            target_exports_usd=("target_export_usd", "sum"),
            rca_sum=("rca_sum", "sum"),
            rca_n=("rca_n", "sum"),
        )
        agg_parts.append(grouped)

    if not agg_parts:
        return {}

    merged = pd.concat(agg_parts, ignore_index=True).groupby(["country", "year"], as_index=False).sum(numeric_only=True)
    merged["mean_rca"] = merged["rca_sum"] / merged["rca_n"].where(merged["rca_n"] > 0)
    merged["total_exports_billion_usd"] = merged["total_exports_usd"] / 1e9
    merged["target_exports_billion_usd"] = merged["target_exports_usd"] / 1e9
    merged = merged.sort_values(["country", "year"]).reset_index(drop=True)
    return {
        "total_rows": int(total_rows),
        "n_countries": int(len(countries_set)),
        "n_years": int(len(years_set)),
        "n_products": int(len(products_set)),
        "min_year": int(min(years_set)) if years_set else None,
        "max_year": int(max(years_set)) if years_set else None,
        "country_year_summary": merged,
    }

def _summarize_layer_b_target(research_repo):
    try:
        chunks = research_repo.get_layer_b_target_panel(
            columns=["country", "year", "product_code", "sector", "density_lag2", "lagged_density", "product_entry", "rd_expenditure_lag2"],
            chunk_size=20000,
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Layer B target summary unavailable: %s", exc)
        return {}
    except Exception as exc:
        if is_data_repository_error(exc):
            raise
        logger.warning("Unexpected error summarizing Layer B panel: %s", exc)
        return {}

    sector_parts = []
    country_parts = []
    years_set = set()
    countries_set = set()
    products_set = set()
    n_obs = 0
    n_events = 0

    for chunk in _iter_chunks(chunks):
        frame = chunk.copy()
        n_obs += len(frame)
        frame["country"] = frame["country"].astype(str).str.strip().str.upper()
        frame["sector"] = frame["sector"].astype(str).fillna("Unknown")
        frame["year"] = pd.to_numeric(frame["year"], errors="coerce")
        years_set.update(frame["year"].dropna().astype(int).unique().tolist())
        countries_set.update(frame["country"].unique().tolist())
        if "product_code" in frame.columns:
            products_set.update(frame["product_code"].astype(str).unique().tolist())
        dens_col = "lagged_density" if "lagged_density" in frame.columns and frame["lagged_density"].notna().any() else "density_lag2"
        frame["_dens"] = pd.to_numeric(frame[dens_col], errors="coerce") if dens_col in frame.columns else float("nan")
        frame["_entry"] = (pd.to_numeric(frame["product_entry"], errors="coerce") == 1).astype(int)
        n_events += int(frame["_entry"].sum())
        frame["_dens_sum"] = frame["_dens"].fillna(0.0)
        frame["_dens_n"] = frame["_dens"].notna().astype(int)
        sec_g = frame.groupby("sector", as_index=False).agg(
            n_obs=("_entry", "size"),
            n_events=("_entry", "sum"),
            dens_sum=("_dens_sum", "sum"),
            dens_n=("_dens_n", "sum"),
        )
        sector_parts.append(sec_g)
        ctry_g = frame.groupby(["country", "year"], as_index=False).agg(
            n_obs=("_entry", "size"),
            n_events=("_entry", "sum"),
            dens_sum=("_dens_sum", "sum"),
            dens_n=("_dens_n", "sum"),
        )
        country_parts.append(ctry_g)

    if n_obs == 0:
        return {}

    df_sec = pd.concat(sector_parts, ignore_index=True).groupby("sector", as_index=False).sum(numeric_only=True)
    df_sec["entry_rate_pct"] = (df_sec["n_events"] / df_sec["n_obs"].where(df_sec["n_obs"] > 0)) * 100.0
    df_sec["mean_density"] = df_sec["dens_sum"] / df_sec["dens_n"].where(df_sec["dens_n"] > 0)
    df_sec = df_sec.sort_values("n_obs", ascending=False).reset_index(drop=True)

    df_ctry = pd.concat(country_parts, ignore_index=True).groupby(["country", "year"], as_index=False).sum(numeric_only=True)
    df_ctry["mean_density"] = df_ctry["dens_sum"] / df_ctry["dens_n"].where(df_ctry["dens_n"] > 0)
    df_ctry["entry_rate_pct"] = (df_ctry["n_events"] / df_ctry["n_obs"].where(df_ctry["n_obs"] > 0)) * 100.0

    return {
        "n_obs": int(n_obs),
        "n_events": int(n_events),
        "entry_rate_pct": round((n_events / n_obs) * 100.0, 2) if n_obs > 0 else None,
        "n_countries": int(len(countries_set)),
        "n_products": int(len(products_set)),
        "min_year": int(min(years_set)) if years_set else None,
        "max_year": int(max(years_set)) if years_set else None,
        "sector_summary": df_sec,
        "country_year_summary": df_ctry.sort_values(["country", "year"]).reset_index(drop=True),
    }

@st.cache_data
def _load_analytics_bundle_for_backend(backend_identity, _research_repo):
    logger.info("Loading research analytics bundle for backend=%s", backend_identity)
    table_errors = {}
    tables = {tid: _load_analytics_table_safe(_research_repo, tid, table_errors) for tid in ANALYTICS_TABLE_SPECS}

    frozen_artifact = {}
    try:
        if hasattr(type(_research_repo), "get_frozen_threshold_artifact"):
            frozen_artifact = _research_repo.get_frozen_threshold_artifact()
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Frozen threshold artifact unavailable in research repo: %s", exc)
    except Exception as exc:
        if is_data_repository_error(exc):
            raise
        logger.warning("Unexpected error loading frozen threshold artifact: %s", exc)

    metadata = {}
    if hasattr(type(_research_repo), "get_dataset_metadata"):
        for ds_id in ("layer_a_capability_panel", "layer_a_gravity_panel", "loco_density_all_years", "layer_b_target_panel", "layer_b_at_risk_complete"):
            try:
                meta = _research_repo.get_dataset_metadata(ds_id)
                if meta:
                    metadata[ds_id] = meta
            except (FileNotFoundError, ValueError):
                continue
            except Exception as exc:
                if is_data_repository_error(exc):
                    raise

    capability_summary = _summarize_layer_a_capability(_research_repo)
    layer_b_summary = _summarize_layer_b_target(_research_repo)

    return {
        "backend": getattr(_research_repo, "backend_name", "custom"),
        "tables": tables,
        "table_errors": table_errors,
        "frozen_threshold_artifact": frozen_artifact,
        "dataset_metadata": metadata,
        "capability_summary": capability_summary,
        "layer_b_summary": layer_b_summary,
    }

def load_cached_analytics_bundle(_repository=None, backend=None, _research_repository=None):
    research_repo = resolve_research_repository(repository=_repository, backend=backend, research_repository=_research_repository)
    return _load_analytics_bundle_for_backend(get_repository_cache_identity(research_repo), research_repo)

load_cached_analytics_bundle.clear = _load_analytics_bundle_for_backend.clear


@st.cache_resource
def _load_siting_advisor_for_backend(backend_identity, _repository, _research_repository, year):
    from src.decision_analytics.siting_advisor import HighTechSitingAdvisor

    return HighTechSitingAdvisor(repository=_repository, research_repository=_research_repository, year=year)

def load_cached_siting_advisor(_repository=None, _research_repository=None, year=2024):
    repo = _repository if _repository is not None else create_repository()
    identity = f"{get_repository_cache_identity(repo)}|res={get_repository_cache_identity(_research_repository) if _research_repository is not None else 'none'}"
    return _load_siting_advisor_for_backend(identity, repo, _research_repository, int(year))

load_cached_siting_advisor.clear = _load_siting_advisor_for_backend.clear


@st.cache_resource
def _load_policy_simulator_for_backend(backend_identity, _repository, _research_repository):
    from src.decision_analytics.counterfactual_simulator import CounterfactualPolicySimulator

    return CounterfactualPolicySimulator(repository=_repository, research_repository=_research_repository)

def load_cached_policy_simulator(_repository=None, _research_repository=None):
    repo = _repository if _repository is not None else create_repository()
    identity = f"{get_repository_cache_identity(repo)}|res={get_repository_cache_identity(_research_repository) if _research_repository is not None else 'none'}"
    return _load_policy_simulator_for_backend(identity, repo, _research_repository)

load_cached_policy_simulator.clear = _load_policy_simulator_for_backend.clear
