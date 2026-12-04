import json
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from .research_interface import (
    compute_dataframe_sha256,
    normalize_product_code_series,
    validate_requested_columns,
    validate_sql_identifier,
)


@dataclass(frozen=True)
class AnalyticsTableSpec:
    table_id: str
    table_name: str
    pk_columns: Tuple[str, ...]
    columns: Tuple[str, ...]
    nullable_columns: frozenset[str]
    string_columns: frozenset[str]
    int_columns: frozenset[str]
    float_columns: frozenset[str]
    bool_columns: frozenset[str]
    json_columns: frozenset[str]
    default_order_by: Tuple[str, ...]
    sql_types: Mapping[str, str]

def _make_analytics_spec(table_id: str, pk_columns: Sequence[str], col_defs: Sequence[Tuple[str, str, str, bool]], default_order_by: Optional[Sequence[str]] = None) -> AnalyticsTableSpec:
    cols = tuple(c[0] for c in col_defs)
    nullable = frozenset(c[0] for c in col_defs if c[3])
    str_cols = frozenset(c[0] for c in col_defs if c[1] == "str")
    int_cols = frozenset(c[0] for c in col_defs if c[1] == "int")
    flt_cols = frozenset(c[0] for c in col_defs if c[1] == "float")
    bool_cols = frozenset(c[0] for c in col_defs if c[1] == "bool")
    json_cols = frozenset(c[0] for c in col_defs if c[1] == "json")
    sql_types = {c[0]: c[2] for c in col_defs}
    return AnalyticsTableSpec(
        table_id=table_id,
        table_name=table_id,
        pk_columns=tuple(pk_columns),
        columns=cols,
        nullable_columns=nullable,
        string_columns=str_cols,
        int_columns=int_cols,
        float_columns=flt_cols,
        bool_columns=bool_cols,
        json_columns=json_cols,
        default_order_by=tuple(default_order_by) if default_order_by else tuple(pk_columns),
        sql_types=sql_types,
    )

ANALYTICS_TABLE_SPECS: Dict[str, AnalyticsTableSpec] = {
    "ppml_estimation_results": _make_analytics_spec(
        "ppml_estimation_results",
        ("model_id",),
        (
            ("model_id", "str", "VARCHAR(64) NOT NULL", False),
            ("specification", "str", "VARCHAR(120) NOT NULL", False),
            ("fixed_effects", "str", "VARCHAR(120) NOT NULL", False),
            ("n_obs", "int", "INTEGER NOT NULL", False),
            ("separated_dyads_dropped", "int", "INTEGER NOT NULL", False),
            ("deviance", "float", "DOUBLE PRECISION NOT NULL", False),
            ("deviance_reduction_pct", "float", "DOUBLE PRECISION NOT NULL", False),
            ("density_coef", "float", "DOUBLE PRECISION NOT NULL", False),
            ("density_se", "float", "DOUBLE PRECISION NOT NULL", False),
            ("density_p", "float", "DOUBLE PRECISION NOT NULL", False),
            ("rd_coef", "float", "DOUBLE PRECISION NOT NULL", False),
            ("rd_se", "float", "DOUBLE PRECISION NOT NULL", False),
            ("rd_p", "float", "DOUBLE PRECISION NOT NULL", False),
            ("inter_coef", "float", "DOUBLE PRECISION NOT NULL", False),
            ("inter_se", "float", "DOUBLE PRECISION NOT NULL", False),
            ("inter_p", "float", "DOUBLE PRECISION NOT NULL", False),
            ("inter_ci_95", "str", "VARCHAR(64) NOT NULL", False),
            ("log_gdp_coef", "float", "DOUBLE PRECISION", True),
            ("log_gdp_se", "float", "DOUBLE PRECISION", True),
            ("log_gdp_p", "float", "DOUBLE PRECISION", True),
            ("openness_coef", "float", "DOUBLE PRECISION NOT NULL", False),
            ("openness_se", "float", "DOUBLE PRECISION NOT NULL", False),
            ("openness_p", "float", "DOUBLE PRECISION NOT NULL", False),
            ("sample_diagnostics", "json", "JSONB NOT NULL", False),
        ),
    ),
    "firth_hypothesis_results": _make_analytics_spec(
        "firth_hypothesis_results",
        ("test_id",),
        (
            ("test_id", "str", "VARCHAR(32) NOT NULL", False),
            ("target_hypothesis", "str", "VARCHAR(120) NOT NULL", False),
            ("specification", "str", "VARCHAR(120) NOT NULL", False),
            ("metric", "str", "VARCHAR(120) NOT NULL", False),
            ("point_estimate", "float", "DOUBLE PRECISION NOT NULL", False),
            ("se", "float", "DOUBLE PRECISION", True),
            ("p_value", "float", "DOUBLE PRECISION NOT NULL", False),
            ("verdict", "str", "VARCHAR(120) NOT NULL", False),
        ),
    ),
    "firth_parameter_estimates": _make_analytics_spec(
        "firth_parameter_estimates",
        ("model_name", "term_name"),
        (
            ("model_name", "str", "VARCHAR(64) NOT NULL", False),
            ("term_name", "str", "VARCHAR(64) NOT NULL", False),
            ("estimate", "float", "DOUBLE PRECISION NOT NULL", False),
            ("se", "float", "DOUBLE PRECISION NOT NULL", False),
            ("p_value", "float", "DOUBLE PRECISION", True),
            ("n_obs", "int", "INTEGER NOT NULL", False),
            ("n_events", "int", "INTEGER NOT NULL", False),
        ),
    ),
    "ml_cv_folds": _make_analytics_spec(
        "ml_cv_folds",
        ("outer_fold",),
        (
            ("outer_fold", "str", "VARCHAR(32) NOT NULL", False),
            ("validation_year", "int", "INTEGER NOT NULL", False),
            ("b6_selected_c", "float", "DOUBLE PRECISION NOT NULL", False),
            ("b6_selected_l1_ratio", "float", "DOUBLE PRECISION NOT NULL", False),
            ("b6_inner_val_pr_auc", "float", "DOUBLE PRECISION NOT NULL", False),
            ("b7_selected_max_depth", "int", "INTEGER NOT NULL", False),
            ("b7_selected_lr", "float", "DOUBLE PRECISION NOT NULL", False),
            ("b7_selected_n_est", "int", "INTEGER NOT NULL", False),
            ("b7_inner_val_pr_auc", "float", "DOUBLE PRECISION NOT NULL", False),
        ),
    ),
    "ml_predictions": _make_analytics_spec(
        "ml_predictions",
        ("split_type", "country", "year", "product_code"),
        (
            ("split_type", "str", "VARCHAR(16) NOT NULL", False),
            ("country", "str", "VARCHAR(3) NOT NULL", False),
            ("year", "int", "INTEGER NOT NULL", False),
            ("product_code", "str", "VARCHAR(16) NOT NULL", False),
            ("fold", "str", "VARCHAR(32)", True),
            ("actual_entry", "int", "SMALLINT NOT NULL", False),
            ("pred_prob_b2_macro", "float", "DOUBLE PRECISION NOT NULL", False),
            ("pred_prob_b4_firth", "float", "DOUBLE PRECISION NOT NULL", False),
            ("pred_prob_b6_elasticnet", "float", "DOUBLE PRECISION NOT NULL", False),
            ("pred_prob_b7_xgboost", "float", "DOUBLE PRECISION NOT NULL", False),
        ),
    ),
    "ml_model_metrics": _make_analytics_spec(
        "ml_model_metrics",
        ("split_type", "model_name"),
        (
            ("split_type", "str", "VARCHAR(16) NOT NULL", False),
            ("model_name", "str", "VARCHAR(64) NOT NULL", False),
            ("validation_design", "str", "VARCHAR(120) NOT NULL", False),
            ("n_obs", "int", "INTEGER NOT NULL", False),
            ("n_events", "int", "INTEGER NOT NULL", False),
            ("prevalence", "float", "DOUBLE PRECISION NOT NULL", False),
            ("roc_auc", "float", "DOUBLE PRECISION NOT NULL", False),
            ("pr_auc", "float", "DOUBLE PRECISION NOT NULL", False),
            ("brier_score", "float", "DOUBLE PRECISION NOT NULL", False),
            ("log_loss", "float", "DOUBLE PRECISION NOT NULL", False),
            ("config_json", "json", "JSONB NOT NULL", False),
        ),
    ),
    "ml_feature_importance": _make_analytics_spec(
        "ml_feature_importance",
        ("model_name", "feature_name", "importance_type"),
        (
            ("model_name", "str", "VARCHAR(64) NOT NULL", False),
            ("feature_name", "str", "VARCHAR(64) NOT NULL", False),
            ("importance_type", "str", "VARCHAR(64) NOT NULL", False),
            ("importance_value", "float", "DOUBLE PRECISION NOT NULL", False),
            ("rank_order", "int", "INTEGER NOT NULL", False),
        ),
        default_order_by=("model_name", "importance_type", "rank_order", "feature_name"),
    ),
    "threshold_optimization_results": _make_analytics_spec(
        "threshold_optimization_results",
        ("split_type", "model_name", "criterion"),
        (
            ("split_type", "str", "VARCHAR(16) NOT NULL", False),
            ("model_name", "str", "VARCHAR(64) NOT NULL", False),
            ("criterion", "str", "VARCHAR(32) NOT NULL", False),
            ("threshold_value", "float", "DOUBLE PRECISION NOT NULL", False),
            ("precision_val", "float", "DOUBLE PRECISION NOT NULL", False),
            ("recall_val", "float", "DOUBLE PRECISION NOT NULL", False),
            ("f1_val", "float", "DOUBLE PRECISION NOT NULL", False),
            ("f2_val", "float", "DOUBLE PRECISION NOT NULL", False),
            ("mcc_val", "float", "DOUBLE PRECISION NOT NULL", False),
            ("enterprise_cost", "float", "DOUBLE PRECISION NOT NULL", False),
            ("validation_n", "int", "INTEGER NOT NULL", False),
            ("validation_events", "int", "INTEGER NOT NULL", False),
            ("source_oof_sha256", "str", "CHAR(64) NOT NULL", False),
            ("artifact_version", "str", "VARCHAR(20) NOT NULL", False),
            ("is_frozen_verified", "bool", "BOOLEAN NOT NULL", False),
        ),
    ),
    "threshold_fold_stability": _make_analytics_spec(
        "threshold_fold_stability",
        ("model", "fold_id"),
        (
            ("model", "str", "VARCHAR(64) NOT NULL", False),
            ("fold_id", "str", "VARCHAR(32) NOT NULL", False),
            ("validation_year", "int", "INTEGER NOT NULL", False),
            ("fold_observations_n", "int", "INTEGER NOT NULL", False),
            ("fold_entry_events_n", "int", "INTEGER NOT NULL", False),
            ("fold_prevalence", "float", "DOUBLE PRECISION NOT NULL", False),
            ("opt_f1_threshold", "float", "DOUBLE PRECISION NOT NULL", False),
            ("opt_f1_score", "float", "DOUBLE PRECISION NOT NULL", False),
            ("opt_f1_precision", "float", "DOUBLE PRECISION NOT NULL", False),
            ("opt_f1_recall", "float", "DOUBLE PRECISION NOT NULL", False),
            ("opt_f2_threshold", "float", "DOUBLE PRECISION NOT NULL", False),
            ("opt_f2_score", "float", "DOUBLE PRECISION NOT NULL", False),
            ("opt_f2_precision", "float", "DOUBLE PRECISION NOT NULL", False),
            ("opt_f2_recall", "float", "DOUBLE PRECISION NOT NULL", False),
        ),
    ),
    "dtw_trajectory_features": _make_analytics_spec(
        "dtw_trajectory_features",
        ("country", "year"),
        (
            ("country", "str", "VARCHAR(3) NOT NULL", False),
            ("year", "int", "INTEGER NOT NULL", False),
            ("mean_density", "float", "DOUBLE PRECISION NOT NULL", False),
            ("rd_intensity", "float", "DOUBLE PRECISION NOT NULL", False),
            ("active_products", "int", "INTEGER NOT NULL", False),
            ("mean_density_norm", "float", "DOUBLE PRECISION NOT NULL", False),
            ("rd_intensity_norm", "float", "DOUBLE PRECISION NOT NULL", False),
            ("active_products_norm", "float", "DOUBLE PRECISION NOT NULL", False),
        ),
    ),
    "dtw_pairwise_distances": _make_analytics_spec(
        "dtw_pairwise_distances",
        ("country_i", "country_j"),
        (
            ("country_i", "str", "VARCHAR(3) NOT NULL", False),
            ("country_j", "str", "VARCHAR(3) NOT NULL", False),
            ("dtw_distance", "float", "DOUBLE PRECISION NOT NULL", False),
            ("window_size", "int", "INTEGER NOT NULL", False),
        ),
    ),
    "dtw_run_clusters": _make_analytics_spec(
        "dtw_run_clusters",
        ("country",),
        (
            ("country", "str", "VARCHAR(3) NOT NULL", False),
            ("cluster_id", "int", "INTEGER NOT NULL", False),
            ("is_medoid", "int", "SMALLINT NOT NULL", False),
            ("cophenetic_correlation", "float", "DOUBLE PRECISION NOT NULL", False),
            ("pam_loss", "float", "DOUBLE PRECISION NOT NULL", False),
            ("pam_medoids_json", "json", "JSONB NOT NULL", False),
        ),
    ),
}


def get_analytics_spec(table_id: str) -> AnalyticsTableSpec:
    if table_id not in ANALYTICS_TABLE_SPECS:
        raise ValueError(f"Unsupported analytics table '{table_id}'. Expected one of: {sorted(ANALYTICS_TABLE_SPECS)}")
    return ANALYTICS_TABLE_SPECS[table_id]

def _serialize_json_cell(val: Any) -> str:
    if isinstance(val, str):
        parsed = json.loads(val)
        return json.dumps(parsed, sort_keys=True)
    return json.dumps(val if val is not None else {}, sort_keys=True)

def normalize_analytics_dataframe(table_id: str, df: pd.DataFrame) -> pd.DataFrame:
    spec = get_analytics_spec(table_id)
    out = df.copy(deep=True)
    missing = [col for col in spec.columns if col not in out.columns]
    if missing:
        raise ValueError(f"Analytics table '{table_id}' missing required columns: {missing}")

    out = out[list(spec.columns)].copy(deep=True)
    for col in spec.string_columns:
        if col == "product_code":
            out[col] = normalize_product_code_series(out[col])
        elif col in {"country", "country_i", "country_j"}:
            out[col] = out[col].map(lambda v: "" if pd.isna(v) else str(v).strip().upper())
        else:
            out[col] = out[col].map(lambda v: None if pd.isna(v) else str(v))

    for col in spec.int_columns:
        if out[col].isna().any():
            raise ValueError(f"Analytics table '{table_id}' contains NULL in integer column '{col}'.")
        out[col] = pd.to_numeric(out[col], errors="raise").astype("int64")

    for col in spec.float_columns:
        out[col] = pd.to_numeric(out[col], errors="raise").astype("float64")

    for col in spec.bool_columns:
        if out[col].isna().any():
            raise ValueError(f"Analytics table '{table_id}' contains NULL in boolean column '{col}'.")
        out[col] = out[col].map(lambda v: bool(int(v)) if isinstance(v, (int, float)) else (str(v).strip().lower() in {"1", "true", "t", "yes"} if isinstance(v, str) else bool(v))).astype(bool)

    for col in spec.json_columns:
        out[col] = out[col].map(_serialize_json_cell)

    return out

def validate_analytics_dataframe(table_id: str, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Analytics table '{table_id}' must be a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError(f"Analytics table '{table_id}' is empty (0 rows); refusing to overwrite persisted results.")

    spec = get_analytics_spec(table_id)
    normalized = normalize_analytics_dataframe(table_id, df)

    for col in spec.columns:
        if col in spec.nullable_columns:
            continue
        if col in spec.string_columns:
            if (normalized[col].isna() | (normalized[col].astype(str).str.strip() == "")).any():
                raise ValueError(f"Analytics table '{table_id}' has NULL/empty values in required column '{col}'.")
        elif normalized[col].isna().any():
            raise ValueError(f"Analytics table '{table_id}' has NULL values in non-nullable column '{col}'.")

    if table_id == "ml_predictions":
        oof_bad = (normalized["split_type"] == "oof") & (normalized["year"] >= 2019)
        test_bad = (normalized["split_type"] == "test") & (normalized["year"] < 2019)
        if oof_bad.any() or test_bad.any():
            raise ValueError("Temporal leakage guard triggered on 'ml_predictions': OOF must be < 2019 and test must be >= 2019.")

    dup_mask = normalized.duplicated(subset=list(spec.pk_columns), keep=False)
    if dup_mask.any():
        sample = normalized.loc[dup_mask, list(spec.pk_columns)].drop_duplicates().head(5).to_dict(orient="records")
        raise ValueError(f"Analytics table '{table_id}' contains {int(dup_mask.sum())} duplicate PK rows on {spec.pk_columns}: {sample}")

    checksum = compute_dataframe_sha256(normalized, spec.pk_columns)
    schema_sig = ",".join(f"{c}:{normalized[c].dtype}" for c in spec.columns)
    stats = {
        "table_id": table_id,
        "table_name": spec.table_name,
        "row_count": int(len(normalized)),
        "column_count": int(len(spec.columns)),
        "schema_signature": schema_sig,
        "output_checksum": checksum,
    }
    return normalized, stats

def filter_analytics_dataframe(table_id: str, df: pd.DataFrame, filters: Optional[Mapping[str, Any]] = None, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    spec = get_analytics_spec(table_id)
    out = normalize_analytics_dataframe(table_id, df)
    projected = validate_requested_columns(columns, spec.columns, table_id)

    if filters:
        for col, val in filters.items():
            validate_sql_identifier(col, "filter column")
            if col not in spec.columns:
                raise ValueError(f"Unsupported filter column '{col}' for analytics table '{table_id}'.")
            if isinstance(val, (list, tuple, set)):
                vals = list(val)
                if not vals:
                    return out.iloc[0:0][projected if projected is not None else list(spec.columns)].copy(deep=True)
                out = out[out[col].isin(vals)]
            elif val is None:
                out = out[out[col].isna()]
            else:
                out = out[out[col] == val]

    out = out.sort_values(list(spec.default_order_by), kind="mergesort").reset_index(drop=True)
    if projected is not None:
        out = out[projected]
    return out.copy(deep=True)
