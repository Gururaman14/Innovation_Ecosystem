from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import numpy as np
import pandas as pd

SCHEMA_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

WDI_VARIABLE_COLUMNS: Tuple[str, ...] = (
    "fdi",
    "fixed_broadband",
    "gdp_current_usd",
    "government_education",
    "hightech_exports",
    "internet_users",
    "manufacturing_value_added",
    "merchandise_exports_total",
    "patent_nonresident",
    "patent_resident",
    "population_total",
    "rd_expenditure",
    "researchers_rd",
    "scientific_publications",
    "tertiary_enrolment",
    "trade_openness",
)

WDI_LAG2_COLUMNS: Tuple[str, ...] = tuple(f"{col}_lag2" for col in WDI_VARIABLE_COLUMNS)

COMTRADE_DEFAULT_COLUMNS: Tuple[str, ...] = (
    "reporter_code",
    "period",
    "ref_year",
    "cmd_code",
    "flow_code",
    "partner_code",
    "partner2_code",
    "customs_code",
    "mot_code",
    "is_total",
    "primary_value",
    "fob_value",
    "cif_value",
)

COMTRADE_ALLOWED_COLUMNS: Tuple[str, ...] = COMTRADE_DEFAULT_COLUMNS + (
    "type_code",
    "freq_code",
    "ref_period_id",
    "ref_month",
    "classification_code",
    "classification_search_code",
    "is_original_classification",
    "mos_code",
    "qty_unit_code",
    "qty",
    "is_qty_estimated",
    "alt_qty_unit_code",
    "alt_qty",
    "is_alt_qty_estimated",
    "net_wgt",
    "is_net_wgt_estimated",
    "gross_wgt",
    "is_gross_wgt_estimated",
    "legacy_estimation_flag",
    "is_reported",
    "is_aggregate",
    "raw_payload",
    "source_filename",
    "source_file_sha256",
    "batch_reporter_code",
    "batch_period",
    "batch_record_count",
    "retrieved_utc",
)

WDI_LONG_COLUMNS: Tuple[str, ...] = ("country_code", "country", "year", "variable", "indicator", "value")

COUNTRY_REFERENCE_COLUMNS: Tuple[str, ...] = (
    "country",
    "iso3",
    "reporter_code",
    "region",
    "economic_group",
    "sample_status",
    "notes",
)

PRODUCT_REFERENCE_COLUMNS: Tuple[str, ...] = (
    "product_code",
    "product_name",
    "category",
    "is_target",
    "hs4_code",
    "hs4_description",
    "sector",
    "is_target_product",
)

INDICATOR_DICTIONARY_COLUMNS: Tuple[str, ...] = (
    "variable",
    "indicator_code",
    "source",
    "unit",
    "domain",
    "alignment",
    "description",
    "unresolved_notes",
)


@dataclass(frozen=True)
class ResearchTableSpec:
    dataset_id: str
    table_name: str
    pk_columns: Tuple[str, ...]
    columns: Tuple[str, ...]
    nullable_columns: frozenset[str]
    string_columns: frozenset[str]
    int_columns: frozenset[str]
    float_columns: frozenset[str]
    default_order_by: Tuple[str, ...]
    sql_to_df_names: Mapping[str, str]
    df_to_sql_names: Mapping[str, str]
    sql_types: Mapping[str, str]

def _make_table_spec(dataset_id: str, table_name: str, columns: Tuple[str, ...], nullable_columns: Sequence[str], string_columns: Sequence[str], int_columns: Sequence[str], float_columns: Sequence[str], default_order_by: Tuple[str, ...], sql_types: Mapping[str, str]) -> ResearchTableSpec:
    sql_to_df = {"trade_status": "Trade_Status"}
    df_to_sql = {"Trade_Status": "trade_status"}
    return ResearchTableSpec(
        dataset_id=dataset_id,
        table_name=table_name,
        pk_columns=("country", "year", "product_code"),
        columns=columns,
        nullable_columns=frozenset(nullable_columns),
        string_columns=frozenset(string_columns),
        int_columns=frozenset(int_columns),
        float_columns=frozenset(float_columns),
        default_order_by=default_order_by,
        sql_to_df_names=sql_to_df,
        df_to_sql_names=df_to_sql,
        sql_types=dict(sql_types),
    )

_LAYER_A_BASE_COLUMNS: Tuple[str, ...] = (
    "country",
    "year",
    "product_code",
    "export_value_usd",
    "Trade_Status",
    "total_merchandise_exports_usd",
    "product_name",
    "category",
    "is_target",
    "rca",
    "capability",
)

_COMMON_SQL_TYPES: Dict[str, str] = {
    "country": "VARCHAR(3) NOT NULL",
    "year": "INTEGER NOT NULL",
    "product_code": "VARCHAR(16) NOT NULL",
    "export_value_usd": "DOUBLE PRECISION NOT NULL",
    "trade_status": "VARCHAR(32) NOT NULL",
    "total_merchandise_exports_usd": "DOUBLE PRECISION NOT NULL",
    "product_name": "VARCHAR(255) NOT NULL",
    "category": "VARCHAR(100) NOT NULL",
    "sector": "VARCHAR(100) NOT NULL",
    "is_target": "SMALLINT NOT NULL",
    "rca": "DOUBLE PRECISION",
    "capability": "DOUBLE PRECISION",
    "density": "DOUBLE PRECISION NOT NULL",
    "density_lag2": "DOUBLE PRECISION",
    "lagged_density": "DOUBLE PRECISION",
    "capability_lag2": "DOUBLE PRECISION",
    "product_entry": "DOUBLE PRECISION",
    "log_export_value": "DOUBLE PRECISION NOT NULL",
    **{col: "DOUBLE PRECISION" for col in WDI_LAG2_COLUMNS},
}

RESEARCH_TABLE_SPECS: Dict[str, ResearchTableSpec] = {
    "layer_a_capability_panel": _make_table_spec(
        dataset_id="layer_a_capability_panel",
        table_name="layer_a_capability_panel",
        columns=_LAYER_A_BASE_COLUMNS,
        nullable_columns=("rca", "capability"),
        string_columns=("country", "product_code", "Trade_Status", "product_name", "category"),
        int_columns=("year", "is_target"),
        float_columns=("export_value_usd", "total_merchandise_exports_usd", "rca", "capability"),
        default_order_by=("country", "year", "product_code"),
        sql_types={k: _COMMON_SQL_TYPES[df_to_sql] for df_to_sql, k in [
            ("country", "country"),
            ("year", "year"),
            ("product_code", "product_code"),
            ("export_value_usd", "export_value_usd"),
            ("trade_status", "trade_status"),
            ("total_merchandise_exports_usd", "total_merchandise_exports_usd"),
            ("product_name", "product_name"),
            ("category", "category"),
            ("is_target", "is_target"),
            ("rca", "rca"),
            ("capability", "capability"),
        ]},
    ),
    "layer_a_gravity_panel": _make_table_spec(
        dataset_id="layer_a_gravity_panel",
        table_name="layer_a_gravity_panel",
        columns=_LAYER_A_BASE_COLUMNS + ("density_lag2", "lagged_density") + WDI_LAG2_COLUMNS + ("log_export_value",),
        nullable_columns=("rca", "capability", "density_lag2", "lagged_density") + WDI_LAG2_COLUMNS,
        string_columns=("country", "product_code", "Trade_Status", "product_name", "category"),
        int_columns=("year", "is_target"),
        float_columns=("export_value_usd", "total_merchandise_exports_usd", "rca", "capability", "density_lag2", "lagged_density", "log_export_value") + WDI_LAG2_COLUMNS,
        default_order_by=("country", "product_code", "year"),
        sql_types={
            (c if c != "Trade_Status" else "trade_status"): _COMMON_SQL_TYPES[c if c != "Trade_Status" else "trade_status"]
            for c in (_LAYER_A_BASE_COLUMNS + ("density_lag2", "lagged_density") + WDI_LAG2_COLUMNS + ("log_export_value",))
        },
    ),
    "loco_density_all_years": _make_table_spec(
        dataset_id="loco_density_all_years",
        table_name="loco_density_all_years",
        columns=("country", "year", "product_code", "density"),
        nullable_columns=(),
        string_columns=("country", "product_code"),
        int_columns=("year",),
        float_columns=("density",),
        default_order_by=("country", "year", "product_code"),
        sql_types={
            "country": _COMMON_SQL_TYPES["country"],
            "year": _COMMON_SQL_TYPES["year"],
            "product_code": _COMMON_SQL_TYPES["product_code"],
            "density": _COMMON_SQL_TYPES["density"],
        },
    ),
    "layer_b_target_panel": _make_table_spec(
        dataset_id="layer_b_target_panel",
        table_name="layer_b_target_panel",
        columns=(
            "country",
            "year",
            "product_code",
            "export_value_usd",
            "Trade_Status",
            "total_merchandise_exports_usd",
            "product_name",
            "sector",
            "is_target",
            "rca",
            "capability",
            "density_lag2",
            "lagged_density",
            "capability_lag2",
            "product_entry",
        )
        + WDI_LAG2_COLUMNS,
        nullable_columns=("rca", "capability", "density_lag2", "lagged_density", "capability_lag2", "product_entry") + WDI_LAG2_COLUMNS,
        string_columns=("country", "product_code", "Trade_Status", "product_name", "sector"),
        int_columns=("year", "is_target"),
        float_columns=(
            "export_value_usd",
            "total_merchandise_exports_usd",
            "rca",
            "capability",
            "density_lag2",
            "lagged_density",
            "capability_lag2",
            "product_entry",
        )
        + WDI_LAG2_COLUMNS,
        default_order_by=("country", "year", "product_code"),
        sql_types={
            (c if c != "Trade_Status" else "trade_status"): _COMMON_SQL_TYPES[c if c != "Trade_Status" else "trade_status"]
            for c in (
                (
                    "country",
                    "year",
                    "product_code",
                    "export_value_usd",
                    "Trade_Status",
                    "total_merchandise_exports_usd",
                    "product_name",
                    "sector",
                    "is_target",
                    "rca",
                    "capability",
                    "density_lag2",
                    "lagged_density",
                    "capability_lag2",
                    "product_entry",
                )
                + WDI_LAG2_COLUMNS
            )
        },
    ),
}

RAW_DATASET_ALLOWLIST = frozenset(
    {
        "comtrade_annual_exports",
        "wdi_indicators_long",
        "wdi_raw_wide",
        "indicator_dictionary",
        "country_reference",
        "product_reference",
    }
)


def validate_sql_identifier(identifier: str, label: str = "identifier") -> str:
    if not isinstance(identifier, str) or not SCHEMA_IDENT_RE.match(identifier):
        raise ValueError(f"Unsafe SQL {label}: {identifier!r}")
    return identifier

def normalize_product_code_series(series: pd.Series) -> pd.Series:
    def _fmt(val: Any) -> str:
        if pd.isna(val):
            return ""
        if isinstance(val, (int, np.integer)):
            text = str(int(val))
        elif isinstance(val, (float, np.floating)):
            text = str(int(val)) if float(val).is_integer() else str(val).strip()
        else:
            text = str(val).strip()
            if text.endswith(".0") and text[:-2].isdigit():
                text = text[:-2]
        if text.isdigit() and len(text) < 4:
            return text.zfill(4)
        return text

    return series.map(_fmt)

def get_table_spec(dataset_id: str) -> ResearchTableSpec:
    if dataset_id not in RESEARCH_TABLE_SPECS:
        raise ValueError(
            f"Unsupported research dataset '{dataset_id}'. Expected one of: {sorted(RESEARCH_TABLE_SPECS)}"
        )
    return RESEARCH_TABLE_SPECS[dataset_id]

def normalize_research_dataframe(dataset_id: str, df: pd.DataFrame) -> pd.DataFrame:
    spec = get_table_spec(dataset_id)
    out = df.copy(deep=True)
    if "trade_status" in out.columns and "Trade_Status" not in out.columns:
        out = out.rename(columns={"trade_status": "Trade_Status"})

    missing = [col for col in spec.columns if col not in out.columns]
    if missing:
        raise ValueError(f"Dataset '{dataset_id}' missing required columns: {missing}")

    out = out[list(spec.columns)].copy(deep=True)

    for col in spec.string_columns:
        if col == "product_code":
            out[col] = normalize_product_code_series(out[col])
        elif col == "country":
            out[col] = out[col].map(lambda v: "" if pd.isna(v) else str(v).strip().upper())
        else:
            out[col] = out[col].map(lambda v: None if pd.isna(v) else str(v))

    for col in spec.int_columns:
        if out[col].isna().any():
            raise ValueError(f"Dataset '{dataset_id}' contains NULL in required integer column '{col}'.")
        numeric_vals = pd.to_numeric(out[col], errors="raise")
        out[col] = numeric_vals.astype("int64")

    for col in spec.float_columns:
        out[col] = pd.to_numeric(out[col], errors="raise").astype("float64")

    return out

def compute_dataframe_sha256(df: pd.DataFrame, pk_columns: Sequence[str]) -> str:
    sorted_df = df.sort_values(list(pk_columns), kind="mergesort").reset_index(drop=True)
    payload = sorted_df.to_csv(index=False, na_rep="__NULL__", lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest().lower()

def validate_research_dataframe(dataset_id: str, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Dataset '{dataset_id}' must be a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError(f"Dataset '{dataset_id}' is empty (0 rows); refusing to overwrite persisted dataset.")

    spec = get_table_spec(dataset_id)
    normalized = normalize_research_dataframe(dataset_id, df)

    for col in spec.columns:
        if col in spec.string_columns and col not in spec.nullable_columns:
            empty_mask = normalized[col].isna() | (normalized[col].astype(str).str.strip() == "")
            if empty_mask.any():
                raise ValueError(f"Dataset '{dataset_id}' has NULL/empty values in required column '{col}'.")
        elif col not in spec.nullable_columns:
            if normalized[col].isna().any():
                raise ValueError(f"Dataset '{dataset_id}' has NULL values in non-nullable column '{col}'.")

    bad_country = normalized["country"].astype(str).str.len() != 3
    if bad_country.any():
        raise ValueError(f"Dataset '{dataset_id}' contains invalid 3-letter ISO3 country code(s).")

    if "is_target" in normalized.columns:
        bad_target = ~normalized["is_target"].isin([0, 1])
        if bad_target.any():
            raise ValueError(f"Dataset '{dataset_id}' contains invalid is_target values outside {{0, 1}}.")

    dup_mask = normalized.duplicated(subset=list(spec.pk_columns), keep=False)
    if dup_mask.any():
        sample_dups = (
            normalized.loc[dup_mask, list(spec.pk_columns)]
            .drop_duplicates()
            .head(5)
            .to_dict(orient="records")
        )
        raise ValueError(
            f"Dataset '{dataset_id}' contains {int(dup_mask.sum())} duplicate primary key rows "
            f"on {spec.pk_columns}; sample={sample_dups}"
        )

    checksum = compute_dataframe_sha256(normalized, spec.pk_columns)
    schema_sig = ",".join(f"{c}:{normalized[c].dtype}" for c in spec.columns)
    stats: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "table_name": spec.table_name,
        "row_count": int(len(normalized)),
        "column_count": int(len(spec.columns)),
        "schema_signature": schema_sig,
        "output_checksum": checksum,
    }
    return normalized, stats

def validate_requested_columns(columns: Optional[Sequence[str]], allowed_columns: Sequence[str], dataset_label: str) -> Optional[List[str]]:
    if columns is None:
        return None
    col_list = list(columns)
    if not col_list:
        raise ValueError(f"Requested column projection for '{dataset_label}' cannot be empty.")
    allowed_set = set(allowed_columns)
    unknown = [c for c in col_list if c not in allowed_set]
    if unknown:
        raise ValueError(
            f"Requested unknown column(s) {unknown} for '{dataset_label}'. "
            f"Allowed columns: {list(allowed_columns)}"
        )
    return col_list

def project_and_filter_dataframe(df: pd.DataFrame, *, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, allowed_columns: Optional[Sequence[str]] = None, order_by: Optional[Sequence[str]] = None, country_col: str = "country", dataset_label: str = "dataset") -> pd.DataFrame:
    if year is not None and years is not None:
        raise ValueError("Specify either 'year' or 'years', not both.")

    allowed = list(allowed_columns) if allowed_columns is not None else list(df.columns)
    projected_cols = validate_requested_columns(columns, allowed, dataset_label)

    out = df
    if year is not None:
        out = out[out["year"].astype("int64") == int(year)]
    elif years is not None:
        year_set = {int(y) for y in years}
        out = out[out["year"].astype("int64").isin(year_set)]

    if countries is not None:
        country_set = {str(c).strip().upper() for c in countries}
        out = out[out[country_col].astype(str).str.upper().isin(country_set)]

    if order_by:
        sort_cols = [c for c in order_by if c in out.columns]
        if sort_cols:
            out = out.sort_values(sort_cols, kind="mergesort")

    out = out.reset_index(drop=True)
    if projected_cols is not None:
        out = out[projected_cols]

    return out.copy(deep=True)

def pivot_wdi_long_to_wide(df_long: pd.DataFrame, variables: Optional[Sequence[str]] = None) -> pd.DataFrame:
    required = {"country_code", "country", "year", "variable", "value"}
    missing = required - set(df_long.columns)
    if missing:
        raise ValueError(f"Long WDI DataFrame missing required columns: {sorted(missing)}")

    working = df_long.copy(deep=True)
    if variables is not None:
        var_list = list(variables)
        working = working[working["variable"].isin(var_list)]
    else:
        var_list = sorted(set(working["variable"].dropna().astype(str)).union(WDI_VARIABLE_COLUMNS))

    if working.empty:
        return pd.DataFrame(columns=["country_code", "country", "year"] + var_list)

    dup_keys = working.duplicated(subset=["country_code", "year", "variable"], keep=False)
    if dup_keys.any():
        raise ValueError("Duplicate (country_code, year, variable) rows encountered while pivoting WDI long data.")

    wide = working.pivot(
        index=["country_code", "country", "year"],
        columns="variable",
        values="value",
    ).reset_index()
    wide.columns.name = None

    for var in var_list:
        if var not in wide.columns:
            wide[var] = np.nan

    ordered_vars = list(variables) if variables is not None else sorted(
        c for c in wide.columns if c not in {"country_code", "country", "year"}
    )
    wide = wide[["country_code", "country", "year"] + ordered_vars]
    wide["year"] = pd.to_numeric(wide["year"], errors="raise").astype("int64")
    for col in ordered_vars:
        wide[col] = pd.to_numeric(wide[col], errors="coerce").astype("float64")
    return wide.sort_values(["country_code", "year"], kind="mergesort").reset_index(drop=True)

def filter_layer_b_at_risk_complete(df_b: pd.DataFrame, *, year: Optional[int] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
    spec = get_table_spec("layer_b_target_panel")
    mask = (
        (df_b["capability_lag2"] == 0.0)
        & df_b["product_entry"].notna()
        & df_b["lagged_density"].notna()
        & df_b["rd_expenditure_lag2"].notna()
    )
    filtered = df_b.loc[mask].copy(deep=True)
    return project_and_filter_dataframe(
        filtered,
        year=year,
        countries=countries,
        columns=columns,
        allowed_columns=spec.columns,
        order_by=spec.default_order_by,
        dataset_label="layer_b_at_risk_complete",
    )

def chunk_dataframe(df: pd.DataFrame, chunk_size: int) -> Iterator[pd.DataFrame]:
    if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")
    if df.empty:
        return
    for start in range(0, len(df), chunk_size):
        yield df.iloc[start : start + chunk_size].copy(deep=True)

@runtime_checkable
class ResearchRepository(Protocol):
    def get_raw_comtrade(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, reporter_codes: Optional[Sequence[int]] = None, flow_codes: Optional[Sequence[str]] = None, partner_codes: Optional[Sequence[int]] = None, include_total: bool = True, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        ...

    def get_raw_wdi_long(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, country_codes: Optional[Sequence[str]] = None, variables: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        ...

    def get_raw_wdi_wide(self, years: Optional[Sequence[int]] = None, country_codes: Optional[Sequence[str]] = None, variables: Optional[Sequence[str]] = None) -> pd.DataFrame:
        ...

    def get_country_reference(self) -> pd.DataFrame:
        ...

    def get_product_reference(self) -> pd.DataFrame:
        ...

    def get_indicator_dictionary(self) -> pd.DataFrame:
        ...

    def get_layer_a_capability_panel(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        ...

    def save_layer_a_capability_panel(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        ...

    def get_layer_a_gravity_panel(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        ...

    def save_layer_a_gravity_panel(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        ...

    def get_loco_density(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        ...

    def save_loco_density(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        ...

    def get_layer_b_target_panel(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        ...

    def save_layer_b_target_panel(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        ...

    def get_layer_b_at_risk_complete(self, year: Optional[int] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
        ...

    def dataset_exists(self, dataset_id: str) -> bool:
        ...

    def get_dataset_metadata(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        ...

    def start_pipeline_run(self, pipeline_name: str, *, run_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None) -> str:
        ...

    def finish_pipeline_run(self, run_id: str, status: str, *, stage_summary: Optional[Dict[str, Any]] = None, error_message: Optional[str] = None) -> None:
        ...

    def start_model_run(self, stage_name: str, model_family: str, *, run_id: Optional[str] = None, model_run_id: Optional[str] = None, source_dataset_id: str = "", source_version_id: Optional[str] = None, source_checksum: Optional[str] = None, config: Optional[Dict[str, Any]] = None) -> str:
        ...

    def finish_model_run(self, model_run_id: str, status: str, *, metrics: Optional[Dict[str, Any]] = None, error_message: Optional[str] = None, activate: bool = True) -> None:
        ...

    def save_analytics_bundle(self, *, stage_name: str, model_family: str, tables: Mapping[str, pd.DataFrame], run_id: Optional[str] = None, model_run_id: Optional[str] = None, source_dataset_id: str = "", source_version_id: Optional[str] = None, source_checksum: Optional[str] = None, config: Optional[Dict[str, Any]] = None, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
        ...

    def get_analytics_table(self, table_id: str, *, filters: Optional[Mapping[str, Any]] = None, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
        ...

    def analytics_table_exists(self, table_id: str) -> bool:
        ...

    def get_frozen_threshold_artifact(self, artifact_id: str = "frozen_threshold_selection") -> Dict[str, Any]:
        ...
