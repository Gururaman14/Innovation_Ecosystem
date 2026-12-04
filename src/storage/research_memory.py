from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, Optional, Sequence, Union

import pandas as pd

from .analytics_store import LocalAnalyticsStorageMixin
from .research_interface import (
    COMTRADE_ALLOWED_COLUMNS,
    COMTRADE_DEFAULT_COLUMNS,
    COUNTRY_REFERENCE_COLUMNS,
    INDICATOR_DICTIONARY_COLUMNS,
    PRODUCT_REFERENCE_COLUMNS,
    WDI_LONG_COLUMNS,
    chunk_dataframe,
    filter_layer_b_at_risk_complete,
    get_table_spec,
    normalize_product_code_series,
    normalize_research_dataframe,
    pivot_wdi_long_to_wide,
    project_and_filter_dataframe,
    validate_requested_columns,
    validate_research_dataframe,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _filter_raw_comtrade_df(df: pd.DataFrame, *, year: Optional[int] = None, years: Optional[Sequence[int]] = None, reporter_codes: Optional[Sequence[int]] = None, flow_codes: Optional[Sequence[str]] = None, partner_codes: Optional[Sequence[int]] = None, include_total: bool = True, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
    if year is not None and years is not None:
        raise ValueError("Specify either 'year' or 'years', not both.")

    selected_cols = validate_requested_columns(
        columns, COMTRADE_ALLOWED_COLUMNS, "comtrade_annual_exports"
    )
    out = df.copy(deep=True)
    if not out.empty:
        if "ref_year" not in out.columns and "period" in out.columns:
            out["ref_year"] = pd.to_numeric(out["period"].astype(str).str[:4], errors="raise").astype("int64")
        if "is_total" not in out.columns and "cmd_code" in out.columns:
            out["is_total"] = out["cmd_code"].astype(str) == "TOTAL"

        if year is not None:
            out = out[out["period"].astype(str).str[:4].astype("int64") == int(year)]
        elif years is not None:
            year_set = {int(y) for y in years}
            out = out[out["period"].astype(str).str[:4].astype("int64").isin(year_set)]

        if reporter_codes is not None:
            rep_set = {int(r) for r in reporter_codes}
            out = out[out["reporter_code"].astype("int64").isin(rep_set)]

        if flow_codes is not None:
            flow_set = {str(f).strip() for f in flow_codes}
            out = out[out["flow_code"].astype(str).isin(flow_set)]

        if partner_codes is not None:
            part_set = {int(p) for p in partner_codes}
            out = out[out["partner_code"].astype("int64").isin(part_set)]

        if not include_total:
            out = out[~out["is_total"].astype(bool)]

        order_cols = [
            c
            for c in (
                "reporter_code",
                "period",
                "cmd_code",
                "flow_code",
                "partner_code",
                "partner2_code",
                "customs_code",
                "mot_code",
            )
            if c in out.columns
        ]
        if order_cols:
            out = out.sort_values(order_cols, kind="mergesort")

    out = out.reset_index(drop=True)
    target_cols = selected_cols if selected_cols is not None else [c for c in COMTRADE_DEFAULT_COLUMNS if c in out.columns]
    missing = [c for c in target_cols if c not in out.columns]
    if missing:
        raise ValueError(f"Comtrade dataset missing requested column(s): {missing}")
    out = out[target_cols].copy(deep=True)
    if chunk_size is not None:
        return chunk_dataframe(out, chunk_size)
    return out

def _filter_raw_wdi_long_df(df: pd.DataFrame, *, year: Optional[int] = None, years: Optional[Sequence[int]] = None, country_codes: Optional[Sequence[str]] = None, variables: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
    if year is not None and years is not None:
        raise ValueError("Specify either 'year' or 'years', not both.")

    selected_cols = validate_requested_columns(columns, WDI_LONG_COLUMNS, "wdi_indicators_long")
    out = df.copy(deep=True)
    if not out.empty:
        if year is not None:
            out = out[out["year"].astype("int64") == int(year)]
        elif years is not None:
            year_set = {int(y) for y in years}
            out = out[out["year"].astype("int64").isin(year_set)]
        if country_codes is not None:
            c_set = {str(c).strip().upper() for c in country_codes}
            out = out[out["country_code"].astype(str).str.upper().isin(c_set)]
        if variables is not None:
            v_set = set(variables)
            out = out[out["variable"].astype(str).isin(v_set)]
        out["year"] = pd.to_numeric(out["year"], errors="raise").astype("int64")
        out["value"] = pd.to_numeric(out["value"], errors="coerce").astype("float64")
        out = out.sort_values(["country_code", "year", "variable"], kind="mergesort")

    out = out.reset_index(drop=True)
    target_cols = selected_cols if selected_cols is not None else list(WDI_LONG_COLUMNS)
    out = out[[c for c in target_cols if c in out.columns]].copy(deep=True)
    if chunk_size is not None:
        return chunk_dataframe(out, chunk_size)
    return out

class _BaseLocalResearchRepository(LocalAnalyticsStorageMixin):
    backend_name: str = "memory"

    def __init__(self) -> None:
        self._runs: Dict[str, Dict[str, Any]] = {}
        self._registry: Dict[str, Dict[str, Any]] = {}
        self._version_seq: Dict[str, int] = {}
        self._ensure_analytics_state()

    def _read_raw_table(self, name: str) -> pd.DataFrame:
        raise NotImplementedError

    def _read_research_table(self, dataset_id: str) -> pd.DataFrame:
        raise NotImplementedError

    def _write_research_table(self, dataset_id: str, df: pd.DataFrame, stats: Dict[str, Any]) -> None:
        raise NotImplementedError

    def _read_research_filtered(self, dataset_id: str, *, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        spec = get_table_spec(dataset_id)
        df = self._read_research_table(dataset_id)
        df = normalize_research_dataframe(dataset_id, df)
        filtered = project_and_filter_dataframe(
            df,
            year=year,
            years=years,
            countries=countries,
            columns=columns,
            allowed_columns=spec.columns,
            order_by=spec.default_order_by,
            dataset_label=dataset_id,
        )
        if chunk_size is not None:
            return chunk_dataframe(filtered, chunk_size)
        return filtered

    def _save_research_table(self, dataset_id: str, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        validated_df, stats = validate_research_dataframe(dataset_id, df)
        active_run_id = run_id or self.start_pipeline_run(
            f"save_{dataset_id}",
            source_checksums=source_checksums,
        )
        self._version_seq[dataset_id] = self._version_seq.get(dataset_id, 0) + 1
        resolved_version = version_id or f"v{self._version_seq[dataset_id]:06d}-{active_run_id[:8]}"

        self._write_research_table(dataset_id, validated_df, stats)
        now = _utc_now_iso()
        metadata = {
            "dataset_id": dataset_id,
            "version_id": resolved_version,
            "table_name": stats["table_name"],
            "run_id": active_run_id,
            "row_count": stats["row_count"],
            "column_count": stats["column_count"],
            "schema_signature": stats["schema_signature"],
            "source_checksums": dict(source_checksums or {}),
            "output_checksum": stats["output_checksum"],
            "is_active": True,
            "status": "PUBLISHED",
            "published_utc": now,
            "notes": notes,
        }
        self._registry[dataset_id] = metadata
        if run_id is None:
            self.finish_pipeline_run(
                active_run_id,
                "SUCCEEDED",
                stage_summary={dataset_id: {"row_count": stats["row_count"], "version_id": resolved_version}},
            )
        return dict(metadata)

    def get_layer_a_capability_panel(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        return self._read_research_filtered(
            "layer_a_capability_panel",
            year=year,
            years=years,
            countries=countries,
            columns=columns,
            chunk_size=chunk_size,
        )

    def save_layer_a_capability_panel(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        return self._save_research_table(
            "layer_a_capability_panel",
            df,
            run_id=run_id,
            version_id=version_id,
            source_checksums=source_checksums,
            notes=notes,
        )

    def get_layer_a_gravity_panel(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        return self._read_research_filtered(
            "layer_a_gravity_panel",
            year=year,
            years=years,
            countries=countries,
            columns=columns,
            chunk_size=chunk_size,
        )

    def save_layer_a_gravity_panel(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        return self._save_research_table(
            "layer_a_gravity_panel",
            df,
            run_id=run_id,
            version_id=version_id,
            source_checksums=source_checksums,
            notes=notes,
        )

    def get_loco_density(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        return self._read_research_filtered(
            "loco_density_all_years",
            year=year,
            years=years,
            countries=countries,
            columns=columns,
            chunk_size=chunk_size,
        )

    def save_loco_density(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        return self._save_research_table(
            "loco_density_all_years",
            df,
            run_id=run_id,
            version_id=version_id,
            source_checksums=source_checksums,
            notes=notes,
        )

    def get_layer_b_target_panel(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        return self._read_research_filtered(
            "layer_b_target_panel",
            year=year,
            years=years,
            countries=countries,
            columns=columns,
            chunk_size=chunk_size,
        )

    def save_layer_b_target_panel(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        return self._save_research_table(
            "layer_b_target_panel",
            df,
            run_id=run_id,
            version_id=version_id,
            source_checksums=source_checksums,
            notes=notes,
        )

    def start_pipeline_run(self, pipeline_name: str, *, run_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None) -> str:
        resolved = run_id or uuid.uuid4().hex[:16]
        self._runs[resolved] = {
            "run_id": resolved,
            "pipeline_name": pipeline_name,
            "backend": self.backend_name,
            "status": "RUNNING",
            "source_checksums": dict(source_checksums or {}),
            "stage_summary": {},
            "started_utc": _utc_now_iso(),
            "completed_utc": None,
            "error_message": None,
        }
        return resolved

    def finish_pipeline_run(self, run_id: str, status: str, *, stage_summary: Optional[Dict[str, Any]] = None, error_message: Optional[str] = None) -> None:
        if status not in {"RUNNING", "SUCCEEDED", "FAILED", "ROLLED_BACK"}:
            raise ValueError(f"Unsupported pipeline run status: {status!r}")
        entry = self._runs.setdefault(
            run_id,
            {
                "run_id": run_id,
                "pipeline_name": "unknown",
                "backend": self.backend_name,
                "started_utc": _utc_now_iso(),
            },
        )
        entry["status"] = status
        entry["stage_summary"] = dict(stage_summary or {})
        entry["completed_utc"] = _utc_now_iso()
        entry["error_message"] = error_message

class InMemoryResearchRepository(_BaseLocalResearchRepository):
    backend_name: str = "memory"

    def __init__(self, *, comtrade_annual_exports: Optional[pd.DataFrame] = None, wdi_indicators_long: Optional[pd.DataFrame] = None, wdi_raw_wide: Optional[pd.DataFrame] = None, country_reference: Optional[pd.DataFrame] = None, product_reference: Optional[pd.DataFrame] = None, indicator_dictionary: Optional[pd.DataFrame] = None, layer_a_capability_panel: Optional[pd.DataFrame] = None, layer_a_gravity_panel: Optional[pd.DataFrame] = None, loco_density_all_years: Optional[pd.DataFrame] = None, layer_b_target_panel: Optional[pd.DataFrame] = None, layer_b_at_risk_complete: Optional[pd.DataFrame] = None, frozen_threshold_selection: Optional[Dict[str, Any]] = None, data: Optional[Dict[str, pd.DataFrame]] = None) -> None:
        super().__init__()
        self._tables: Dict[str, pd.DataFrame] = {}
        self._frozen_artifacts: Dict[str, Dict[str, Any]] = {}
        if frozen_threshold_selection is not None:
            self._frozen_artifacts["frozen_threshold_selection"] = frozen_threshold_selection
        initial: Dict[str, Optional[pd.DataFrame]] = {
            "comtrade_annual_exports": comtrade_annual_exports,
            "wdi_indicators_long": wdi_indicators_long,
            "wdi_raw_wide": wdi_raw_wide,
            "country_reference": country_reference,
            "product_reference": product_reference,
            "indicator_dictionary": indicator_dictionary,
            "layer_a_capability_panel": layer_a_capability_panel,
            "layer_a_gravity_panel": layer_a_gravity_panel,
            "loco_density_all_years": loco_density_all_years,
            "layer_b_target_panel": layer_b_target_panel,
            "layer_b_at_risk_complete": layer_b_at_risk_complete,
        }
        if data:
            for k, v in data.items():
                initial[k] = v
        for key, df in initial.items():
            if df is not None:
                self._tables[key] = df.copy(deep=True)

    def _read_raw_table(self, name: str) -> pd.DataFrame:
        if name not in self._tables:
            raise FileNotFoundError(f"Required in-memory raw dataset '{name}' is not configured.")
        return self._tables[name].copy(deep=True)

    def _read_research_table(self, dataset_id: str) -> pd.DataFrame:
        if dataset_id not in self._tables:
            raise FileNotFoundError(f"Required in-memory research dataset '{dataset_id}' is not configured.")
        return self._tables[dataset_id].copy(deep=True)

    def _write_research_table(self, dataset_id: str, df: pd.DataFrame, stats: Dict[str, Any]) -> None:
        self._tables[dataset_id] = df.copy(deep=True)

    def get_raw_comtrade(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, reporter_codes: Optional[Sequence[int]] = None, flow_codes: Optional[Sequence[str]] = None, partner_codes: Optional[Sequence[int]] = None, include_total: bool = True, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        df = self._read_raw_table("comtrade_annual_exports")
        return _filter_raw_comtrade_df(
            df,
            year=year,
            years=years,
            reporter_codes=reporter_codes,
            flow_codes=flow_codes,
            partner_codes=partner_codes,
            include_total=include_total,
            columns=columns,
            chunk_size=chunk_size,
        )

    def get_raw_wdi_long(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, country_codes: Optional[Sequence[str]] = None, variables: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        df = self._read_raw_table("wdi_indicators_long")
        return _filter_raw_wdi_long_df(
            df,
            year=year,
            years=years,
            country_codes=country_codes,
            variables=variables,
            columns=columns,
            chunk_size=chunk_size,
        )

    def get_raw_wdi_wide(self, years: Optional[Sequence[int]] = None, country_codes: Optional[Sequence[str]] = None, variables: Optional[Sequence[str]] = None) -> pd.DataFrame:
        if "wdi_raw_wide" in self._tables:
            df = self._tables["wdi_raw_wide"].copy(deep=True)
            if years is not None:
                df = df[df["year"].astype("int64").isin({int(y) for y in years})]
            if country_codes is not None:
                c_set = {str(c).strip().upper() for c in country_codes}
                df = df[df["country_code"].astype(str).str.upper().isin(c_set)]
            if variables is not None:
                keep_cols = ["country_code", "country", "year"] + list(variables)
                df = df[[c for c in keep_cols if c in df.columns]]
            return df.sort_values(["country_code", "year"], kind="mergesort").reset_index(drop=True)

        df_long = self.get_raw_wdi_long(years=years, country_codes=country_codes, variables=variables)
        return pivot_wdi_long_to_wide(df_long, variables=variables)

    def get_country_reference(self) -> pd.DataFrame:
        df = self._read_raw_table("country_reference")
        return df[[c for c in COUNTRY_REFERENCE_COLUMNS if c in df.columns]].sort_values("iso3").reset_index(drop=True)

    def get_product_reference(self) -> pd.DataFrame:
        df = self._read_raw_table("product_reference")
        for col in ("product_code", "hs4_code"):
            if col in df.columns:
                df[col] = normalize_product_code_series(df[col])
        return df[[c for c in PRODUCT_REFERENCE_COLUMNS if c in df.columns]].sort_values("product_code").reset_index(drop=True)

    def get_indicator_dictionary(self) -> pd.DataFrame:
        df = self._read_raw_table("indicator_dictionary")
        return df[[c for c in INDICATOR_DICTIONARY_COLUMNS if c in df.columns]].sort_values("variable").reset_index(drop=True)

    def get_layer_b_at_risk_complete(self, year: Optional[int] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
        if "layer_b_at_risk_complete" in self._tables:
            spec = get_table_spec("layer_b_target_panel")
            df = normalize_research_dataframe("layer_b_target_panel", self._tables["layer_b_at_risk_complete"])
            return project_and_filter_dataframe(
                df,
                year=year,
                countries=countries,
                columns=columns,
                allowed_columns=spec.columns,
                order_by=spec.default_order_by,
                dataset_label="layer_b_at_risk_complete",
            )
        df_b = self.get_layer_b_target_panel()
        return filter_layer_b_at_risk_complete(df_b, year=year, countries=countries, columns=columns)

    def dataset_exists(self, dataset_id: str) -> bool:
        if dataset_id == "wdi_raw_wide":
            return "wdi_raw_wide" in self._tables or "wdi_indicators_long" in self._tables
        if dataset_id == "layer_b_at_risk_complete":
            return "layer_b_at_risk_complete" in self._tables or "layer_b_target_panel" in self._tables
        return dataset_id in self._tables

    def get_dataset_metadata(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        if dataset_id in self._registry:
            return dict(self._registry[dataset_id])
        if dataset_id in self._tables and dataset_id in {
            "layer_a_capability_panel",
            "layer_a_gravity_panel",
            "loco_density_all_years",
            "layer_b_target_panel",
        }:
            normalized, stats = validate_research_dataframe(dataset_id, self._tables[dataset_id])
            return {**stats, "is_active": True, "status": "PUBLISHED", "version_id": "in-memory"}
        return None
