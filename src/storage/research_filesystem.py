from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from config import DATA_DIR, LAYER_A_PANEL, LAYER_B_PANEL, METADATA_DIR, PROCESSED_DIR, RESULTS_DIR, WDI_RAW_DIR
from src.utils.logger import get_logger

from .research_interface import (
    COMTRADE_DEFAULT_COLUMNS,
    COUNTRY_REFERENCE_COLUMNS,
    INDICATOR_DICTIONARY_COLUMNS,
    PRODUCT_REFERENCE_COLUMNS,
    WDI_LONG_COLUMNS,
    filter_layer_b_at_risk_complete,
    get_table_spec,
    normalize_product_code_series,
    normalize_research_dataframe,
    pivot_wdi_long_to_wide,
    project_and_filter_dataframe,
    validate_research_dataframe,
)
from .research_memory import _BaseLocalResearchRepository, _filter_raw_comtrade_df, _filter_raw_wdi_long_df


def _build_default_paths(base_dir: Optional[Union[str, Path]] = None) -> Dict[str, Path]:
    if base_dir is None:
        return {
            "comtrade_cache_dir": (DATA_DIR / "raw" / "comtrade" / "cache").resolve(),
            "wdi_indicators_long": (WDI_RAW_DIR / "wdi_raw_long.csv").resolve(),
            "wdi_raw_wide": (WDI_RAW_DIR / "wdi_raw_wide.csv").resolve(),
            "country_reference": (METADATA_DIR / "country_list.csv").resolve(),
            "product_reference": (METADATA_DIR / "hs4_product_mapping.csv").resolve(),
            "indicator_dictionary": (METADATA_DIR / "indicator_dictionary.csv").resolve(),
            "layer_a_capability_panel": (PROCESSED_DIR / "layer_a" / "layer_a_capability_panel.csv").resolve(),
            "layer_a_gravity_panel": LAYER_A_PANEL.resolve(),
            "loco_density_all_years": (PROCESSED_DIR / "layer_b" / "loco_density_all_years.csv").resolve(),
            "layer_b_target_panel": (PROCESSED_DIR / "layer_b" / "layer_b_target_panel.csv").resolve(),
            "layer_b_at_risk_complete": LAYER_B_PANEL.resolve(),
        }
    root = Path(base_dir).resolve()
    return {
        "comtrade_cache_dir": root / "data" / "raw" / "comtrade" / "cache",
        "wdi_indicators_long": root / "data" / "raw" / "wdi" / "wdi_raw_long.csv",
        "wdi_raw_wide": root / "data" / "raw" / "wdi" / "wdi_raw_wide.csv",
        "country_reference": root / "data" / "metadata" / "country_list.csv",
        "product_reference": root / "data" / "metadata" / "hs4_product_mapping.csv",
        "indicator_dictionary": root / "data" / "metadata" / "indicator_dictionary.csv",
        "layer_a_capability_panel": root / "data" / "processed" / "layer_a" / "layer_a_capability_panel.csv",
        "layer_a_gravity_panel": root / "data" / "processed" / "layer_a" / "layer_a_gravity_panel.csv",
        "loco_density_all_years": root / "data" / "processed" / "layer_b" / "loco_density_all_years.csv",
        "layer_b_target_panel": root / "data" / "processed" / "layer_b" / "layer_b_target_panel.csv",
        "layer_b_at_risk_complete": root / "results" / "models" / "layer_b_at_risk_complete.csv",
    }

def _atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.stem}_", suffix=".tmp", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

class FileSystemResearchRepository(_BaseLocalResearchRepository):
    backend_name: str = "filesystem"

    def __init__(self, *, base_dir: Optional[Union[str, Path]] = None, paths: Optional[Mapping[str, Union[str, Path]]] = None) -> None:
        super().__init__()
        self.logger = get_logger("storage.research_filesystem")
        resolved = _build_default_paths(base_dir=base_dir)
        if paths:
            for key, value in paths.items():
                resolved[key] = Path(value).resolve()
        self._paths: Dict[str, Path] = resolved

    def _require_path(self, key: str) -> Path:
        path = self._paths[key]
        if not path.exists():
            raise FileNotFoundError(f"Required filesystem dataset '{key}' not found at: {path}")
        return path

    def _read_research_table(self, dataset_id: str) -> pd.DataFrame:
        path = self._require_path(dataset_id)
        return pd.read_csv(path, dtype={"product_code": str})

    def _write_research_table(self, dataset_id: str, df: pd.DataFrame, stats: Dict[str, Any]) -> None:
        target = self._paths[dataset_id]
        _atomic_write_csv(df, target)
        self.logger.info(
            "Saved %s (%d rows, checksum=%s) to %s",
            dataset_id,
            stats["row_count"],
            stats["output_checksum"][:12],
            target,
        )

    def get_raw_comtrade(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, reporter_codes: Optional[Sequence[int]] = None, flow_codes: Optional[Sequence[str]] = None, partner_codes: Optional[Sequence[int]] = None, include_total: bool = True, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        cache_dir = self._require_path("comtrade_cache_dir")
        json_files = sorted(cache_dir.glob("comtrade_*.json"))
        if not json_files:
            raise FileNotFoundError(f"No Comtrade JSON cache files found in: {cache_dir}")

        rows_by_pk: Dict[tuple, Dict[str, Any]] = {}
        for filepath in json_files:
            with open(filepath, "r", encoding="utf-8") as fp:
                payload = json.load(fp)
            batch_reporter = payload.get("reporterCode")
            batch_period = payload.get("period")
            for rec in payload.get("data", []):
                reporter_code = int(rec.get("reporterCode", batch_reporter))
                period = str(rec.get("period", batch_period)).strip()
                cmd_code = str(rec.get("cmdCode", "")).strip()
                flow_code = str(rec.get("flowCode", "")).strip()
                partner_code = int(rec.get("partnerCode"))
                partner2_code = int(rec.get("partner2Code"))
                customs_code = str(rec.get("customsCode", "")).strip()
                mot_code = int(rec.get("motCode"))
                ref_year_raw = rec.get("refYear")
                ref_year = int(ref_year_raw) if ref_year_raw is not None else int(period[:4])
                pk = (reporter_code, period, cmd_code, flow_code, partner_code, partner2_code, customs_code, mot_code)
                rows_by_pk[pk] = {
                    "reporter_code": reporter_code,
                    "period": period,
                    "ref_year": ref_year,
                    "cmd_code": cmd_code,
                    "flow_code": flow_code,
                    "partner_code": partner_code,
                    "partner2_code": partner2_code,
                    "customs_code": customs_code,
                    "mot_code": mot_code,
                    "is_total": cmd_code == "TOTAL",
                    "primary_value": float(rec["primaryValue"]) if rec.get("primaryValue") is not None else np.nan,
                    "fob_value": float(rec["fobvalue"]) if rec.get("fobvalue") is not None else np.nan,
                    "cif_value": float(rec["cifvalue"]) if rec.get("cifvalue") is not None else np.nan,
                    "qty": float(rec["qty"]) if rec.get("qty") is not None else np.nan,
                    "net_wgt": float(rec["netWgt"]) if rec.get("netWgt") is not None else np.nan,
                    "gross_wgt": float(rec["grossWgt"]) if rec.get("grossWgt") is not None else np.nan,
                    "source_filename": filepath.name,
                    "raw_payload": rec,
                }

        df = pd.DataFrame(list(rows_by_pk.values()))
        if df.empty:
            df = pd.DataFrame(columns=list(COMTRADE_DEFAULT_COLUMNS))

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
        path = self._require_path("wdi_indicators_long")
        df = pd.read_csv(path)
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
        wide_path = self._paths["wdi_raw_wide"]
        if wide_path.exists():
            df = pd.read_csv(wide_path)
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
        path = self._require_path("country_reference")
        df = pd.read_csv(path)
        cols = [c for c in COUNTRY_REFERENCE_COLUMNS if c in df.columns]
        return df[cols].sort_values("iso3", kind="mergesort").reset_index(drop=True).copy(deep=True)

    def get_product_reference(self) -> pd.DataFrame:
        path = self._require_path("product_reference")
        df = pd.read_csv(path, dtype={"product_code": str, "hs4_code": str})
        for col in ("product_code", "hs4_code"):
            if col in df.columns:
                df[col] = normalize_product_code_series(df[col])
        cols = [c for c in PRODUCT_REFERENCE_COLUMNS if c in df.columns]
        return df[cols].sort_values("product_code", kind="mergesort").reset_index(drop=True).copy(deep=True)

    def get_indicator_dictionary(self) -> pd.DataFrame:
        path = self._require_path("indicator_dictionary")
        df = pd.read_csv(path)
        cols = [c for c in INDICATOR_DICTIONARY_COLUMNS if c in df.columns]
        return df[cols].sort_values("variable", kind="mergesort").reset_index(drop=True).copy(deep=True)

    def get_layer_b_at_risk_complete(self, year: Optional[int] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
        at_risk_path = self._paths["layer_b_at_risk_complete"]
        if at_risk_path.exists():
            spec = get_table_spec("layer_b_target_panel")
            df = normalize_research_dataframe(
                "layer_b_target_panel",
                pd.read_csv(at_risk_path, dtype={"product_code": str}),
            )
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
        if dataset_id == "comtrade_annual_exports":
            cache_dir = self._paths["comtrade_cache_dir"]
            return cache_dir.exists() and any(cache_dir.glob("comtrade_*.json"))
        if dataset_id == "wdi_raw_wide":
            return self._paths["wdi_raw_wide"].exists() or self._paths["wdi_indicators_long"].exists()
        if dataset_id == "layer_b_at_risk_complete":
            return (
                self._paths["layer_b_at_risk_complete"].exists()
                or self._paths["layer_b_target_panel"].exists()
            )
        if dataset_id in self._paths:
            return self._paths[dataset_id].exists()
        return False

    def get_dataset_metadata(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        if dataset_id in self._registry:
            return dict(self._registry[dataset_id])
        if dataset_id in self._paths and self._paths[dataset_id].exists() and dataset_id in {
            "layer_a_capability_panel",
            "layer_a_gravity_panel",
            "loco_density_all_years",
            "layer_b_target_panel",
        }:
            df = self._read_research_table(dataset_id)
            _, stats = validate_research_dataframe(dataset_id, df)
            return {
                **stats,
                "path": str(self._paths[dataset_id]),
                "is_active": True,
                "status": "PUBLISHED",
                "version_id": "filesystem",
            }
        return None
