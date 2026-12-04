import dataclasses
import hashlib
import io
import json
import logging
import math
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union
from urllib.parse import unquote, urlparse

import pandas as pd

try:
    import psycopg2
    from psycopg2.extras import execute_values
except ImportError:
    psycopg2 = None
    execute_values = None

logger = logging.getLogger("importer.raw_postgresql")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    _handler.setFormatter(_formatter)
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

DEFAULT_DATABASE = "innovation_ecosystem"
RAW_ALLOWED_DATABASES_ENV_VAR = "INNOVATION_RAW_ALLOWED_DATABASES"
_VALID_DB_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_$-]{0,62}$")
DEFAULT_RAW_SCHEMA = "raw"
DEFAULT_HOST = "localhost"
DEFAULT_PORT = 5432
DEFAULT_USER = "postgres"
DEFAULT_CONNECT_TIMEOUT = 5
DEFAULT_COPY_CHUNK_SIZE = 20000
DEFAULT_BATCH_SIZE = 2000

CANONICAL_COMTRADE_FILENAME_RE = re.compile(r"^comtrade_(\d+)_(\d{4})\.json$")
_NUMERIC_NA_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

SOURCE_ORDER: Tuple[str, ...] = ("indicator_dictionary", "country_reference", "product_reference", "comtrade", "wdi")

SOURCE_ALIASES: Dict[str, Tuple[str, ...]] = {
    "all": SOURCE_ORDER,
    "reference": ("indicator_dictionary", "country_reference", "product_reference"),
    "comtrade": ("comtrade",),
    "wdi": ("wdi",),
    "indicator_dictionary": ("indicator_dictionary",),
    "country_reference": ("country_reference",),
    "product_reference": ("product_reference",),
}

BASELINE_EXPECTED_COUNTS: Dict[str, int] = {
    "comtrade": 89204,
    "wdi": 7200,
    "indicator_dictionary": 22,
    "country_reference": 18,
    "product_reference": 324,
}


class RawSourceIntegrityError(Exception):
    pass

class RawDatabasePreconditionError(Exception):
    pass

class RawImportExecutionError(Exception):
    pass

@dataclasses.dataclass(frozen=True)
class RawTableSpec:
    source_name: str
    table_name: str
    columns: Tuple[str, ...]
    pk_columns: Tuple[str, ...]
    conflict_update_columns: Tuple[str, ...]
    conflict_compare_end: int

RAW_TABLE_SPECS: Dict[str, RawTableSpec] = {
    "comtrade": RawTableSpec(
        source_name="comtrade",
        table_name="comtrade_annual_exports",
        columns=(
            "reporter_code",
            "period",
            "cmd_code",
            "flow_code",
            "partner_code",
            "partner2_code",
            "customs_code",
            "mot_code",
            "is_total",
            "type_code",
            "freq_code",
            "ref_period_id",
            "ref_year",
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
            "cif_value",
            "fob_value",
            "primary_value",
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
        ),
        pk_columns=(
            "reporter_code",
            "period",
            "cmd_code",
            "flow_code",
            "partner_code",
            "partner2_code",
            "customs_code",
            "mot_code",
        ),
        conflict_update_columns=(
            "is_total",
            "type_code",
            "freq_code",
            "ref_period_id",
            "ref_year",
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
            "cif_value",
            "fob_value",
            "primary_value",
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
        ),
        conflict_compare_end=35,
    ),
    "wdi": RawTableSpec(
        source_name="wdi",
        table_name="wdi_indicators_long",
        columns=(
            "country_code",
            "country",
            "year",
            "variable",
            "indicator",
            "value",
            "source_filename",
            "source_file_sha256",
        ),
        pk_columns=("country_code", "year", "variable"),
        conflict_update_columns=(
            "country",
            "indicator",
            "value",
            "source_filename",
            "source_file_sha256",
        ),
        conflict_compare_end=6,
    ),
    "indicator_dictionary": RawTableSpec(
        source_name="indicator_dictionary",
        table_name="indicator_dictionary",
        columns=(
            "variable",
            "indicator_code",
            "source",
            "unit",
            "domain",
            "alignment",
            "description",
            "unresolved_notes",
            "source_filename",
            "source_file_sha256",
        ),
        pk_columns=("variable",),
        conflict_update_columns=(
            "indicator_code",
            "source",
            "unit",
            "domain",
            "alignment",
            "description",
            "unresolved_notes",
            "source_filename",
            "source_file_sha256",
        ),
        conflict_compare_end=8,
    ),
    "country_reference": RawTableSpec(
        source_name="country_reference",
        table_name="country_reference",
        columns=(
            "iso3",
            "country",
            "reporter_code",
            "region",
            "economic_group",
            "sample_status",
            "notes",
            "source_filename",
            "source_file_sha256",
        ),
        pk_columns=("iso3",),
        conflict_update_columns=(
            "country",
            "reporter_code",
            "region",
            "economic_group",
            "sample_status",
            "notes",
            "source_filename",
            "source_file_sha256",
        ),
        conflict_compare_end=7,
    ),
    "product_reference": RawTableSpec(
        source_name="product_reference",
        table_name="product_reference",
        columns=(
            "product_code",
            "product_code_int",
            "hs4_code",
            "product_name",
            "category",
            "is_target",
            "hs4_description",
            "sector",
            "is_target_product",
            "source_filename",
            "source_file_sha256",
        ),
        pk_columns=("product_code",),
        conflict_update_columns=(
            "product_code_int",
            "hs4_code",
            "product_name",
            "category",
            "is_target",
            "hs4_description",
            "sector",
            "is_target_product",
            "source_filename",
            "source_file_sha256",
        ),
        conflict_compare_end=9,
    ),
}


@dataclasses.dataclass
class LoadedSourceBatch:
    source_name: str
    source_path: str
    file_count: int
    raw_record_count: int
    duplicates_resolved: int
    checksum_sha256: str
    rows: List[Tuple[Any, ...]]
    file_checksums: Dict[str, str]

def compute_sha256(filepath: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()

def compute_manifest_sha256(file_checksums: Dict[str, str]) -> str:
    manifest_lines = [f"{rel_path}:{sha}" for rel_path, sha in sorted(file_checksums.items())]
    return hashlib.sha256("\n".join(manifest_lines).encode("utf-8")).hexdigest().lower()

def sanitize_error_message(message: str, secrets: Optional[Union[str, Sequence[Optional[str]]]] = None) -> str:
    sanitized = str(message)
    if not secrets:
        return sanitized
    items = [secrets] if isinstance(secrets, str) else list(secrets)
    ordered_secrets = sorted({str(s) for s in items if s}, key=len, reverse=True)
    for secret in ordered_secrets:
        sanitized = sanitized.replace(secret, "********")
    return sanitized

def resolve_selected_sources(sources: Union[str, Sequence[str]]) -> Tuple[str, ...]:
    requested = [sources] if isinstance(sources, str) else list(sources)
    if not requested:
        return SOURCE_ORDER
    seen = set()
    for item in requested:
        key = str(item).strip().lower()
        if key not in SOURCE_ALIASES:
            valid = ", ".join(SOURCE_ALIASES.keys())
            raise ValueError(f"Unsupported raw source {item!r}. Supported values: {valid}.")
        for canonical in SOURCE_ALIASES[key]:
            seen.add(canonical)
    return tuple(s for s in SOURCE_ORDER if s in seen)

def _opt_str(value: Any) -> Optional[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    return text if text != "" else None

def _req_str(value: Any, field_name: str, context: str) -> str:
    parsed = _opt_str(value)
    if parsed is None:
        raise RawSourceIntegrityError(f"Missing required string field '{field_name}' in {context}")
    return parsed

def _opt_int(value: Any, field_name: str = "integer", context: str = "record") -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise RawSourceIntegrityError(f"Invalid boolean {value!r} for '{field_name}' in {context}")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if not math.isfinite(value) or not value.is_integer():
            raise RawSourceIntegrityError(
                f"Non-integral or non-finite float {value!r} for '{field_name}' in {context}"
            )
        return int(value)

    text = str(value).strip()
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        try:
            fval = float(text)
        except (ValueError, TypeError, OverflowError) as exc:
            raise RawSourceIntegrityError(
                f"Invalid integer value {value!r} for '{field_name}' in {context}: {exc}"
            ) from exc
        if not math.isfinite(fval) or not fval.is_integer():
            raise RawSourceIntegrityError(
                f"Non-integral or non-finite value {value!r} for '{field_name}' in {context}"
            )
        return int(fval)

def _req_int(value: Any, field_name: str, context: str) -> int:
    parsed = _opt_int(value, field_name=field_name, context=context)
    if parsed is None:
        raise RawSourceIntegrityError(f"Missing required integer field '{field_name}' in {context}")
    return parsed

def _opt_float(value: Any, field_name: str = "float", context: str = "record", allow_na_tokens: bool = False) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        raise RawSourceIntegrityError(f"Invalid boolean {value!r} for '{field_name}' in {context}")
    if isinstance(value, (int, float)):
        fval = float(value)
        if math.isnan(fval):
            return None
        if not math.isfinite(fval):
            raise RawSourceIntegrityError(f"Non-finite float {value!r} for '{field_name}' in {context}")
        return fval

    text = str(value).strip()
    if text == "" or (allow_na_tokens and text.lower() in _NUMERIC_NA_TOKENS):
        return None
    try:
        fval = float(text)
    except (ValueError, TypeError, OverflowError) as exc:
        raise RawSourceIntegrityError(
            f"Invalid float value {value!r} for '{field_name}' in {context}: {exc}"
        ) from exc
    if math.isnan(fval):
        return None
    if not math.isfinite(fval):
        raise RawSourceIntegrityError(f"Non-finite float {value!r} for '{field_name}' in {context}")
    return fval

def _opt_bool(value: Any, field_name: str = "boolean", context: str = "record") -> Optional[bool]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text == "":
        return None
    if text in ("true", "t", "1", "yes"):
        return True
    if text in ("false", "f", "0", "no"):
        return False
    raise RawSourceIntegrityError(f"Invalid boolean literal {value!r} for '{field_name}' in {context}")

def _verify_expected_checksum(key_candidates: Sequence[str], actual_sha256: str, expected_checksums: Optional[Dict[str, str]]) -> None:
    if not expected_checksums:
        return
    for key in key_candidates:
        if key in expected_checksums:
            expected = str(expected_checksums[key]).strip().lower()
            if actual_sha256 != expected:
                raise RawSourceIntegrityError(
                    f"SHA-256 mismatch for '{key}': expected {expected}, got {actual_sha256}"
                )

def _insert_or_resolve_duplicate(rows_by_pk: Dict[Tuple[Any, ...], Tuple[Any, ...]], pk: Tuple[Any, ...], row_tuple: Tuple[Any, ...], source_label: str, compare_end: int, fail_on_duplicates: bool) -> int:
    if pk not in rows_by_pk:
        rows_by_pk[pk] = row_tuple
        return 0
    if fail_on_duplicates:
        raise RawSourceIntegrityError(f"Duplicate primary key detected in {source_label}: {pk}")
    existing_row = rows_by_pk[pk]
    if existing_row[:compare_end] != row_tuple[:compare_end]:
        raise RawSourceIntegrityError(
            f"Conflicting duplicate values detected for primary key {pk} in {source_label}; "
            "refusing to silently overwrite non-identical records"
        )
    return 1

def _list_canonical_comtrade_files(cache_dir: Path, allow_noncanonical_files: bool) -> List[Path]:
    entries = sorted(cache_dir.iterdir(), key=lambda p: p.name)
    if not allow_noncanonical_files:
        unexpected = [p.name for p in entries if not p.is_file() or not CANONICAL_COMTRADE_FILENAME_RE.match(p.name)]
        if unexpected:
            raise RawSourceIntegrityError(
                "Unexpected non-canonical entry(s) in Comtrade cache directory "
                f"(expected comtrade_<reporter>_<year>.json): {unexpected[:5]}"
            )
        files = [p for p in entries]
    else:
        files = [p for p in entries if p.is_file() and p.name.startswith("comtrade_") and p.name.endswith(".json")]

    if not files:
        raise RawSourceIntegrityError(f"No canonical Comtrade cache JSON files found in: {cache_dir}")
    return files

def load_comtrade_source(base_dir: Union[str, Path] = ".", expected_checksums: Optional[Dict[str, str]] = None, fail_on_duplicates: bool = False, allow_noncanonical_files: bool = False, strict_baseline: bool = False) -> LoadedSourceBatch:
    base_path = Path(base_dir)
    cache_dir = base_path / "data" / "raw" / "comtrade" / "cache"
    if not cache_dir.exists():
        raise RawSourceIntegrityError(f"Comtrade cache directory missing: {cache_dir}")

    files = _list_canonical_comtrade_files(cache_dir, allow_noncanonical_files=allow_noncanonical_files)

    spec = RAW_TABLE_SPECS["comtrade"]
    rows_by_pk: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
    file_checksums: Dict[str, str] = {}
    raw_record_count = 0
    duplicates_resolved = 0

    for filepath in files:
        rel_path = filepath.relative_to(base_path).as_posix()
        file_sha = compute_sha256(filepath)
        file_checksums[rel_path] = file_sha
        _verify_expected_checksum((rel_path, filepath.name), file_sha, expected_checksums)

        try:
            with open(filepath, "r", encoding="utf-8") as fp:
                payload = json.load(fp)
        except Exception as exc:
            raise RawSourceIntegrityError(f"Failed to parse Comtrade JSON '{rel_path}': {exc}") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise RawSourceIntegrityError(
                f"Comtrade JSON '{rel_path}' must contain a root object with a 'data' list"
            )

        data_items = payload["data"]
        declared_count = _opt_int(payload.get("count"), field_name="count", context=rel_path)
        if declared_count is not None and declared_count != len(data_items):
            raise RawSourceIntegrityError(
                f"Record count mismatch inside '{rel_path}': wrapper count={declared_count}, "
                f"actual data length={len(data_items)}"
            )

        batch_reporter_code = _opt_int(payload.get("reporterCode"), field_name="reporterCode", context=rel_path)
        batch_period = _opt_int(payload.get("period"), field_name="period", context=rel_path)
        retrieved_utc = _opt_str(payload.get("retrieved_utc"))

        for idx, rec in enumerate(data_items):
            if not isinstance(rec, dict):
                raise RawSourceIntegrityError(f"Record #{idx} in '{rel_path}' must be a JSON object")

            ctx = f"{rel_path}[{idx}]"
            reporter_code = _req_int(rec.get("reporterCode", batch_reporter_code), "reporterCode", ctx)
            period = _req_str(rec.get("period", batch_period), "period", ctx)
            cmd_code = _req_str(rec.get("cmdCode"), "cmdCode", ctx)
            flow_code = _req_str(rec.get("flowCode"), "flowCode", ctx)
            partner_code = _req_int(rec.get("partnerCode"), "partnerCode", ctx)
            partner2_code = _req_int(rec.get("partner2Code"), "partner2Code", ctx)
            customs_code = _req_str(rec.get("customsCode"), "customsCode", ctx)
            mot_code = _req_int(rec.get("motCode"), "motCode", ctx)

            pk = (reporter_code, period, cmd_code, flow_code, partner_code, partner2_code, customs_code, mot_code)
            raw_record_count += 1

            raw_payload_json = json.dumps(rec, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
            row_tuple = (
                reporter_code,
                period,
                cmd_code,
                flow_code,
                partner_code,
                partner2_code,
                customs_code,
                mot_code,
                cmd_code == "TOTAL",
                _opt_str(rec.get("typeCode")),
                _opt_str(rec.get("freqCode")),
                _opt_int(rec.get("refPeriodId"), "refPeriodId", ctx),
                _opt_int(rec.get("refYear"), "refYear", ctx),
                _opt_int(rec.get("refMonth"), "refMonth", ctx),
                _opt_str(rec.get("classificationCode")),
                _opt_str(rec.get("classificationSearchCode")),
                _opt_bool(rec.get("isOriginalClassification"), "isOriginalClassification", ctx),
                _opt_str(rec.get("mosCode")),
                _opt_int(rec.get("qtyUnitCode"), "qtyUnitCode", ctx),
                _opt_float(rec.get("qty"), "qty", ctx),
                _opt_bool(rec.get("isQtyEstimated"), "isQtyEstimated", ctx),
                _opt_int(rec.get("altQtyUnitCode"), "altQtyUnitCode", ctx),
                _opt_float(rec.get("altQty"), "altQty", ctx),
                _opt_bool(rec.get("isAltQtyEstimated"), "isAltQtyEstimated", ctx),
                _opt_float(rec.get("netWgt"), "netWgt", ctx),
                _opt_bool(rec.get("isNetWgtEstimated"), "isNetWgtEstimated", ctx),
                _opt_float(rec.get("grossWgt"), "grossWgt", ctx),
                _opt_bool(rec.get("isGrossWgtEstimated"), "isGrossWgtEstimated", ctx),
                _opt_float(rec.get("cifvalue"), "cifvalue", ctx),
                _opt_float(rec.get("fobvalue"), "fobvalue", ctx),
                _opt_float(rec.get("primaryValue"), "primaryValue", ctx),
                _opt_int(rec.get("legacyEstimationFlag"), "legacyEstimationFlag", ctx),
                _opt_bool(rec.get("isReported"), "isReported", ctx),
                _opt_bool(rec.get("isAggregate"), "isAggregate", ctx),
                raw_payload_json,
                rel_path,
                file_sha,
                batch_reporter_code,
                batch_period,
                declared_count,
                retrieved_utc,
            )
            duplicates_resolved += _insert_or_resolve_duplicate(
                rows_by_pk,
                pk,
                row_tuple,
                "comtrade",
                compare_end=spec.conflict_compare_end,
                fail_on_duplicates=fail_on_duplicates,
            )

    if strict_baseline and (len(files) != 288 or len(rows_by_pk) != BASELINE_EXPECTED_COUNTS["comtrade"]):
        raise RawSourceIntegrityError(
            f"Baseline Comtrade check failed: files={len(files)} (expected 288), "
            f"unique_records={len(rows_by_pk)} (expected {BASELINE_EXPECTED_COUNTS['comtrade']})"
        )

    manifest_sha = compute_manifest_sha256(file_checksums)
    _verify_expected_checksum(("comtrade", "comtrade_manifest"), manifest_sha, expected_checksums)
    if duplicates_resolved:
        logger.warning("Collapsed %d identical duplicate Comtrade composite key record(s)", duplicates_resolved)

    return LoadedSourceBatch(
        source_name="comtrade",
        source_path="data/raw/comtrade/cache/comtrade_<reporter>_<year>.json",
        file_count=len(files),
        raw_record_count=raw_record_count,
        duplicates_resolved=duplicates_resolved,
        checksum_sha256=manifest_sha,
        rows=list(rows_by_pk.values()),
        file_checksums=file_checksums,
    )

def _read_verified_csv(base_path: Path, rel_path: str, source_name: str, required_columns: Sequence[str], expected_checksums: Optional[Dict[str, str]]) -> Tuple[pd.DataFrame, str]:
    filepath = base_path / rel_path
    if not filepath.exists():
        raise RawSourceIntegrityError(f"Required raw/metadata source file missing: {filepath}")

    file_sha = compute_sha256(filepath)
    _verify_expected_checksum((source_name, rel_path, filepath.name), file_sha, expected_checksums)

    try:
        df = pd.read_csv(filepath, dtype=str, keep_default_na=False)
    except Exception as exc:
        raise RawSourceIntegrityError(f"Failed to parse CSV source '{rel_path}': {exc}") from exc

    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        raise RawSourceIntegrityError(f"CSV source '{rel_path}' missing required columns: {missing_cols}")

    if df.empty:
        raise RawSourceIntegrityError(f"CSV source '{rel_path}' contains 0 rows")

    return df, file_sha

def load_wdi_source(base_dir: Union[str, Path] = ".", expected_checksums: Optional[Dict[str, str]] = None, fail_on_duplicates: bool = False, strict_baseline: bool = False) -> LoadedSourceBatch:
    base_path = Path(base_dir)
    rel_path = "data/raw/wdi/wdi_raw_long.csv"
    df, file_sha = _read_verified_csv(
        base_path,
        rel_path,
        "wdi",
        ("country_code", "country", "year", "variable", "indicator", "value"),
        expected_checksums,
    )

    spec = RAW_TABLE_SPECS["wdi"]
    rows_by_pk: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
    duplicates_resolved = 0

    for idx, rec in enumerate(df.itertuples(index=False)):
        ctx = f"{rel_path}[{idx}]"
        country_code = _req_str(getattr(rec, "country_code"), "country_code", ctx)
        country = _req_str(getattr(rec, "country"), "country", ctx)
        year = _req_int(getattr(rec, "year"), "year", ctx)
        variable = _req_str(getattr(rec, "variable"), "variable", ctx)
        indicator = _req_str(getattr(rec, "indicator"), "indicator", ctx)
        value = _opt_float(getattr(rec, "value"), field_name="value", context=ctx, allow_na_tokens=True)

        pk = (country_code, year, variable)
        row_tuple = (country_code, country, year, variable, indicator, value, rel_path, file_sha)
        duplicates_resolved += _insert_or_resolve_duplicate(
            rows_by_pk,
            pk,
            row_tuple,
            "wdi",
            compare_end=spec.conflict_compare_end,
            fail_on_duplicates=fail_on_duplicates,
        )

    if strict_baseline and len(rows_by_pk) != BASELINE_EXPECTED_COUNTS["wdi"]:
        raise RawSourceIntegrityError(
            f"Baseline WDI check failed: expected {BASELINE_EXPECTED_COUNTS['wdi']}, got {len(rows_by_pk)}"
        )

    if duplicates_resolved:
        logger.warning("Collapsed %d identical duplicate WDI composite key row(s)", duplicates_resolved)

    return LoadedSourceBatch(
        source_name="wdi",
        source_path=rel_path,
        file_count=1,
        raw_record_count=len(df),
        duplicates_resolved=duplicates_resolved,
        checksum_sha256=file_sha,
        rows=list(rows_by_pk.values()),
        file_checksums={rel_path: file_sha},
    )

def load_reference_source(source_name: str, base_dir: Union[str, Path] = ".", expected_checksums: Optional[Dict[str, str]] = None, fail_on_duplicates: bool = False, strict_baseline: bool = False) -> LoadedSourceBatch:
    base_path = Path(base_dir)
    spec = RAW_TABLE_SPECS[source_name]

    if source_name == "indicator_dictionary":
        rel_path = "data/metadata/indicator_dictionary.csv"
        req_cols = ("variable", "indicator_code", "source", "unit", "domain", "alignment", "description", "unresolved_notes")
        df, file_sha = _read_verified_csv(base_path, rel_path, source_name, req_cols, expected_checksums)

        def builder(r: Dict[str, Any], idx: int) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
            ctx = f"{rel_path}[{idx}]"
            var = _req_str(r["variable"], "variable", ctx)
            return (var,), (
                var,
                _req_str(r["indicator_code"], "indicator_code", ctx),
                _req_str(r["source"], "source", ctx),
                _opt_str(r["unit"]) or "",
                _opt_str(r["domain"]) or "",
                _opt_str(r["alignment"]) or "",
                _opt_str(r["description"]) or "",
                _opt_str(r["unresolved_notes"]) or "",
                rel_path,
                file_sha,
            )

    elif source_name == "country_reference":
        rel_path = "data/metadata/country_list.csv"
        req_cols = ("country", "iso3", "reporter_code", "region", "economic_group", "sample_status", "notes")
        df, file_sha = _read_verified_csv(base_path, rel_path, source_name, req_cols, expected_checksums)

        def builder(r: Dict[str, Any], idx: int) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
            ctx = f"{rel_path}[{idx}]"
            iso = _req_str(r["iso3"], "iso3", ctx)
            return (iso,), (
                iso,
                _req_str(r["country"], "country", ctx),
                _req_int(r["reporter_code"], "reporter_code", ctx),
                _opt_str(r["region"]) or "",
                _opt_str(r["economic_group"]) or "",
                _opt_str(r["sample_status"]) or "",
                _opt_str(r["notes"]) or "",
                rel_path,
                file_sha,
            )

    elif source_name == "product_reference":
        rel_path = "data/metadata/hs4_product_mapping.csv"
        req_cols = ("product_code", "product_name", "category", "is_target", "hs4_code", "hs4_description", "sector", "is_target_product")
        df, file_sha = _read_verified_csv(base_path, rel_path, source_name, req_cols, expected_checksums)

        def builder(r: Dict[str, Any], idx: int) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:
            ctx = f"{rel_path}[{idx}]"
            p_raw = _req_str(r["product_code"], "product_code", ctx)
            h_raw = _req_str(r["hs4_code"], "hs4_code", ctx)
            p_int = _req_int(p_raw, "product_code", ctx)
            h_int = _req_int(h_raw, "hs4_code", ctx)
            p_str = str(p_int).zfill(4) if "." in p_raw else p_raw.zfill(4)
            h_str = str(h_int).zfill(4) if "." in h_raw else h_raw.zfill(4)
            return (p_str,), (
                p_str,
                p_int,
                h_str,
                _req_str(r["product_name"], "product_name", ctx),
                _req_str(r["category"], "category", ctx),
                _req_int(r["is_target"], "is_target", ctx),
                _req_str(r["hs4_description"], "hs4_description", ctx),
                _req_str(r["sector"], "sector", ctx),
                _req_int(r["is_target_product"], "is_target_product", ctx),
                rel_path,
                file_sha,
            )
    else:
        raise ValueError(f"Unsupported reference source: {source_name!r}")

    rows_by_pk: Dict[Tuple[Any, ...], Tuple[Any, ...]] = {}
    duplicates_resolved = 0
    for idx, record in enumerate(df.to_dict(orient="records")):
        pk, row_tuple = builder(record, idx)
        duplicates_resolved += _insert_or_resolve_duplicate(
            rows_by_pk,
            pk,
            row_tuple,
            source_name,
            compare_end=spec.conflict_compare_end,
            fail_on_duplicates=fail_on_duplicates,
        )

    if strict_baseline and len(rows_by_pk) != BASELINE_EXPECTED_COUNTS[source_name]:
        raise RawSourceIntegrityError(
            f"Baseline {source_name} check failed: expected {BASELINE_EXPECTED_COUNTS[source_name]}, "
            f"got {len(rows_by_pk)}"
        )

    if duplicates_resolved:
        logger.warning("Collapsed %d identical duplicate key row(s) in %s", duplicates_resolved, source_name)

    return LoadedSourceBatch(
        source_name=source_name,
        source_path=rel_path,
        file_count=1,
        raw_record_count=len(df),
        duplicates_resolved=duplicates_resolved,
        checksum_sha256=file_sha,
        rows=list(rows_by_pk.values()),
        file_checksums={rel_path: file_sha},
    )

def verify_and_load_sources(sources: Union[str, Sequence[str]] = "all", base_dir: Union[str, Path] = ".", expected_checksums: Optional[Dict[str, str]] = None, fail_on_duplicates: bool = False, allow_noncanonical_files: bool = False, strict_baseline: bool = False) -> Dict[str, LoadedSourceBatch]:
    selected = resolve_selected_sources(sources)
    loaded: Dict[str, LoadedSourceBatch] = {}
    for src in selected:
        if src == "comtrade":
            loaded[src] = load_comtrade_source(
                base_dir=base_dir,
                expected_checksums=expected_checksums,
                fail_on_duplicates=fail_on_duplicates,
                allow_noncanonical_files=allow_noncanonical_files,
                strict_baseline=strict_baseline,
            )
        elif src == "wdi":
            loaded[src] = load_wdi_source(
                base_dir=base_dir,
                expected_checksums=expected_checksums,
                fail_on_duplicates=fail_on_duplicates,
                strict_baseline=strict_baseline,
            )
        else:
            loaded[src] = load_reference_source(
                source_name=src,
                base_dir=base_dir,
                expected_checksums=expected_checksums,
                fail_on_duplicates=fail_on_duplicates,
                strict_baseline=strict_baseline,
            )
    return loaded

def _format_copy_text_cell(value: Any) -> str:
    if value is None:
        return r"\N"
    if isinstance(value, bool):
        return "t" if value else "f"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return r"\N" if (math.isnan(value) or math.isinf(value)) else repr(value)
    text = str(value)
    return (text.replace("\\", "\\\\").replace("\t", "\\t").replace("\n", "\\n").replace("\r", "\\r"))

def build_copy_text_stream(rows: Sequence[Tuple[Any, ...]]) -> io.StringIO:
    buf = io.StringIO()
    for row in rows:
        buf.write("\t".join(_format_copy_text_cell(v) for v in row))
        buf.write("\n")
    buf.seek(0)
    return buf

def _validate_positive_sizes(copy_chunk_size: int, batch_size: int) -> None:
    if isinstance(copy_chunk_size, bool) or not isinstance(copy_chunk_size, int) or copy_chunk_size <= 0:
        raise ValueError(f"copy_chunk_size must be a positive integer, got {copy_chunk_size!r}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")

def _bulk_load_staging(cursor: Any, staging_table: str, columns: Sequence[str], rows: Sequence[Tuple[Any, ...]], copy_chunk_size: int = DEFAULT_COPY_CHUNK_SIZE, batch_size: int = DEFAULT_BATCH_SIZE) -> str:
    _validate_positive_sizes(copy_chunk_size, batch_size)
    if not rows:
        return "empty"
    col_str = ", ".join(columns)

    if hasattr(cursor, "copy_expert"):
        copy_sql = f"COPY {staging_table} ({col_str}) FROM STDIN WITH (FORMAT text, NULL E'\\\\N');"
        for start in range(0, len(rows), copy_chunk_size):
            stream = build_copy_text_stream(rows[start : start + copy_chunk_size])
            cursor.copy_expert(copy_sql, stream)
        return "copy_from_stdin"

    if execute_values is not None and hasattr(cursor, "mogrify"):
        query = f"INSERT INTO {staging_table} ({col_str}) VALUES %s;"
        execute_values(cursor, query, list(rows), page_size=batch_size)
        return "execute_values"

    placeholders = ", ".join(["%s"] * len(columns))
    insert_sql = f"INSERT INTO {staging_table} ({col_str}) VALUES ({placeholders});"
    for start in range(0, len(rows), batch_size):
        cursor.executemany(insert_sql, rows[start : start + batch_size])
    return "executemany"

def _build_audit_params(import_run_id: str, schema: str, spec: RawTableSpec, batch: LoadedSourceBatch, status: str, dry_run: bool, notes: str) -> Tuple[Any, ...]:
    target_table = f"{schema}.{spec.table_name}"
    imported_ts = datetime.now(timezone.utc).isoformat()
    return (
        import_run_id,
        batch.source_name,
        target_table,
        batch.source_path,
        batch.file_count,
        len(batch.rows),
        batch.duplicates_resolved,
        batch.checksum_sha256,
        status,
        bool(dry_run),
        imported_ts,
        notes,
    )

def _insert_audit_record(cursor: Any, schema: str, audit_params: Tuple[Any, ...]) -> None:
    audit_sql = (
        f"INSERT INTO {schema}.raw_import_audit ("
        "import_run_id, source_name, target_table, source_path, file_count, "
        "record_count, duplicates_resolved, checksum_sha256, status, dry_run, imported_at_utc, notes"
        ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);"
    )
    cursor.execute(audit_sql, audit_params)

def upsert_source_batch(cursor: Any, schema: str, spec: RawTableSpec, batch: LoadedSourceBatch, import_run_id: str, dry_run: bool, copy_chunk_size: int = DEFAULT_COPY_CHUNK_SIZE, batch_size: int = DEFAULT_BATCH_SIZE) -> Dict[str, Any]:
    target_table = f"{schema}.{spec.table_name}"
    staging_table = f"_stg_{spec.table_name}"
    col_str = ", ".join(spec.columns)
    pk_str = ", ".join(spec.pk_columns)
    updates = [f"{col} = EXCLUDED.{col}" for col in spec.conflict_update_columns]
    updates.append("updated_utc = CURRENT_TIMESTAMP")
    update_clause = ", ".join(updates)

    cursor.execute("SELECT pg_advisory_xact_lock(hashtext(%s));", (target_table,))
    cursor.execute(f"DROP TABLE IF EXISTS {staging_table};")
    cursor.execute(f"CREATE TEMP TABLE {staging_table} (LIKE {target_table} INCLUDING DEFAULTS) ON COMMIT DROP;")

    load_method = _bulk_load_staging(
        cursor=cursor,
        staging_table=staging_table,
        columns=spec.columns,
        rows=batch.rows,
        copy_chunk_size=copy_chunk_size,
        batch_size=batch_size,
    )

    cursor.execute(f"SELECT count(*) FROM {staging_table};")
    stg_row = cursor.fetchone()
    stg_count = stg_row[0] if stg_row else 0
    if stg_count != len(batch.rows):
        raise RawImportExecutionError(
            f"Staging count mismatch for '{staging_table}': expected {len(batch.rows)}, found {stg_count}"
        )

    upsert_sql = (
        f"INSERT INTO {target_table} ({col_str}) "
        f"SELECT {col_str} FROM {staging_table} "
        f"ON CONFLICT ({pk_str}) DO UPDATE SET {update_clause};"
    )
    cursor.execute(upsert_sql)

    driver_rowcount = getattr(cursor, "rowcount", -1)
    if isinstance(driver_rowcount, int) and not isinstance(driver_rowcount, bool) and driver_rowcount >= 0 and driver_rowcount != len(batch.rows):
        raise RawImportExecutionError(
            f"Upsert rowcount mismatch for '{target_table}': expected {len(batch.rows)}, got {driver_rowcount}"
        )

    join_cond = " AND ".join(f"t.{pk} = s.{pk}" for pk in spec.pk_columns)
    join_check_sql = (
        f"SELECT count(*) FROM {target_table} AS t "
        f"INNER JOIN {staging_table} AS s ON {join_cond};"
    )
    cursor.execute(join_check_sql)
    matched_row = cursor.fetchone()
    matched_count = matched_row[0] if matched_row else 0
    if matched_count != len(batch.rows):
        raise RawImportExecutionError(
            f"Post-upsert staging join verification failed for '{target_table}': "
            f"expected {len(batch.rows)} staged keys matched in target, found {matched_count}"
        )

    cursor.execute(f"DROP TABLE IF EXISTS {staging_table};")

    cursor.execute(f"SELECT count(*) FROM {target_table};")
    tgt_row = cursor.fetchone()
    tgt_count = tgt_row[0] if tgt_row else 0
    if tgt_count < len(batch.rows):
        raise RawImportExecutionError(
            f"Post-upsert total count verification failed for '{target_table}': "
            f"expected at least {len(batch.rows)} rows, found {tgt_count}"
        )

    status = "DRY_RUN_ROLLED_BACK" if dry_run else "SUCCEEDED"
    notes = (
        f"method={load_method}; raw_records={batch.raw_record_count}; "
        f"duplicates_resolved={batch.duplicates_resolved}; staged_matched={matched_count}"
    )
    if not dry_run:
        _insert_audit_record(
            cursor,
            schema,
            _build_audit_params(import_run_id, schema, spec, batch, status=status, dry_run=False, notes=notes),
        )

    return {
        "table_name": spec.table_name,
        "load_method": load_method,
        "file_count": batch.file_count,
        "raw_records": batch.raw_record_count,
        "duplicates_resolved": batch.duplicates_resolved,
        "upserted_records": len(batch.rows),
        "staged_matched_count": matched_count,
        "target_row_count": tgt_count,
        "checksum_sha256": batch.checksum_sha256,
        "status": status,
        "notes": notes,
    }

def _get_allowed_target_databases() -> Set[str]:
    allowed = {DEFAULT_DATABASE}
    raw_allowlist = os.environ.get(RAW_ALLOWED_DATABASES_ENV_VAR, "")
    for entry in raw_allowlist.split(","):
        candidate = entry.strip()
        if candidate and _VALID_DB_NAME_RE.match(candidate):
            allowed.add(candidate)
    return allowed


def _resolve_connection_config(connection_url: Optional[str] = None, database: Optional[str] = None, schema: str = DEFAULT_RAW_SCHEMA, host: Optional[str] = None, port: Optional[int] = None, user: Optional[str] = None, password: Optional[str] = None, connect_timeout: Optional[int] = None, sslmode: Optional[str] = None) -> Tuple[Dict[str, Any], List[str]]:
    if schema != DEFAULT_RAW_SCHEMA:
        raise RawDatabasePreconditionError(
            f"Unauthorized target schema '{schema}'. Raw ingestion is strictly restricted to '{DEFAULT_RAW_SCHEMA}'."
        )

    raw_url = connection_url or os.environ.get("INNOVATION_DATABASE_URL") or os.environ.get("DATABASE_URL")
    parsed_url = urlparse(raw_url) if raw_url else None
    url_db = parsed_url.path.lstrip("/") if parsed_url and parsed_url.path else None

    db_target = database or url_db or os.environ.get("INNOVATION_DB_NAME") or DEFAULT_DATABASE
    allowed_databases = _get_allowed_target_databases()
    if not _VALID_DB_NAME_RE.match(db_target) or db_target not in allowed_databases:
        allowed_display = ", ".join(sorted(allowed_databases))
        raise RawDatabasePreconditionError(
            f"Unauthorized target database '{db_target}'. Raw ingestion is strictly restricted to: {allowed_display}."
        )

    db_host = host or (parsed_url.hostname if parsed_url else None) or os.environ.get("INNOVATION_DB_HOST") or DEFAULT_HOST
    env_port = os.environ.get("INNOVATION_DB_PORT")
    db_port = int(
        port
        or (parsed_url.port if parsed_url else None)
        or (int(env_port) if env_port and env_port.isdigit() else None)
        or DEFAULT_PORT
    )
    db_user = user or (parsed_url.username if parsed_url else None) or os.environ.get("INNOVATION_DB_USER") or DEFAULT_USER

    url_password = unquote(parsed_url.password) if parsed_url and parsed_url.password else None
    env_pgpassword = os.environ.get("PGPASSWORD")
    env_inno_pw = os.environ.get("INNOVATION_DB_PASSWORD")
    db_password = password or url_password or env_inno_pw or env_pgpassword or ""

    raw_secrets = [
        password,
        url_password,
        parsed_url.password if parsed_url else None,
        env_inno_pw,
        env_pgpassword,
        raw_url if url_password else None,
    ]
    secrets = sorted({str(s) for s in raw_secrets if s}, key=len, reverse=True)

    env_timeout = os.environ.get("INNOVATION_DB_CONNECT_TIMEOUT")
    timeout = int(
        connect_timeout
        or (int(env_timeout) if env_timeout and env_timeout.isdigit() else None)
        or DEFAULT_CONNECT_TIMEOUT
    )
    ssl = sslmode or os.environ.get("INNOVATION_DB_SSLMODE") or ("prefer" if db_host in ("localhost", "127.0.0.1") else "require")

    params: Dict[str, Any] = {
        "host": db_host,
        "port": db_port,
        "dbname": db_target,
        "user": db_user,
        "connect_timeout": timeout,
        "sslmode": ssl,
    }
    if db_password:
        params["password"] = db_password

    return params, secrets

def _acquire_connection(connect_fn: Optional[Callable[[], Any]], conn_params: Dict[str, Any], secrets: Sequence[str]) -> Any:
    if connect_fn is not None:
        try:
            return connect_fn()
        except Exception as exc:
            sanitized = sanitize_error_message(str(exc), secrets)
            logger.error("Connection factory failed: %s", sanitized)
            raise RawImportExecutionError(f"Failed to acquire database connection: {sanitized}") from None

    if psycopg2 is None:
        raise RawImportExecutionError("psycopg2 driver is not installed. Please install psycopg2-binary.")
    try:
        return psycopg2.connect(**conn_params)
    except Exception as exc:
        sanitized = sanitize_error_message(str(exc), secrets)
        logger.error("Failed to connect to PostgreSQL: %s", sanitized)
        raise RawImportExecutionError(f"Database connection failed: {sanitized}") from None

def _persist_separate_audit_records(connect_fn: Optional[Callable[[], Any]], conn_params: Dict[str, Any], secrets: Sequence[str], schema: str, audit_rows: Sequence[Tuple[Any, ...]], data_conn: Any) -> bool:
    if not audit_rows:
        return False

    audit_conn = None
    try:
        if connect_fn is not None:
            audit_conn = connect_fn()
        else:
            if psycopg2 is None:
                return False
            audit_conn = psycopg2.connect(**conn_params)

        if audit_conn is data_conn:
            logger.debug("Skipping separate audit commit because connection factory returned the main connection instance.")
            return False

        audit_conn.autocommit = False
        audit_cursor = audit_conn.cursor()
        try:
            audit_cursor.execute(f"SET LOCAL search_path TO {schema}, public;")
            for row_params in audit_rows:
                _insert_audit_record(audit_cursor, schema, row_params)
            audit_conn.commit()
            return True
        except Exception as inner_exc:
            try:
                audit_conn.rollback()
            except Exception:
                pass
            logger.warning(
                "Separate audit persistence rolled back without masking primary outcome: %s",
                sanitize_error_message(str(inner_exc), secrets),
            )
            return False
        finally:
            audit_cursor.close()
    except Exception as outer_exc:
        logger.warning(
            "Unable to open separate connection for audit persistence: %s",
            sanitize_error_message(str(outer_exc), secrets),
        )
        return False
    finally:
        if audit_conn is not None and audit_conn is not data_conn and hasattr(audit_conn, "close"):
            try:
                audit_conn.close()
            except Exception:
                pass

def sync_raw_data(sources: Union[str, Sequence[str]] = "all", connect_fn: Optional[Callable[[], Any]] = None, audit_connect_fn: Optional[Callable[[], Any]] = None, base_dir: Union[str, Path] = ".", schema: str = DEFAULT_RAW_SCHEMA, database: Optional[str] = None, connection_url: Optional[str] = None, host: Optional[str] = None, port: Optional[int] = None, user: Optional[str] = None, password: Optional[str] = None, dry_run: bool = False, persist_dry_run_audit: bool = False, persist_failure_audit: bool = True, expected_checksums: Optional[Dict[str, str]] = None, fail_on_duplicates: bool = False, allow_noncanonical_files: bool = False, strict_baseline: bool = False, copy_chunk_size: int = DEFAULT_COPY_CHUNK_SIZE, batch_size: int = DEFAULT_BATCH_SIZE) -> Dict[str, Any]:
    _validate_positive_sizes(copy_chunk_size, batch_size)
    conn_params, secrets = _resolve_connection_config(
        connection_url=connection_url,
        database=database,
        schema=schema,
        host=host,
        port=port,
        user=user,
        password=password,
    )

    loaded_batches = verify_and_load_sources(
        sources=sources,
        base_dir=base_dir,
        expected_checksums=expected_checksums,
        fail_on_duplicates=fail_on_duplicates,
        allow_noncanonical_files=allow_noncanonical_files,
        strict_baseline=strict_baseline,
    )

    conn = _acquire_connection(connect_fn=connect_fn, conn_params=conn_params, secrets=secrets)
    import_run_id = str(uuid.uuid4())
    summary_sources: Dict[str, Dict[str, Any]] = {}
    current_source = None
    audit_persisted = False

    try:
        conn.autocommit = False
        cursor = conn.cursor()
        try:
            cursor.execute(f"SET LOCAL search_path TO {schema}, public;")
            for src_name, batch in loaded_batches.items():
                current_source = src_name
                spec = RAW_TABLE_SPECS[src_name]
                res = upsert_source_batch(
                    cursor=cursor,
                    schema=schema,
                    spec=spec,
                    batch=batch,
                    import_run_id=import_run_id,
                    dry_run=dry_run,
                    copy_chunk_size=copy_chunk_size,
                    batch_size=batch_size,
                )
                summary_sources[src_name] = res
                logger.info(
                    "Upserted %d records into %s.%s via %s (checksum=%s)",
                    res["upserted_records"],
                    schema,
                    spec.table_name,
                    res["load_method"],
                    res["checksum_sha256"][:12],
                )

            if dry_run:
                conn.rollback()
                committed = False
                logger.info("DRY-RUN MODE: Transaction rolled back after full staging/upsert validation.")
            else:
                conn.commit()
                committed = True
                audit_persisted = True
                logger.info("TRANSACTION COMMITTED: Raw ingestion run %s completed.", import_run_id)
        except Exception as exc:
            try:
                conn.rollback()
            except Exception as rollback_exc:
                logger.warning(
                    "Rollback encountered secondary error: %s",
                    sanitize_error_message(str(rollback_exc), secrets),
                )
            sanitized = sanitize_error_message(str(exc), secrets)
            logger.error("Raw sync transaction failed and rolled back: %s", sanitized)
            raise RawImportExecutionError(f"Raw import transaction rolled back due to error: {sanitized}") from None
        finally:
            try:
                cursor.close()
            except Exception:
                pass
    except RawImportExecutionError as exec_err:
        if hasattr(conn, "close"):
            try:
                conn.close()
            except Exception:
                pass
        if persist_failure_audit:
            failed_rows = [
                _build_audit_params(
                    import_run_id,
                    schema,
                    RAW_TABLE_SPECS[src_name],
                    batch,
                    status="FAILED",
                    dry_run=dry_run,
                    notes=f"failed_at={current_source}; error={sanitize_error_message(str(exec_err), secrets)}",
                )
                for src_name, batch in loaded_batches.items()
            ]
            _persist_separate_audit_records(
                connect_fn=audit_connect_fn or connect_fn,
                conn_params=conn_params,
                secrets=secrets,
                schema=schema,
                audit_rows=failed_rows,
                data_conn=conn,
            )
        raise
    finally:
        if hasattr(conn, "close"):
            try:
                conn.close()
            except Exception:
                pass

    if dry_run and persist_dry_run_audit:
        dry_rows = [
            _build_audit_params(
                import_run_id,
                schema,
                RAW_TABLE_SPECS[src_name],
                batch,
                status="DRY_RUN_ROLLED_BACK",
                dry_run=True,
                notes=summary_sources[src_name]["notes"],
            )
            for src_name, batch in loaded_batches.items()
        ]
        audit_persisted = _persist_separate_audit_records(
            connect_fn=audit_connect_fn or connect_fn,
            conn_params=conn_params,
            secrets=secrets,
            schema=schema,
            audit_rows=dry_rows,
            data_conn=conn,
        )

    return {
        "import_run_id": import_run_id,
        "database": conn_params["dbname"],
        "schema": schema,
        "dry_run": dry_run,
        "committed": committed,
        "audit_persisted": audit_persisted,
        "sources": summary_sources,
    }

def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Idempotent PostgreSQL Raw Data Sync Importer for Innovation Ecosystem"
    )
    parser.add_argument(
        "--source",
        nargs="+",
        default=["all"],
        choices=tuple(SOURCE_ALIASES.keys()),
        help="Raw dataset source(s) to sync (default: all)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate, stage, and upsert inside a rolled-back transaction")
    parser.add_argument(
        "--persist-dry-run-audit",
        action="store_true",
        help="In dry-run mode, persist a DRY_RUN_ROLLED_BACK row in raw.raw_import_audit via a separate transaction",
    )
    parser.add_argument(
        "--no-failure-audit",
        action="store_true",
        help="Disable writing FAILED audit records in a separate transaction after rollback",
    )
    parser.add_argument("--verify-sources-only", action="store_true", help="Only verify raw source integrity and SHA-256 checksums")
    parser.add_argument("--strict-baseline", action="store_true", help="Enforce observed baseline file/record counts")
    parser.add_argument("--fail-on-duplicates", action="store_true", help="Abort instead of collapsing identical duplicate PKs")
    parser.add_argument("--allow-noncanonical-files", action="store_true", help="Allow non-canonical JSON filenames in Comtrade cache")
    parser.add_argument("--copy-chunk-size", type=int, default=DEFAULT_COPY_CHUNK_SIZE, help="Rows per COPY FROM STDIN chunk")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Rows per batched fallback insert")
    parser.add_argument("--schema", default=DEFAULT_RAW_SCHEMA, help="Target PostgreSQL schema (default: raw)")
    parser.add_argument("--database", default=None, help="Target PostgreSQL database (default: innovation_ecosystem)")

    args = parser.parse_args(argv)

    if args.verify_sources_only:
        try:
            loaded = verify_and_load_sources(
                sources=args.source,
                fail_on_duplicates=args.fail_on_duplicates,
                allow_noncanonical_files=args.allow_noncanonical_files,
                strict_baseline=args.strict_baseline,
            )
            print("RAW SOURCE VERIFICATION PASSED:")
            for src_name, batch in loaded.items():
                print(
                    f"  {src_name:22s}: files={batch.file_count:3d} rows={len(batch.rows):6d} "
                    f"dups={batch.duplicates_resolved:2d} sha256={batch.checksum_sha256}"
                )
            return 0
        except Exception as exc:
            print(f"RAW SOURCE VERIFICATION FAILED: {exc}", file=sys.stderr)
            return 1

    try:
        report = sync_raw_data(
            sources=args.source,
            dry_run=args.dry_run,
            persist_dry_run_audit=args.persist_dry_run_audit,
            persist_failure_audit=not args.no_failure_audit,
            schema=args.schema,
            database=args.database,
            fail_on_duplicates=args.fail_on_duplicates,
            allow_noncanonical_files=args.allow_noncanonical_files,
            strict_baseline=args.strict_baseline,
            copy_chunk_size=args.copy_chunk_size,
            batch_size=args.batch_size,
        )
        print("RAW SYNC SUMMARY:")
        print(f"  Run ID:          {report['import_run_id']}")
        print(f"  Committed:       {report['committed']} (dry_run={report['dry_run']}, audit_persisted={report['audit_persisted']})")
        for src_name, stats in report["sources"].items():
            print(
                f"  {src_name:22s}: table=raw.{stats['table_name']} upserted={stats['upserted_records']} "
                f"matched={stats['staged_matched_count']} target_count={stats['target_row_count']} "
                f"method={stats['load_method']} status={stats['status']}"
            )
        return 0
    except Exception as exc:
        print(f"RAW SYNC FAILED (ROLLED BACK): {exc}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())
