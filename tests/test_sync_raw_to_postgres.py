import copy
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from scripts.sync_raw_to_postgres import (
    BASELINE_EXPECTED_COUNTS,
    RAW_TABLE_SPECS,
    RawDatabasePreconditionError,
    RawImportExecutionError,
    RawSourceIntegrityError,
    _bulk_load_staging,
    _format_copy_text_cell,
    compute_manifest_sha256,
    compute_sha256,
    load_comtrade_source,
    load_reference_source,
    load_wdi_source,
    main as raw_sync_main,
    resolve_selected_sources,
    sanitize_error_message,
    sync_raw_data,
    verify_and_load_sources,
)

_COPY_ESCAPE_RE = re.compile(r"\\([\\tnr])")
_COPY_ESCAPE_MAP = {"\\": "\\", "t": "\t", "n": "\n", "r": "\r"}


def _unescape_copy_cell(cell: str, col_name: str):
    if cell == r"\N":
        return None
    text = _COPY_ESCAPE_RE.sub(lambda m: _COPY_ESCAPE_MAP[m.group(1)], cell)
    if col_name in (
        "is_total",
        "is_original_classification",
        "is_qty_estimated",
        "is_alt_qty_estimated",
        "is_net_wgt_estimated",
        "is_gross_wgt_estimated",
        "is_reported",
        "is_aggregate",
    ):
        return text == "t"
    if col_name in (
        "reporter_code",
        "partner_code",
        "partner2_code",
        "mot_code",
        "ref_period_id",
        "ref_year",
        "ref_month",
        "qty_unit_code",
        "alt_qty_unit_code",
        "legacy_estimation_flag",
        "batch_reporter_code",
        "batch_period",
        "batch_record_count",
        "year",
        "product_code_int",
        "is_target",
        "is_target_product",
    ):
        return int(text)
    if col_name in (
        "qty",
        "alt_qty",
        "net_wgt",
        "gross_wgt",
        "cif_value",
        "fob_value",
        "primary_value",
        "value",
    ):
        return float(text)
    return text

class StatefulMockRawDatabase:
    def __init__(self):
        self.committed_tables = {
            "raw.comtrade_annual_exports": {},
            "raw.wdi_indicators_long": {},
            "raw.indicator_dictionary": {},
            "raw.country_reference": {},
            "raw.product_reference": {},
            "raw.raw_import_audit": [],
        }

    def new_connection(self, fail_on_pattern: str = "", count_override=None, rowcount_override=None, skip_upsert_tables=None, rollback_error=None):
        return StatefulMockConnection(
            self,
            fail_on_pattern=fail_on_pattern,
            count_override=count_override,
            rowcount_override=rowcount_override,
            skip_upsert_tables=skip_upsert_tables,
            rollback_error=rollback_error,
        )

class StatefulMockCursor:
    def __init__(self, conn, fail_on_pattern: str = "", count_override=None, rowcount_override=None, skip_upsert_tables=None):
        self.conn = conn
        self.fail_on_pattern = fail_on_pattern
        self.count_override = count_override or {}
        self.rowcount_override = rowcount_override or {}
        self.skip_upsert_tables = set(skip_upsert_tables or ())
        self.executed_queries = []
        self.copy_calls = []
        self._last_count = 0
        self.rowcount = -1
        self.closed = False
        self.connection = MagicMock(encoding="UTF8")

    def execute(self, query: str, params=None):
        q_clean = " ".join(query.split())
        self.executed_queries.append((q_clean, params))

        if self.fail_on_pattern and self.fail_on_pattern.lower() in q_clean.lower():
            raise RuntimeError(f"Simulated failure on query matching '{self.fail_on_pattern}'")

        if q_clean.startswith("SELECT pg_advisory_xact_lock"):
            if params:
                self.conn.advisory_locks.append(params[0])
            self.rowcount = -1
        elif q_clean.startswith("CREATE TEMP TABLE "):
            m = re.match(r"CREATE TEMP TABLE (\S+) \(LIKE (\S+)", q_clean)
            if m:
                stg_name, target_name = m.group(1), m.group(2)
                self.conn.staging[stg_name] = {"target": target_name, "columns": None, "rows": []}
            self.rowcount = -1
        elif q_clean.startswith("DROP TABLE IF EXISTS "):
            stg_name = q_clean.replace("DROP TABLE IF EXISTS ", "").rstrip(";")
            self.conn.staging.pop(stg_name, None)
            self.rowcount = -1
        elif q_clean.startswith("INSERT INTO ") and " FROM _stg_" in q_clean and "ON CONFLICT" in q_clean:
            m = re.match(r"INSERT INTO (\S+) \(([^)]+)\) SELECT .* FROM (\S+) ON CONFLICT", q_clean)
            target_name, col_csv, stg_name = m.group(1), m.group(2), m.group(3)
            spec_key = next(k for k, v in RAW_TABLE_SPECS.items() if f"raw.{v.table_name}" == target_name)
            spec = RAW_TABLE_SPECS[spec_key]
            cols = [c.strip() for c in col_csv.split(",")]
            pk_indices = [cols.index(pk_col) for pk_col in spec.pk_columns]
            self.conn.staging[stg_name]["columns"] = cols
            self.conn.staging[stg_name]["pk_indices"] = pk_indices

            stg_rows = self.conn.staging[stg_name]["rows"]
            seen_batch_pks = set()
            for row in stg_rows:
                pk = tuple(row[i] for i in pk_indices)
                if pk in seen_batch_pks:
                    raise RuntimeError("ON CONFLICT DO UPDATE command cannot affect row a second time")
                seen_batch_pks.add(pk)

            if target_name in self.skip_upsert_tables:
                self.rowcount = self.rowcount_override.get(target_name, -1)
            else:
                target_store = self.conn.working_tables[target_name]
                for row in stg_rows:
                    pk = tuple(row[i] for i in pk_indices)
                    target_store[pk] = dict(zip(cols, row))
                self.rowcount = self.rowcount_override.get(target_name, len(stg_rows))
        elif q_clean.startswith("INSERT INTO raw.raw_import_audit"):
            self.conn.working_tables["raw.raw_import_audit"].append(params)
            self.rowcount = 1
        elif " INNER JOIN " in q_clean and q_clean.startswith("SELECT count(*) FROM "):
            m = re.match(r"SELECT count\(\*\) FROM (\S+) AS t INNER JOIN (\S+) AS s ON ", q_clean)
            target_name, stg_name = m.group(1), m.group(2)
            override_key = f"join:{target_name}"
            if override_key in self.count_override:
                self._last_count = self.count_override[override_key]
            else:
                stg_entry = self.conn.staging[stg_name]
                pk_indices = stg_entry["pk_indices"]
                target_store = self.conn.working_tables[target_name]
                self._last_count = sum(
                    1
                    for row in stg_entry["rows"]
                    if tuple(row[i] for i in pk_indices) in target_store
                )
        elif q_clean.startswith("SELECT count(*) FROM "):
            tbl = q_clean.replace("SELECT count(*) FROM ", "").rstrip(";")
            if tbl in self.count_override:
                self._last_count = self.count_override[tbl]
            elif tbl in self.conn.staging:
                self._last_count = len(self.conn.staging[tbl]["rows"])
            elif tbl in self.conn.working_tables:
                self._last_count = len(self.conn.working_tables[tbl])
            else:
                self._last_count = 0

    def copy_expert(self, sql: str, file_obj):
        q_clean = " ".join(sql.split())
        self.copy_calls.append(q_clean)
        if self.fail_on_pattern and self.fail_on_pattern.lower() in q_clean.lower():
            raise RuntimeError(f"Simulated COPY failure matching '{self.fail_on_pattern}'")

        m = re.match(r"COPY (\S+) \(([^)]+)\) FROM STDIN", q_clean)
        stg_name, col_csv = m.group(1), m.group(2)
        cols = [c.strip() for c in col_csv.split(",")]

        content = file_obj.read()
        for line in content.splitlines():
            raw_cells = line.split("\t")
            parsed_row = tuple(_unescape_copy_cell(cell, col_name) for cell, col_name in zip(raw_cells, cols))
            self.conn.staging[stg_name]["rows"].append(parsed_row)

    def fetchone(self):
        return (self._last_count,)

    def close(self):
        self.closed = True

class StatefulMockConnection:
    def __init__(self, db: StatefulMockRawDatabase, fail_on_pattern: str = "", count_override=None, rowcount_override=None, skip_upsert_tables=None, rollback_error=None):
        self.db = db
        self.working_tables = copy.deepcopy(db.committed_tables)
        self.staging = {}
        self.advisory_locks = []
        self.fail_on_pattern = fail_on_pattern
        self.count_override = count_override
        self.rowcount_override = rowcount_override
        self.skip_upsert_tables = skip_upsert_tables
        self.rollback_error = rollback_error
        self.autocommit = False
        self.committed = False
        self.rolled_back = False
        self.closed = False
        self.cursors = []

    def cursor(self):
        cur = StatefulMockCursor(
            self,
            fail_on_pattern=self.fail_on_pattern,
            count_override=self.count_override,
            rowcount_override=self.rowcount_override,
            skip_upsert_tables=self.skip_upsert_tables,
        )
        self.cursors.append(cur)
        return cur

    def commit(self):
        self.db.committed_tables = copy.deepcopy(self.working_tables)
        self.committed = True

    def rollback(self):
        if self.rollback_error is not None:
            raise self.rollback_error
        self.working_tables = copy.deepcopy(self.db.committed_tables)
        self.staging.clear()
        self.rolled_back = True

    def close(self):
        self.closed = True

def _write_comtrade_fixture(base: Path, filename: str, records: list, retrieved_utc="2026-09-30T11:03:10+00:00", omit_retrieved=False):
    cache_dir = base / "data" / "raw" / "comtrade" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "reporterCode": records[0]["reporterCode"] if records else 842,
        "period": int(records[0]["period"]) if records else 2021,
        "count": len(records),
        "data": records,
    }
    if not omit_retrieved and retrieved_utc is not None:
        payload["retrieved_utc"] = retrieved_utc
    fp = cache_dir / filename
    fp.write_text(json.dumps(payload), encoding="utf-8")
    return fp

def _make_comtrade_record(reporter=842, period="2021", cmd="TOTAL", flow="X", partner=0, partner2=0, customs="C00", mot=0, primary_value=1000.0, extra_fields=None):
    rec = {
        "typeCode": "C",
        "freqCode": "A",
        "refPeriodId": int(f"{period}0101"),
        "refYear": int(period),
        "refMonth": 52,
        "period": period,
        "reporterCode": reporter,
        "flowCode": flow,
        "partnerCode": partner,
        "partner2Code": partner2,
        "classificationCode": "H5",
        "classificationSearchCode": "HS",
        "isOriginalClassification": True,
        "cmdCode": cmd,
        "customsCode": customs,
        "mosCode": "0",
        "motCode": mot,
        "qtyUnitCode": -1,
        "qty": None,
        "isQtyEstimated": False,
        "altQtyUnitCode": -1,
        "altQty": None,
        "isAltQtyEstimated": False,
        "netWgt": None,
        "isNetWgtEstimated": False,
        "grossWgt": None,
        "isGrossWgtEstimated": False,
        "cifvalue": None,
        "fobvalue": primary_value,
        "primaryValue": primary_value,
        "legacyEstimationFlag": 0,
        "isReported": True,
        "isAggregate": False,
    }
    if extra_fields:
        rec.update(extra_fields)
    return rec

def _write_wdi_fixture(base: Path, rows: list):
    wdi_dir = base / "data" / "raw" / "wdi"
    wdi_dir.mkdir(parents=True, exist_ok=True)
    fp = wdi_dir / "wdi_raw_long.csv"
    df = pd.DataFrame(rows, columns=["country_code", "country", "year", "variable", "indicator", "value"])
    df.to_csv(fp, index=False)
    return fp

def _write_metadata_fixtures(base: Path):
    meta_dir = base / "data" / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {
            "variable": "rd_expenditure",
            "indicator_code": "GB.XPD.RSDV.GD.ZS",
            "source": "World Bank WDI",
            "unit": "% of GDP",
            "domain": "Innovation Ecosystem",
            "alignment": "Lag (t-2)",
            "description": "GERD share of GDP",
            "unresolved_notes": "30 raw missing",
        }
    ]).to_csv(meta_dir / "indicator_dictionary.csv", index=False)
    pd.DataFrame([
        {
            "country": "United States",
            "iso3": "USA",
            "reporter_code": 842,
            "region": "North America",
            "economic_group": "Advanced",
            "sample_status": "Included",
            "notes": "Benchmark",
        }
    ]).to_csv(meta_dir / "country_list.csv", index=False)
    pd.DataFrame([
        {
            "product_code": 8542,
            "product_name": "Electronic ICs",
            "category": "Computers and Electronics",
            "is_target": 1,
            "hs4_code": 8542,
            "hs4_description": "Electronic integrated circuits",
            "sector": "Computers and Electronics",
            "is_target_product": 1,
        }
    ]).to_csv(meta_dir / "hs4_product_mapping.csv", index=False)

class TestSqlMigrationConsistency(unittest.TestCase):
    def test_new_raw_sql_migrations_define_expected_objects_and_pks(self):
        sql08 = Path("sql/08_create_raw_tables.sql").read_text(encoding="utf-8")
        sql09 = Path("sql/09_create_raw_reference_tables.sql").read_text(encoding="utf-8")

        self.assertIn("CREATE SCHEMA IF NOT EXISTS raw;", sql08)
        self.assertIn("CREATE TABLE IF NOT EXISTS raw.comtrade_annual_exports", sql08)
        self.assertIn("cmd_code VARCHAR(20) NOT NULL", sql08)
        self.assertIn("is_total BOOLEAN NOT NULL CHECK (is_total = (cmd_code = 'TOTAL'))", sql08)
        self.assertIn("raw_payload JSONB NOT NULL", sql08)
        self.assertIn("retrieved_utc TIMESTAMPTZ,", sql08)
        self.assertNotIn("retrieved_utc TIMESTAMPTZ NOT NULL", sql08)
        self.assertRegex(
            sql08,
            re.compile(
                r"PRIMARY KEY \(\s*reporter_code,\s*period,\s*cmd_code,\s*flow_code,\s*partner_code,\s*partner2_code,\s*customs_code,\s*mot_code\s*\)",
                re.MULTILINE,
            ),
        )
        self.assertIn("CREATE TABLE IF NOT EXISTS raw.wdi_indicators_long", sql08)
        self.assertIn("value DOUBLE PRECISION,", sql08)
        self.assertIn("PRIMARY KEY (country_code, year, variable)", sql08)
        self.assertIn("CREATE TABLE IF NOT EXISTS raw.raw_import_audit", sql08)

        self.assertIn("CREATE SCHEMA IF NOT EXISTS raw;", sql09)
        self.assertIn("CREATE TABLE IF NOT EXISTS raw.indicator_dictionary", sql09)
        self.assertIn("variable VARCHAR(100) PRIMARY KEY", sql09)
        self.assertIn("CREATE TABLE IF NOT EXISTS raw.country_reference", sql09)
        self.assertIn("CREATE TABLE IF NOT EXISTS raw.product_reference", sql09)

class TestRawSyncBehaviour(unittest.TestCase):
    def test_comtrade_composite_pk_total_and_missing_retrieved_utc(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_comtrade_fixture(
                base,
                "comtrade_842_2021.json",
                [
                    _make_comtrade_record(reporter=842, period="2021", cmd="TOTAL", primary_value=1.7e12),
                    _make_comtrade_record(reporter=842, period="2021", cmd="8542", primary_value=4.2e10),
                    _make_comtrade_record(reporter=842, period="2021", cmd="8542", partner2=156, primary_value=1.1e9),
                ],
                omit_retrieved=True,
            )

            db = StatefulMockRawDatabase()
            conn_log = []
            def make_conn():
                c = db.new_connection()
                conn_log.append(c)
                return c

            report = sync_raw_data(sources="comtrade", base_dir=base, connect_fn=make_conn)
            self.assertTrue(report["committed"])
            self.assertEqual(report["sources"]["comtrade"]["staged_matched_count"], 3)

            stored = db.committed_tables["raw.comtrade_annual_exports"]
            self.assertEqual(len(stored), 3)

            total_row = stored[(842, "2021", "TOTAL", "X", 0, 0, "C00", 0)]
            self.assertEqual(total_row["cmd_code"], "TOTAL")
            self.assertIs(total_row["is_total"], True)
            self.assertIsNone(total_row["retrieved_utc"])
            self.assertEqual(json.loads(total_row["raw_payload"])["cmdCode"], "TOTAL")

            prod_row = stored[(842, "2021", "8542", "X", 0, 0, "C00", 0)]
            self.assertEqual(prod_row["cmd_code"], "8542")
            self.assertIs(prod_row["is_total"], False)
            self.assertIsInstance(prod_row["cmd_code"], str)

            p2_row = stored[(842, "2021", "8542", "X", 0, 156, "C00", 0)]
            self.assertEqual(p2_row["partner2_code"], 156)

            queries = [q for q, _ in conn_log[0].cursors[0].executed_queries]
            lock_idx = next(i for i, q in enumerate(queries) if "pg_advisory_xact_lock" in q)
            create_idx = next(i for i, q in enumerate(queries) if "CREATE TEMP TABLE _stg_comtrade_annual_exports" in q)
            join_idx = next(i for i, q in enumerate(queries) if "INNER JOIN _stg_comtrade_annual_exports" in q)
            drop_indices = [i for i, q in enumerate(queries) if "DROP TABLE IF EXISTS _stg_comtrade_annual_exports" in q]
            self.assertLess(lock_idx, create_idx)
            self.assertLess(join_idx, max(drop_indices))
            self.assertEqual(conn_log[0].advisory_locks, ["raw.comtrade_annual_exports"])

    def test_wdi_composite_pk_strict_null_and_namibia_na_preservation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_wdi_fixture(
                base,
                [
                    ("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.45),
                    ("USA", "United States", 2021, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", None),
                    ("KOR", "Korea, Rep.", 2020, "fdi", "BX.KLT.DINV.WD.GD.ZS", 0.0),
                    ("NA", "Namibia", 2020, "fdi", "NA", 1.25),
                ],
            )

            db = StatefulMockRawDatabase()
            report = sync_raw_data(sources="wdi", base_dir=base, connect_fn=lambda: db.new_connection())
            self.assertTrue(report["committed"])

            stored = db.committed_tables["raw.wdi_indicators_long"]
            self.assertEqual(len(stored), 4)
            self.assertAlmostEqual(stored[("USA", 2020, "rd_expenditure")]["value"], 3.45)
            self.assertIsNone(stored[("USA", 2021, "rd_expenditure")]["value"])
            self.assertEqual(stored[("KOR", 2020, "fdi")]["value"], 0.0)
            self.assertEqual(stored[("NA", 2020, "fdi")]["country_code"], "NA")
            self.assertEqual(stored[("NA", 2020, "fdi")]["indicator"], "NA")

    def test_post_upsert_validation_catches_incomplete_upserts_on_populated_tables(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_wdi_fixture(
                base,
                [
                    ("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.45),
                    ("DEU", "Germany", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.14),
                ],
            )
            db = StatefulMockRawDatabase()
            sync_raw_data(sources="wdi", base_dir=base, connect_fn=lambda: db.new_connection())
            self.assertEqual(len(db.committed_tables["raw.wdi_indicators_long"]), 2)

            _write_wdi_fixture(base, [("JPN", "Japan", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.26)])

            incomplete_conn = db.new_connection(skip_upsert_tables={"raw.wdi_indicators_long"})
            with self.assertRaises(RawImportExecutionError) as ctx:
                sync_raw_data(
                    sources="wdi",
                    base_dir=base,
                    connect_fn=lambda: incomplete_conn,
                    persist_failure_audit=False,
                )
            self.assertIn("staging join verification failed", str(ctx.exception).lower())
            self.assertTrue(incomplete_conn.rolled_back)
            self.assertNotIn(("JPN", 2020, "rd_expenditure"), db.committed_tables["raw.wdi_indicators_long"])

            rowcount_fail_conn = db.new_connection(rowcount_override={"raw.wdi_indicators_long": 0})
            with self.assertRaises(RawImportExecutionError) as ctx2:
                sync_raw_data(
                    sources="wdi",
                    base_dir=base,
                    connect_fn=lambda: rowcount_fail_conn,
                    persist_failure_audit=False,
                )
            self.assertIn("rowcount mismatch", str(ctx2.exception).lower())
            self.assertTrue(rowcount_fail_conn.rolled_back)

            inc_report = sync_raw_data(sources="wdi", base_dir=base, connect_fn=lambda: db.new_connection())
            self.assertEqual(inc_report["sources"]["wdi"]["staged_matched_count"], 1)
            self.assertEqual(inc_report["sources"]["wdi"]["target_row_count"], 3)
            self.assertEqual(len(db.committed_tables["raw.wdi_indicators_long"]), 3)

    def test_duplicate_handling_identical_collapse_vs_conflict_and_canonical_filenames(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_comtrade_fixture(
                base,
                "comtrade_842_2021.json",
                [_make_comtrade_record(reporter=842, period="2021", cmd="8542", primary_value=100.0)],
            )
            bad_file = base / "data" / "raw" / "comtrade" / "cache" / "comtrade_842_2021_backup.json"
            bad_file.write_text("{}", encoding="utf-8")
            with self.assertRaises(RawSourceIntegrityError) as ctx_fn:
                load_comtrade_source(base_dir=base)
            self.assertIn("non-canonical", str(ctx_fn.exception).lower())
            bad_file.unlink()

            _write_comtrade_fixture(
                base,
                "comtrade_842_2021.json",
                [
                    _make_comtrade_record(reporter=842, period="2021", cmd="8542", primary_value=100.0),
                    _make_comtrade_record(reporter=842, period="2021", cmd="8542", primary_value=100.0),
                ],
            )
            _write_wdi_fixture(
                base,
                [
                    ("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.10),
                    ("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.10),
                ],
            )
            with self.assertRaises(RawSourceIntegrityError):
                load_comtrade_source(base_dir=base, fail_on_duplicates=True)
            with self.assertRaises(RawSourceIntegrityError):
                load_wdi_source(base_dir=base, fail_on_duplicates=True)

            db = StatefulMockRawDatabase()
            report = sync_raw_data(sources=("comtrade", "wdi"), base_dir=base, connect_fn=lambda: db.new_connection())
            self.assertEqual(report["sources"]["comtrade"]["duplicates_resolved"], 1)
            self.assertEqual(report["sources"]["wdi"]["duplicates_resolved"], 1)

            _write_comtrade_fixture(
                base,
                "comtrade_842_2021.json",
                [
                    _make_comtrade_record(reporter=842, period="2021", cmd="8542", primary_value=100.0),
                    _make_comtrade_record(reporter=842, period="2021", cmd="8542", primary_value=250.0),
                ],
            )
            with self.assertRaises(RawSourceIntegrityError) as ctx_conflict_c:
                load_comtrade_source(base_dir=base, fail_on_duplicates=False)
            self.assertIn("conflicting duplicate", str(ctx_conflict_c.exception).lower())

            _write_wdi_fixture(
                base,
                [
                    ("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.10),
                    ("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.45),
                ],
            )
            with self.assertRaises(RawSourceIntegrityError) as ctx_conflict_w:
                load_wdi_source(base_dir=base, fail_on_duplicates=False)
            self.assertIn("conflicting duplicate", str(ctx_conflict_w.exception).lower())

    def test_numeric_validation_rejects_fractional_ints_infinity_and_bad_literals(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_wdi_fixture(base, [("USA", "United States", "2020.5", "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.45)])
            with self.assertRaises(RawSourceIntegrityError) as ctx1:
                load_wdi_source(base_dir=base)
            self.assertIn("non-integral", str(ctx1.exception).lower())

            _write_wdi_fixture(base, [("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", "inf")])
            with self.assertRaises(RawSourceIntegrityError) as ctx2:
                load_wdi_source(base_dir=base)
            self.assertIn("non-finite", str(ctx2.exception).lower())

            _write_wdi_fixture(base, [("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", "not_a_number")])
            with self.assertRaises(RawSourceIntegrityError) as ctx3:
                load_wdi_source(base_dir=base)
            self.assertIn("invalid float", str(ctx3.exception).lower())

            _write_comtrade_fixture(
                base,
                "comtrade_842_2021.json",
                [_make_comtrade_record(extra_fields={"qty": "bad_qty"})],
            )
            with self.assertRaises(RawSourceIntegrityError) as ctx4:
                load_comtrade_source(base_dir=base)
            self.assertIn("qty", str(ctx4.exception))

    def test_idempotent_repeated_imports_and_separate_audit_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_comtrade_fixture(
                base,
                "comtrade_842_2021.json",
                [
                    _make_comtrade_record(reporter=842, period="2021", cmd="TOTAL", primary_value=1000.0),
                    _make_comtrade_record(reporter=842, period="2021", cmd="8542", primary_value=500.0),
                ],
            )
            _write_wdi_fixture(base, [("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.45)])
            _write_metadata_fixtures(base)

            db = StatefulMockRawDatabase()

            dry_no_audit = sync_raw_data(
                sources=("comtrade", "wdi"),
                base_dir=base,
                connect_fn=lambda: db.new_connection(),
                dry_run=True,
                persist_dry_run_audit=False,
            )
            self.assertFalse(dry_no_audit["committed"])
            self.assertFalse(dry_no_audit["audit_persisted"])
            self.assertEqual(len(db.committed_tables["raw.comtrade_annual_exports"]), 0)
            self.assertEqual(len(db.committed_tables["raw.raw_import_audit"]), 0)

            dry_with_audit = sync_raw_data(
                sources=("comtrade", "wdi"),
                base_dir=base,
                connect_fn=lambda: db.new_connection(),
                dry_run=True,
                persist_dry_run_audit=True,
            )
            self.assertFalse(dry_with_audit["committed"])
            self.assertTrue(dry_with_audit["audit_persisted"])
            self.assertEqual(len(db.committed_tables["raw.comtrade_annual_exports"]), 0)
            self.assertEqual(len(db.committed_tables["raw.wdi_indicators_long"]), 0)
            self.assertEqual(len(db.committed_tables["raw.raw_import_audit"]), 2)
            self.assertTrue(all(row[8] == "DRY_RUN_ROLLED_BACK" and row[9] is True for row in db.committed_tables["raw.raw_import_audit"]))

            sync_raw_data(sources="all", base_dir=base, connect_fn=lambda: db.new_connection())
            _write_comtrade_fixture(
                base,
                "comtrade_842_2021.json",
                [
                    _make_comtrade_record(reporter=842, period="2021", cmd="TOTAL", primary_value=1000.0),
                    _make_comtrade_record(reporter=842, period="2021", cmd="8542", primary_value=777.0),
                ],
            )
            sync_raw_data(sources="all", base_dir=base, connect_fn=lambda: db.new_connection())
            self.assertEqual(len(db.committed_tables["raw.comtrade_annual_exports"]), 2)
            self.assertEqual(
                db.committed_tables["raw.comtrade_annual_exports"][(842, "2021", "8542", "X", 0, 0, "C00", 0)]["primary_value"],
                777.0,
            )

    def test_transaction_rollback_failure_audit_and_audit_failure_isolation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_comtrade_fixture(
                base,
                "comtrade_842_2021.json",
                [_make_comtrade_record(reporter=842, period="2021", cmd="TOTAL", primary_value=1000.0)],
            )
            _write_wdi_fixture(base, [("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.45)])

            db = StatefulMockRawDatabase()

            with self.assertRaises(RawImportExecutionError) as ctx:
                sync_raw_data(
                    sources=("comtrade", "wdi"),
                    base_dir=base,
                    connect_fn=lambda: db.new_connection(fail_on_pattern="raw.wdi_indicators_long"),
                    audit_connect_fn=lambda: db.new_connection(),
                )
            self.assertIn("rolled back", str(ctx.exception).lower())
            self.assertEqual(len(db.committed_tables["raw.comtrade_annual_exports"]), 0)
            self.assertEqual(len(db.committed_tables["raw.wdi_indicators_long"]), 0)
            self.assertEqual(len(db.committed_tables["raw.raw_import_audit"]), 2)
            self.assertTrue(all(row[8] == "FAILED" for row in db.committed_tables["raw.raw_import_audit"]))

            with self.assertRaises(RawImportExecutionError) as ctx_hide:
                sync_raw_data(
                    sources="wdi",
                    base_dir=base,
                    connect_fn=lambda: db.new_connection(
                        fail_on_pattern="raw.wdi_indicators_long",
                        rollback_error=RuntimeError("socket closed during rollback"),
                    ),
                    audit_connect_fn=lambda: (_ for _ in ()).throw(RuntimeError("audit DB down")),
                )
            self.assertIn("Simulated failure", str(ctx_hide.exception))

    def test_password_sanitization_longest_first_and_cause_suppression(self):
        msg = "err: secret_pw_longer_123 and secret_pw and postgresql://postgres:secret_pw_longer_123@host/db"
        clean = sanitize_error_message(msg, ["secret_pw", "secret_pw_longer_123"])
        self.assertNotIn("secret_pw", clean)
        self.assertEqual(clean.count("********"), 3)

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_wdi_fixture(base, [("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.45)])

            with self.assertRaises(RawDatabasePreconditionError):
                sync_raw_data(sources="wdi", base_dir=base, schema="research", connect_fn=lambda: None)
            with self.assertRaises(RawDatabasePreconditionError):
                sync_raw_data(sources="wdi", base_dir=base, database="other_db", connect_fn=lambda: None)

            with self.assertRaises(RawImportExecutionError) as exc_ctx:
                sync_raw_data(
                    sources="wdi",
                    base_dir=base,
                    connection_url="postgresql://postgres:TopSecretPass!@localhost:5432/innovation_ecosystem",
                    connect_fn=lambda: (_ for _ in ()).throw(RuntimeError("auth failed for TopSecretPass!")),
                )
            self.assertIsNone(exc_ctx.exception.__cause__)
            self.assertNotIn("TopSecretPass!", str(exc_ctx.exception))
            self.assertIn("********", str(exc_ctx.exception))

            db = StatefulMockRawDatabase()
            with patch.object(StatefulMockCursor, "copy_expert", side_effect=RuntimeError("COPY leaked UltraSecret_Password!")):
                with self.assertRaises(RawImportExecutionError) as exc_ctx3:
                    sync_raw_data(
                        sources="wdi",
                        base_dir=base,
                        password="UltraSecret_Password!",
                        connect_fn=lambda: db.new_connection(),
                        audit_connect_fn=lambda: db.new_connection(),
                    )
            self.assertIsNone(exc_ctx3.exception.__cause__)
            self.assertNotIn("UltraSecret_Password!", str(exc_ctx3.exception))
            audit_notes = db.committed_tables["raw.raw_import_audit"][-1][11]
            self.assertNotIn("UltraSecret_Password!", audit_notes)
            self.assertIn("********", audit_notes)

    def test_copy_single_pass_json_backslash_escapes_sql_syntax_and_execute_values_fallback(self):
        payload_rec = _make_comtrade_record(
            reporter=842,
            period="2021",
            cmd="8542",
            extra_fields={"cmdDesc": "line1\\nline2\ttabbed\nnewline"},
        )
        encoded = json.dumps(payload_rec, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        wire_cell = _format_copy_text_cell(encoded)
        decoded_cell = _unescape_copy_cell(wire_cell, "raw_payload")
        self.assertEqual(decoded_cell, encoded)
        self.assertEqual(json.loads(decoded_cell)["cmdDesc"], "line1\\nline2\ttabbed\nnewline")

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_wdi_fixture(base, [("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", None)])

            db = StatefulMockRawDatabase()
            conn = db.new_connection()
            sync_raw_data(sources="wdi", base_dir=base, connect_fn=lambda: conn)
            self.assertIn("NULL E'\\\\N'", conn.cursors[0].copy_calls[0])

            with self.assertRaises(ValueError):
                sync_raw_data(sources="wdi", base_dir=base, copy_chunk_size=0, connect_fn=lambda: None)
            with self.assertRaises(ValueError):
                sync_raw_data(sources="wdi", base_dir=base, batch_size=-5, connect_fn=lambda: None)

            ev_cursor = MagicMock()
            del ev_cursor.copy_expert
            with patch("scripts.sync_raw_to_postgres.execute_values") as mock_ev:
                mode = _bulk_load_staging(ev_cursor, "_stg_wdi_indicators_long", ("country_code", "value"), [("USA", None)], batch_size=500)
                self.assertEqual(mode, "execute_values")
                mock_ev.assert_called_once()

            em_cursor = MagicMock()
            del em_cursor.copy_expert
            del em_cursor.mogrify
            em_cursor.rowcount = 1
            em_cursor.fetchone.return_value = (1,)
            em_conn = MagicMock()
            em_conn.cursor.return_value = em_cursor
            report = sync_raw_data(sources="wdi", base_dir=base, connect_fn=lambda: em_conn)
            self.assertEqual(report["sources"]["wdi"]["load_method"], "executemany")
            em_cursor.executemany.assert_called_once()
            em_conn.commit.assert_called_once()

        self.assertEqual(resolve_selected_sources("comtrade"), ("comtrade",))
        self.assertEqual(resolve_selected_sources("wdi"), ("wdi",))

    def test_sha256_verification_success_and_mismatch_abort(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            json_fp = _write_comtrade_fixture(
                base,
                "comtrade_842_2021.json",
                [_make_comtrade_record(reporter=842, period="2021", cmd="8542", primary_value=123.0)],
            )
            wdi_fp = _write_wdi_fixture(
                base,
                [("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.45)],
            )

            expected = {"wdi": compute_sha256(wdi_fp), "comtrade_842_2021.json": compute_sha256(json_fp)}
            manifest = compute_manifest_sha256({"data/raw/comtrade/cache/comtrade_842_2021.json": expected["comtrade_842_2021.json"]})
            expected["comtrade_manifest"] = manifest

            batches = verify_and_load_sources(sources=("comtrade", "wdi"), base_dir=base, expected_checksums=expected)
            self.assertEqual(batches["wdi"].checksum_sha256, expected["wdi"])
            self.assertEqual(batches["comtrade"].checksum_sha256, manifest)

            with self.assertRaises(RawSourceIntegrityError) as ctx:
                verify_and_load_sources(sources="wdi", base_dir=base, expected_checksums={"wdi": "0" * 64})
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

            bad_payload = json.loads(json_fp.read_text(encoding="utf-8"))
            bad_payload["count"] = 99
            json_fp.write_text(json.dumps(bad_payload), encoding="utf-8")
            with self.assertRaises(RawSourceIntegrityError) as ctx2:
                load_comtrade_source(base_dir=base)
            self.assertIn("Record count mismatch", str(ctx2.exception))

    def test_real_repository_raw_sources_pass_read_only_baseline_verification(self):
        batches = verify_and_load_sources(sources="all", base_dir=".", strict_baseline=True)
        self.assertEqual(set(batches.keys()), set(BASELINE_EXPECTED_COUNTS.keys()))
        self.assertEqual(batches["comtrade"].file_count, 288)
        self.assertEqual(len(batches["comtrade"].rows), 89204)
        self.assertEqual(batches["comtrade"].duplicates_resolved, 0)
        self.assertEqual(len(batches["wdi"].rows), 7200)
        self.assertEqual(batches["wdi"].duplicates_resolved, 0)
        self.assertEqual(len(batches["indicator_dictionary"].rows), 22)
        self.assertEqual(len(batches["country_reference"].rows), 18)
        self.assertEqual(len(batches["product_reference"].rows), 324)

        total_comtrade_rows = [r for r in batches["comtrade"].rows if r[2] == "TOTAL"]
        self.assertEqual(len(total_comtrade_rows), 288)
        missing_retrieved = [r for r in batches["comtrade"].rows if r[40] is None]
        self.assertGreater(len(missing_retrieved), 0)
        null_wdi = [r for r in batches["wdi"].rows if r[5] is None]
        self.assertEqual(len(null_wdi), 639)

        with patch("sys.stdout"):
            exit_code = raw_sync_main(["--verify-sources-only", "--strict-baseline"])
        self.assertEqual(exit_code, 0)

    def test_database_allowlist_controls_validation_targets_safely(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            _write_wdi_fixture(base, [("USA", "United States", 2020, "rd_expenditure", "GB.XPD.RSDV.GD.ZS", 3.45)])

            with patch.dict(os.environ, {}, clear=True):
                db_def = StatefulMockRawDatabase()
                res_def = sync_raw_data(sources="wdi", base_dir=base, connect_fn=lambda: db_def.new_connection(), audit_connect_fn=lambda: db_def.new_connection())
                self.assertTrue(res_def["committed"])
                with self.assertRaises(RawDatabasePreconditionError):
                    sync_raw_data(sources="wdi", base_dir=base, database="innovation_ecosystem_stage2_val", connect_fn=lambda: None)

            with patch.dict(os.environ, {"INNOVATION_RAW_ALLOWED_DATABASES": "innovation_ecosystem_stage2_val"}, clear=False):
                db_val = StatefulMockRawDatabase()
                res_val = sync_raw_data(sources="wdi", base_dir=base, database="innovation_ecosystem_stage2_val", connect_fn=lambda: db_val.new_connection(), audit_connect_fn=lambda: db_val.new_connection())
                self.assertTrue(res_val["committed"])
                with self.assertRaises(RawDatabasePreconditionError):
                    sync_raw_data(sources="wdi", base_dir=base, database="unauthorized_other_db", connect_fn=lambda: None)

            with patch.dict(os.environ, {"INNOVATION_RAW_ALLOWED_DATABASES": "innovation_ecosystem_stage2_val, qa_validation_db"}, clear=False):
                db_qa = StatefulMockRawDatabase()
                res_qa = sync_raw_data(sources="wdi", base_dir=base, database="qa_validation_db", connect_fn=lambda: db_qa.new_connection(), audit_connect_fn=lambda: db_qa.new_connection())
                self.assertTrue(res_qa["committed"])

            with patch.dict(os.environ, {"INNOVATION_RAW_ALLOWED_DATABASES": " , * , bad db, bad;name , "}, clear=False):
                with self.assertRaises(RawDatabasePreconditionError):
                    sync_raw_data(sources="wdi", base_dir=base, database="other_db", connect_fn=lambda: None)
                with self.assertRaises(RawDatabasePreconditionError):
                    sync_raw_data(sources="wdi", base_dir=base, database="*", connect_fn=lambda: None)
                with self.assertRaises(RawDatabasePreconditionError):
                    sync_raw_data(sources="wdi", base_dir=base, database="bad;name", connect_fn=lambda: None)
                db_still_ok = StatefulMockRawDatabase()
                res_still_ok = sync_raw_data(sources="wdi", base_dir=base, connect_fn=lambda: db_still_ok.new_connection(), audit_connect_fn=lambda: db_still_ok.new_connection())
                self.assertTrue(res_still_ok["committed"])

if __name__ == "__main__":
    unittest.main()
