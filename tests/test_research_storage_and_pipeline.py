import hashlib
import json
import os
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_pipeline
from capability_analysis.capability_analysis import calculate_all_densities
from data_preparation.build_gravity_panel import build_gravity_panel
from data_preparation.build_panel import build_layer_b_panels
from data_preparation.prepare_data import run_data_preparation
from src.data_contracts import validate_layer_a_contracts, validate_layer_b_contracts
from src.econometrics.firth_logit import run_layer_b_models
from src.storage import (
    RESEARCH_TABLE_SPECS,
    FileSystemResearchRepository,
    InMemoryResearchRepository,
    ResearchRepository,
    create_research_repository,
    get_storage_backend_name,
)
from src.storage.postgresql import DataRepositoryConnectionError, DataRepositoryQueryError
from src.storage.research_interface import validate_research_dataframe
from src.storage.research_postgresql import PostgreSQLResearchRepository
from src.trajectory.dtw_engine import evaluate_dtw_clustering


SQLITE_SCHEMA_DDL = """
CREATE TABLE raw__comtrade_annual_exports (
    reporter_code INTEGER NOT NULL,
    period TEXT NOT NULL,
    cmd_code TEXT NOT NULL,
    flow_code TEXT NOT NULL,
    partner_code INTEGER NOT NULL,
    partner2_code INTEGER NOT NULL,
    customs_code TEXT NOT NULL,
    mot_code INTEGER NOT NULL,
    is_total INTEGER NOT NULL,
    type_code TEXT,
    freq_code TEXT,
    ref_period_id INTEGER,
    ref_year INTEGER,
    ref_month INTEGER,
    classification_code TEXT,
    classification_search_code TEXT,
    is_original_classification INTEGER,
    mos_code TEXT,
    qty_unit_code INTEGER,
    qty REAL,
    is_qty_estimated INTEGER,
    alt_qty_unit_code INTEGER,
    alt_qty REAL,
    is_alt_qty_estimated INTEGER,
    net_wgt REAL,
    is_net_wgt_estimated INTEGER,
    gross_wgt REAL,
    is_gross_wgt_estimated INTEGER,
    cif_value REAL,
    fob_value REAL,
    primary_value REAL,
    legacy_estimation_flag INTEGER,
    is_reported INTEGER,
    is_aggregate INTEGER,
    raw_payload TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    source_file_sha256 TEXT NOT NULL,
    batch_reporter_code INTEGER,
    batch_period INTEGER,
    batch_record_count INTEGER,
    retrieved_utc TEXT,
    ingested_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (reporter_code, period, cmd_code, flow_code, partner_code, partner2_code, customs_code, mot_code)
);

CREATE TABLE raw__wdi_indicators_long (
    country_code TEXT NOT NULL,
    country TEXT NOT NULL,
    year INTEGER NOT NULL,
    variable TEXT NOT NULL,
    indicator TEXT NOT NULL,
    value REAL,
    source_filename TEXT NOT NULL,
    source_file_sha256 TEXT NOT NULL,
    ingested_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    updated_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_code, year, variable)
);

CREATE TABLE raw__indicator_dictionary (
    variable TEXT PRIMARY KEY,
    indicator_code TEXT NOT NULL,
    source TEXT NOT NULL,
    unit TEXT NOT NULL,
    domain TEXT NOT NULL,
    alignment TEXT NOT NULL,
    description TEXT NOT NULL,
    unresolved_notes TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    source_file_sha256 TEXT NOT NULL
);

CREATE TABLE raw__country_reference (
    iso3 TEXT PRIMARY KEY,
    country TEXT NOT NULL UNIQUE,
    reporter_code INTEGER NOT NULL UNIQUE,
    region TEXT NOT NULL,
    economic_group TEXT NOT NULL,
    sample_status TEXT NOT NULL,
    notes TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    source_file_sha256 TEXT NOT NULL
);

CREATE TABLE raw__product_reference (
    product_code TEXT PRIMARY KEY,
    product_code_int INTEGER NOT NULL UNIQUE,
    hs4_code TEXT NOT NULL UNIQUE,
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    is_target INTEGER NOT NULL CHECK (is_target IN (0, 1)),
    hs4_description TEXT NOT NULL,
    sector TEXT NOT NULL,
    is_target_product INTEGER NOT NULL CHECK (is_target_product IN (0, 1)),
    source_filename TEXT NOT NULL,
    source_file_sha256 TEXT NOT NULL
);

CREATE TABLE research__pipeline_runs (
    run_id TEXT PRIMARY KEY,
    pipeline_name TEXT NOT NULL,
    backend TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('RUNNING', 'SUCCEEDED', 'FAILED', 'ROLLED_BACK')),
    stage_summary TEXT NOT NULL DEFAULT '{}',
    source_checksums TEXT NOT NULL DEFAULT '{}',
    started_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    completed_utc TEXT,
    error_message TEXT
);

CREATE TABLE research__dataset_registry (
    registry_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    table_name TEXT NOT NULL,
    run_id TEXT NOT NULL REFERENCES research__pipeline_runs (run_id),
    row_count INTEGER NOT NULL,
    column_count INTEGER NOT NULL,
    schema_signature TEXT NOT NULL,
    source_checksums TEXT NOT NULL DEFAULT '{}',
    output_checksum TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK (status IN ('STAGED', 'PUBLISHED', 'SUPERSEDED', 'FAILED')),
    created_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    published_utc TEXT,
    notes TEXT,
    UNIQUE (dataset_id, version_id)
);

CREATE UNIQUE INDEX uq_dataset_registry_active
    ON research__dataset_registry (dataset_id)
    WHERE is_active = 1;

CREATE TABLE research__layer_a_capability_panel (
    country TEXT NOT NULL,
    year INTEGER NOT NULL,
    product_code TEXT NOT NULL,
    export_value_usd REAL NOT NULL CHECK (export_value_usd >= 0.0),
    trade_status TEXT NOT NULL,
    total_merchandise_exports_usd REAL NOT NULL CHECK (total_merchandise_exports_usd >= 0.0),
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    is_target INTEGER NOT NULL CHECK (is_target IN (0, 1)),
    rca REAL,
    capability REAL,
    run_id TEXT NOT NULL REFERENCES research__pipeline_runs (run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country, year, product_code)
);

CREATE TABLE research__layer_a_gravity_panel (
    country TEXT NOT NULL,
    year INTEGER NOT NULL,
    product_code TEXT NOT NULL,
    export_value_usd REAL NOT NULL CHECK (export_value_usd >= 0.0),
    trade_status TEXT NOT NULL,
    total_merchandise_exports_usd REAL NOT NULL CHECK (total_merchandise_exports_usd >= 0.0),
    product_name TEXT NOT NULL,
    category TEXT NOT NULL,
    is_target INTEGER NOT NULL CHECK (is_target IN (0, 1)),
    rca REAL,
    capability REAL,
    density_lag2 REAL,
    lagged_density REAL,
    fdi_lag2 REAL,
    fixed_broadband_lag2 REAL,
    gdp_current_usd_lag2 REAL,
    government_education_lag2 REAL,
    hightech_exports_lag2 REAL,
    internet_users_lag2 REAL,
    manufacturing_value_added_lag2 REAL,
    merchandise_exports_total_lag2 REAL,
    patent_nonresident_lag2 REAL,
    patent_resident_lag2 REAL,
    population_total_lag2 REAL,
    rd_expenditure_lag2 REAL,
    researchers_rd_lag2 REAL,
    scientific_publications_lag2 REAL,
    tertiary_enrolment_lag2 REAL,
    trade_openness_lag2 REAL,
    log_export_value REAL NOT NULL CHECK (log_export_value >= 0.0),
    run_id TEXT NOT NULL REFERENCES research__pipeline_runs (run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country, year, product_code)
);

CREATE TABLE research__loco_density_all_years (
    country TEXT NOT NULL,
    year INTEGER NOT NULL,
    product_code TEXT NOT NULL,
    density REAL NOT NULL CHECK (density >= 0.0 AND density <= 1.0),
    run_id TEXT NOT NULL REFERENCES research__pipeline_runs (run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country, year, product_code)
);

CREATE TABLE research__layer_b_target_panel (
    country TEXT NOT NULL,
    year INTEGER NOT NULL,
    product_code TEXT NOT NULL,
    export_value_usd REAL NOT NULL CHECK (export_value_usd >= 0.0),
    trade_status TEXT NOT NULL,
    total_merchandise_exports_usd REAL NOT NULL CHECK (total_merchandise_exports_usd >= 0.0),
    product_name TEXT NOT NULL,
    sector TEXT NOT NULL,
    is_target INTEGER NOT NULL CHECK (is_target IN (0, 1)),
    rca REAL,
    capability REAL,
    density_lag2 REAL,
    lagged_density REAL,
    capability_lag2 REAL,
    product_entry REAL,
    fdi_lag2 REAL,
    fixed_broadband_lag2 REAL,
    gdp_current_usd_lag2 REAL,
    government_education_lag2 REAL,
    hightech_exports_lag2 REAL,
    internet_users_lag2 REAL,
    manufacturing_value_added_lag2 REAL,
    merchandise_exports_total_lag2 REAL,
    patent_nonresident_lag2 REAL,
    patent_resident_lag2 REAL,
    population_total_lag2 REAL,
    rd_expenditure_lag2 REAL,
    researchers_rd_lag2 REAL,
    scientific_publications_lag2 REAL,
    tertiary_enrolment_lag2 REAL,
    trade_openness_lag2 REAL,
    run_id TEXT NOT NULL REFERENCES research__pipeline_runs (run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country, year, product_code)
);
"""


def _unescape_copy_field(raw_val: str):
    if raw_val == r"\N":
        return None
    out = []
    i = 0
    while i < len(raw_val):
        ch = raw_val[i]
        if ch == "\\" and i + 1 < len(raw_val):
            nxt = raw_val[i + 1]
            if nxt == "t":
                out.append("\t")
            elif nxt == "n":
                out.append("\n")
            elif nxt == "r":
                out.append("\r")
            elif nxt == "\\":
                out.append("\\")
            else:
                out.append(nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)

def _translate_pg_sql_to_sqlite(sql: str) -> str:
    translated = sql.replace("raw.", "raw__").replace("research.", "research__")
    translated = translated.replace("%s", "?")
    translated = re.sub(r"\bis_total\s*=\s*FALSE\b", "is_total = 0", translated)
    translated = re.sub(r"\bis_total\s*=\s*TRUE\b", "is_total = 1", translated)
    translated = re.sub(r"\bis_active\s*=\s*FALSE\b", "is_active = 0", translated)
    translated = re.sub(r"\bis_active\s*=\s*TRUE\b", "is_active = 1", translated)
    return translated

class _SQLitePGCursorWrapper:
    def __init__(self, db_conn: sqlite3.Connection, state: dict, supports_copy_expert: bool = True):
        self._cur = db_conn.cursor()
        self._state = state
        self._supports_copy_expert = supports_copy_expert
        self.itersize = 2000

    @property
    def description(self):
        return self._cur.description

    def execute(self, sql: str, params=None):
        q = _translate_pg_sql_to_sqlite(sql)
        self._state["queries"].append(q)
        if params:
            norm_params = tuple(
                int(p) if isinstance(p, bool) else p for p in params
            )
            return self._cur.execute(q, norm_params)
        return self._cur.execute(q)

    def executemany(self, sql: str, seq_of_params):
        q = _translate_pg_sql_to_sqlite(sql)
        self._state["queries"].append(q)
        cleaned = [
            tuple(int(p) if isinstance(p, bool) else p for p in row)
            for row in seq_of_params
        ]
        return self._cur.executemany(q, cleaned)

    def fetchall(self):
        return self._cur.fetchall()

    def fetchone(self):
        return self._cur.fetchone()

    def fetchmany(self, size: int):
        self._state["fetchmany_sizes"].append(size)
        return self._cur.fetchmany(size)

    def close(self):
        self._cur.close()

class _CopyCapableSQLiteCursor(_SQLitePGCursorWrapper):
    def copy_expert(self, sql: str, buf):
        match = re.match(
            r"^\s*COPY\s+([A-Za-z0-9_]+)\s*\(([^)]+)\)\s+FROM\s+STDIN",
            sql,
            re.IGNORECASE,
        )
        if not match:
            raise ValueError(f"Unexpected COPY statement in test: {sql}")
        table_name = match.group(1)
        cols = [c.strip() for c in match.group(2).split(",")]
        text_payload = buf.read()
        rows = []
        for line in text_payload.splitlines():
            if not line:
                continue
            fields = line.split("\t")
            rows.append(tuple(_unescape_copy_field(f) for f in fields))
        placeholders = ", ".join(["?"] * len(cols))
        insert_sql = f"INSERT INTO {table_name} ({', '.join(cols)}) VALUES ({placeholders})"
        self._cur.executemany(insert_sql, rows)
        self._state["copy_calls"].append({"table": table_name, "rows": len(rows)})

class _SQLitePGConnectionProxy:
    def __init__(self, db_conn: sqlite3.Connection, state: dict, supports_copy_expert: bool = True):
        self._db_conn = db_conn
        self._state = state
        self._supports_copy_expert = supports_copy_expert

    def cursor(self, name=None):
        if name is not None:
            self._state["named_cursors"].append(name)
        cls = _CopyCapableSQLiteCursor if self._supports_copy_expert else _SQLitePGCursorWrapper
        return cls(self._db_conn, self._state, supports_copy_expert=self._supports_copy_expert)

    def commit(self):
        self._state["commits"] += 1
        self._db_conn.commit()

    def rollback(self):
        self._state["rollbacks"] += 1
        self._db_conn.rollback()

    def close(self):
        pass

class TransactionalPGSimulator:
    def __init__(self, supports_copy_expert: bool = True):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("PRAGMA foreign_keys = ON;")
        self.db.executescript(SQLITE_SCHEMA_DDL)
        self.db.commit()
        self.supports_copy_expert = supports_copy_expert
        self.state = {"queries": [], "named_cursors": [], "fetchmany_sizes": [], "copy_calls": [], "commits": 0, "rollbacks": 0}

    def connect(self):
        return _SQLitePGConnectionProxy(self.db, self.state, supports_copy_expert=self.supports_copy_expert)

    def close(self):
        self.db.close()

    def seed_synthetic_raw_universe(self, tmp_root: Path):
        countries = [("USA", "United States", 842), ("DEU", "Germany", 276), ("MYS", "Malaysia", 458)]
        products = [
            ("2801", 2801, "2801", "Fluorine/Chlorine", "Chemicals", 0, "Chemicals"),
            ("3002", 3002, "3002", "Vaccines & Antisera", "Pharmaceuticals", 1, "Pharmaceuticals"),
            ("8471", 8471, "8471", "Computing Machines", "Computers and Electronics", 1, "Computers and Electronics"),
            ("8542", 8542, "8542", "Integrated Circuits", "Telecommunications and Electronics", 1, "Telecommunications and Electronics"),
        ]
        indicators = [
            ("rd_expenditure", "GB.XPD.RSDV.GD.ZS"),
            ("gdp_current_usd", "NY.GDP.MKTP.CD"),
            ("trade_openness", "NE.TRD.GNFS.ZS"),
            ("fdi", "BX.KLT.DINV.WD.GD.ZS"),
            ("fixed_broadband", "IT.NET.BBND.P2"),
            ("government_education", "SE.XPD.TOTL.GD.ZS"),
            ("hightech_exports", "TX.VAL.TECH.MF.ZS"),
            ("internet_users", "IT.NET.USER.ZS"),
            ("manufacturing_value_added", "NV.IND.MANF.ZS"),
            ("merchandise_exports_total", "TX.VAL.MRCH.CD.WT"),
            ("patent_nonresident", "IP.PAT.NRES"),
            ("patent_resident", "IP.PAT.RESD"),
            ("population_total", "SP.POP.TOTL"),
            ("researchers_rd", "SP.POP.SCIE.RD.P6"),
            ("scientific_publications", "IP.JRN.ARTC.SC"),
            ("tertiary_enrolment", "SE.TER.ENRR"),
        ]

        meta_dir = tmp_root / "data" / "metadata"
        meta_dir.mkdir(parents=True, exist_ok=True)
        country_rows = [
            {
                "country": name,
                "iso3": iso3,
                "reporter_code": rep,
                "region": "Test",
                "economic_group": "Developed",
                "sample_status": "Core",
                "notes": "synthetic",
            }
            for iso3, name, rep in countries
        ]
        pd.DataFrame(country_rows).to_csv(meta_dir / "country_list.csv", index=False)
        for row in country_rows:
            self.db.execute(
                "INSERT INTO raw__country_reference VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    row["iso3"], row["country"], row["reporter_code"],
                    row["region"], row["economic_group"], row["sample_status"],
                    row["notes"], "country_list.csv", "a" * 64,
                ),
            )

        prod_rows = [
            {
                "product_code": pc,
                "product_name": pname,
                "category": cat,
                "is_target": tgt,
                "hs4_code": hs4,
                "hs4_description": pname,
                "sector": sec,
                "is_target_product": tgt,
            }
            for pc, _, hs4, pname, cat, tgt, sec in products
        ]
        pd.DataFrame(prod_rows).to_csv(meta_dir / "hs4_product_mapping.csv", index=False)
        for pc, pc_int, hs4, pname, cat, tgt, sec in products:
            self.db.execute(
                "INSERT INTO raw__product_reference VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (pc, pc_int, hs4, pname, cat, tgt, pname, sec, tgt, "hs4_product_mapping.csv", "b" * 64),
            )

        dict_rows = [
            {
                "variable": var,
                "indicator_code": code,
                "source": "WDI",
                "unit": "unit",
                "domain": "macro",
                "alignment": "lag2",
                "description": var,
                "unresolved_notes": "none",
            }
            for var, code in indicators
        ]
        pd.DataFrame(dict_rows).to_csv(meta_dir / "indicator_dictionary.csv", index=False)
        for row in dict_rows:
            self.db.execute(
                "INSERT INTO raw__indicator_dictionary VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    row["variable"], row["indicator_code"], row["source"], row["unit"],
                    row["domain"], row["alignment"], row["description"], row["unresolved_notes"],
                    "indicator_dictionary.csv", "c" * 64,
                ),
            )

        wdi_dir = tmp_root / "data" / "raw" / "wdi"
        wdi_dir.mkdir(parents=True, exist_ok=True)
        wdi_long_records = []
        years = list(range(2009, 2015))
        for c_idx, (iso3, name, _) in enumerate(countries):
            for yr in years:
                for v_idx, (var, code) in enumerate(indicators):
                    if iso3 == "MYS" and var == "rd_expenditure" and yr == 2010:
                        val = None
                    elif iso3 == "DEU" and var == "fdi" and yr == 2011:
                        val = 0.0
                    else:
                        val = float((c_idx + 1) * 100 + (yr - 2008) * 10 + v_idx)
                        if var == "gdp_current_usd":
                            val *= 1e9
                    wdi_long_records.append(
                        {
                            "country_code": iso3,
                            "country": name,
                            "year": yr,
                            "variable": var,
                            "indicator": code,
                            "value": val,
                        }
                    )
                    self.db.execute(
                        "INSERT INTO raw__wdi_indicators_long (country_code, country, year, variable, indicator, value, source_filename, source_file_sha256) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (iso3, name, yr, var, code, val, "wdi_raw_long.csv", "d" * 64),
                    )
        df_wdi_long = pd.DataFrame(wdi_long_records)
        df_wdi_long.to_csv(wdi_dir / "wdi_raw_long.csv", index=False)

        cache_dir = tmp_root / "data" / "raw" / "comtrade" / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        for iso3, _, rep in countries:
            for yr in years:
                data_recs = [
                    {
                        "reporterCode": rep,
                        "period": str(yr),
                        "refYear": yr,
                        "cmdCode": "TOTAL",
                        "flowCode": "X",
                        "partnerCode": 0,
                        "partner2Code": 0,
                        "customsCode": "C00",
                        "motCode": 0,
                        "primaryValue": 1_000_000_000.0 + rep * 1000.0,
                    }
                ]
                for p_idx, (pc, _, _, _, _, _, _) in enumerate(products):
                    if iso3 == "MYS" and pc == "8542" and yr <= 2012:
                        val = 0.0
                    elif iso3 == "MYS" and pc == "8542" and yr >= 2013:
                        val = 250_000_000.0
                    elif iso3 == "USA" and pc in ("8471", "8542"):
                        val = 150_000_000.0
                    elif iso3 == "DEU" and pc == "3002":
                        val = 120_000_000.0
                    else:
                        val = 5_000_000.0 * (p_idx + 1)
                    data_recs.append(
                        {
                            "reporterCode": rep,
                            "period": str(yr),
                            "refYear": yr,
                            "cmdCode": pc,
                            "flowCode": "X",
                            "partnerCode": 0,
                            "partner2Code": 0,
                            "customsCode": "C00",
                            "motCode": 0,
                            "primaryValue": val,
                        }
                    )
                with open(cache_dir / f"comtrade_{rep}_{yr}.json", "w", encoding="utf-8") as fp:
                    json.dump({"reporterCode": rep, "period": yr, "data": data_recs}, fp)

                for rec in data_recs:
                    self.db.execute(
                        "INSERT INTO raw__comtrade_annual_exports "
                        "(reporter_code, period, cmd_code, flow_code, partner_code, partner2_code, "
                        "customs_code, mot_code, is_total, ref_year, primary_value, raw_payload, "
                        "source_filename, source_file_sha256) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            rec["reporterCode"],
                            rec["period"],
                            rec["cmdCode"],
                            rec["flowCode"],
                            rec["partnerCode"],
                            rec["partner2Code"],
                            rec["customsCode"],
                            rec["motCode"],
                            1 if rec["cmdCode"] == "TOTAL" else 0,
                            rec["refYear"],
                            rec["primaryValue"],
                            json.dumps(rec, sort_keys=True),
                            f"comtrade_{rep}_{yr}.json",
                            "e" * 64,
                        ),
                    )
        self.db.commit()
        return countries, years, products

class TestResearchRepositoryFactoryAndSecurity(unittest.TestCase):
    def test_factory_defaults_and_env_selection(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_storage_backend_name(), "filesystem")
            fs_repo = create_research_repository()
            self.assertIsInstance(fs_repo, FileSystemResearchRepository)
            self.assertIsInstance(fs_repo, ResearchRepository)

        with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "postgresql"}, clear=True):
            pg_repo = create_research_repository()
            self.assertIsInstance(pg_repo, PostgreSQLResearchRepository)
            self.assertIsInstance(pg_repo, ResearchRepository)

        mem_repo = create_research_repository("memory")
        self.assertIsInstance(mem_repo, InMemoryResearchRepository)
        self.assertIsInstance(mem_repo, ResearchRepository)

        with self.assertRaises(ValueError):
            create_research_repository("unknown_backend")

    def test_postgresql_rejects_unsafe_identifiers_and_missing_relations(self):
        with self.assertRaises(ValueError):
            PostgreSQLResearchRepository(research_schema="research; DROP TABLE x")
        with self.assertRaises(ValueError):
            PostgreSQLResearchRepository(raw_schema="raw-schema")

        sim = TransactionalPGSimulator()
        try:
            pg_repo = PostgreSQLResearchRepository(connect_fn=sim.connect)
            with self.assertRaises(ValueError):
                pg_repo.get_layer_a_capability_panel(columns=[])
            with self.assertRaises(ValueError):
                pg_repo.get_layer_a_capability_panel(columns=["nonexistent_column"])
            with self.assertRaises(ValueError):
                pg_repo.get_raw_comtrade(columns=["bad_col"])

            with self.assertRaises(FileNotFoundError):
                pg_repo.get_layer_a_capability_panel()
            with self.assertRaises(FileNotFoundError):
                pg_repo.get_raw_comtrade()
        finally:
            sim.close()

    def test_postgresql_sanitizes_passwords_in_connection_and_query_errors(self):
        def failing_connect():
            raise RuntimeError("auth failed for postgres://user:SuperSecret123@dbhost:5432/db")

        pg_repo = PostgreSQLResearchRepository(
            connection_url="postgresql://user:SuperSecret123@dbhost:5432/db",
            password="TopSecretPassword",
            connect_fn=failing_connect,
        )
        with self.assertRaises(DataRepositoryConnectionError) as ctx:
            pg_repo.get_country_reference()
        msg = str(ctx.exception)
        self.assertNotIn("SuperSecret123", msg)
        self.assertNotIn("TopSecretPassword", msg)
        self.assertIn("********", msg)

class TestPostgreSQLRawRetrievalValidationAndAtomicPersistence(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self.tmp_dir.name)
        self.sim = TransactionalPGSimulator(supports_copy_expert=True)
        self.sim.seed_synthetic_raw_universe(self.tmp_root)
        self.pg_repo = PostgreSQLResearchRepository(connect_fn=self.sim.connect)
        self.fs_repo = FileSystemResearchRepository(base_dir=self.tmp_root)

    def tearDown(self):
        self.sim.close()
        self.tmp_dir.cleanup()

    def test_raw_comtrade_and_wdi_retrieval_projection_filtering_and_chunking(self):
        self.assertTrue(self.pg_repo.get_country_reference().equals(self.fs_repo.get_country_reference()))
        self.assertTrue(self.pg_repo.get_product_reference().equals(self.fs_repo.get_product_reference()))
        self.assertTrue(self.pg_repo.get_indicator_dictionary().equals(self.fs_repo.get_indicator_dictionary()))

        df_pg_2012 = self.pg_repo.get_raw_comtrade(
            year=2012,
            reporter_codes=[458],
            include_total=True,
            columns=("reporter_code", "period", "cmd_code", "is_total", "primary_value"),
        )
        df_fs_2012 = self.fs_repo.get_raw_comtrade(
            year=2012,
            reporter_codes=[458],
            include_total=True,
            columns=("reporter_code", "period", "cmd_code", "is_total", "primary_value"),
        )
        self.assertTrue(df_pg_2012.equals(df_fs_2012))
        self.assertIn("TOTAL", set(df_pg_2012["cmd_code"]))
        self.assertIn("8542", set(df_pg_2012["cmd_code"]))

        df_no_total = self.pg_repo.get_raw_comtrade(year=2012, include_total=False)
        self.assertFalse((df_no_total["cmd_code"] == "TOTAL").any())

        chunks = list(self.pg_repo.get_raw_comtrade(chunk_size=19))
        self.assertGreater(len(chunks), 3)
        self.assertTrue(all(len(c) <= 19 for c in chunks))
        reassembled = pd.concat(chunks, ignore_index=True)
        full = self.pg_repo.get_raw_comtrade()
        self.assertEqual(len(reassembled), len(full))
        self.assertTrue(reassembled.equals(full))
        self.assertTrue(len(self.sim.state["named_cursors"]) >= 1)
        self.assertIn(19, self.sim.state["fetchmany_sizes"])

        wdi_pg = self.pg_repo.get_raw_wdi_wide()
        mys_2010_rd = wdi_pg.loc[(wdi_pg["country_code"] == "MYS") & (wdi_pg["year"] == 2010), "rd_expenditure"].iloc[0]
        deu_2011_fdi = wdi_pg.loc[(wdi_pg["country_code"] == "DEU") & (wdi_pg["year"] == 2011), "fdi"].iloc[0]
        self.assertTrue(pd.isna(mys_2010_rd))
        self.assertEqual(deu_2011_fdi, 0.0)

    def test_atomic_staging_validation_pk_enforcement_versioning_and_rollback(self):
        layer_a = run_data_preparation(
            repository=self.pg_repo,
            write_output=False,
            countries=["USA", "DEU", "MYS"],
            years=list(range(2009, 2015)),
        )
        layer_a_v1 = layer_a.copy(deep=True)
        layer_a_v1.loc[0, ["rca", "capability"]] = np.nan

        meta_v1 = self.pg_repo.save_layer_a_capability_panel(layer_a_v1, version_id="v1")
        self.assertEqual(meta_v1["row_count"], len(layer_a_v1))
        self.assertGreaterEqual(len(self.sim.state["copy_calls"]), 1)

        loaded_v1 = self.pg_repo.get_layer_a_capability_panel()
        self.assertIn("Trade_Status", loaded_v1.columns)
        self.assertEqual(len(loaded_v1), len(layer_a_v1))
        self.assertEqual(int(loaded_v1["rca"].isna().sum()), int(layer_a_v1["rca"].isna().sum()))

        dup_df = pd.concat([layer_a_v1, layer_a_v1.iloc[[0]]], ignore_index=True)
        with self.assertRaises(ValueError) as dup_ctx:
            self.pg_repo.save_layer_a_capability_panel(dup_df, version_id="v_dup")
        self.assertIn("duplicate primary key", str(dup_ctx.exception).lower())

        bad_null_df = layer_a_v1.copy(deep=True)
        bad_null_df.loc[1, "Trade_Status"] = None
        with self.assertRaises(ValueError):
            self.pg_repo.save_layer_a_capability_panel(bad_null_df, version_id="v_null")

        with self.assertRaises(ValueError):
            self.pg_repo.save_layer_a_capability_panel(layer_a_v1.iloc[0:0], version_id="v_empty")

        layer_a_v2 = layer_a_v1.copy(deep=True)
        layer_a_v2["export_value_usd"] = layer_a_v2["export_value_usd"] + 123.0

        def fail_before_publish(conn, dataset_id, stg_table):
            raise RuntimeError("Simulated mid-publication database failure")

        failing_pg = PostgreSQLResearchRepository(
            connect_fn=self.sim.connect,
            pre_publish_hook=fail_before_publish,
        )
        rollbacks_before = self.sim.state["rollbacks"]
        with self.assertRaises(DataRepositoryQueryError) as err_ctx:
            failing_pg.save_layer_a_capability_panel(layer_a_v2, version_id="v2_failed")
        self.assertIn("Simulated mid-publication database failure", str(err_ctx.exception))
        self.assertEqual(self.sim.state["rollbacks"], rollbacks_before + 1)

        after_fail = self.pg_repo.get_layer_a_capability_panel()
        self.assertTrue(after_fail.equals(loaded_v1))
        reg = self.pg_repo.get_dataset_metadata("layer_a_capability_panel")
        self.assertEqual(reg["version_id"], "v1")
        self.assertTrue(bool(reg["is_active"]))

        meta_v2 = self.pg_repo.save_layer_a_capability_panel(layer_a_v2, version_id="v2")
        self.assertEqual(meta_v2["version_id"], "v2")
        reg_v2 = self.pg_repo.get_dataset_metadata("layer_a_capability_panel")
        self.assertEqual(reg_v2["version_id"], "v2")
        reg_rows = pd.read_sql_query(
            "SELECT version_id, is_active, status FROM research__dataset_registry WHERE dataset_id = 'layer_a_capability_panel' ORDER BY registry_id",
            self.sim.db,
        )
        self.assertEqual(list(reg_rows["version_id"]), ["v1", "v2"])
        self.assertEqual(list(reg_rows["status"]), ["SUPERSEDED", "PUBLISHED"])
        self.assertEqual(list(reg_rows["is_active"]), [0, 1])

    def test_batched_insert_fallback_without_copy_expert(self):
        sim_no_copy = TransactionalPGSimulator(supports_copy_expert=False)
        try:
            sim_no_copy.seed_synthetic_raw_universe(self.tmp_root)
            pg_fallback = PostgreSQLResearchRepository(connect_fn=sim_no_copy.connect)
            layer_a = run_data_preparation(
                repository=pg_fallback,
                write_output=True,
                countries=["USA", "DEU", "MYS"],
                years=list(range(2009, 2015)),
            )
            loaded = pg_fallback.get_layer_a_capability_panel()
            self.assertEqual(len(loaded), len(layer_a))
            self.assertEqual(len(sim_no_copy.state["copy_calls"]), 0)
        finally:
            sim_no_copy.close()

class TestEndToEndWorkflowParityAndCLIIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_root = Path(self.tmp_dir.name)
        self.sim = TransactionalPGSimulator(supports_copy_expert=True)
        self.countries, self.years, self.products = self.sim.seed_synthetic_raw_universe(self.tmp_root)
        self.pg_repo = PostgreSQLResearchRepository(connect_fn=self.sim.connect)
        self.fs_repo = FileSystemResearchRepository(base_dir=self.tmp_root)

    def tearDown(self):
        self.sim.close()
        self.tmp_dir.cleanup()

    def test_end_to_end_pg_vs_fs_vs_memory_parity_and_dtw_consumption(self):
        iso_list = [c[0] for c in self.countries]
        pg_run = self.pg_repo.start_pipeline_run("e2e_pg")
        layer_a_pg = run_data_preparation(
            repository=self.pg_repo,
            write_output=True,
            countries=iso_list,
            years=self.years,
            run_id=pg_run,
        )
        tgts = sorted(layer_a_pg.loc[layer_a_pg["is_target"] == 1, "product_code"].unique())
        loco_pg = calculate_all_densities(layer_a_pg, tgts)
        self.pg_repo.save_loco_density(loco_pg, run_id=pg_run)
        grav_pg, _ = build_gravity_panel(
            repository=self.pg_repo,
            write_output=True,
            run_id=pg_run,
            strict_full_grid=False,
        )
        res_b_pg = build_layer_b_panels(
            repository=self.pg_repo,
            write_output=True,
            write_audit_files=False,
            run_id=pg_run,
        )
        self.pg_repo.finish_pipeline_run(pg_run, "SUCCEEDED", stage_summary={"rows": len(layer_a_pg)})

        layer_a_fs = run_data_preparation(
            repository=self.fs_repo,
            write_output=True,
            countries=iso_list,
            years=self.years,
        )
        loco_fs = calculate_all_densities(layer_a_fs, tgts)
        self.fs_repo.save_loco_density(loco_fs)
        grav_fs, _ = build_gravity_panel(
            repository=self.fs_repo,
            write_output=True,
            strict_full_grid=False,
        )
        res_b_fs = build_layer_b_panels(
            repository=self.fs_repo,
            write_output=True,
            write_audit_files=False,
        )

        mem_repo = InMemoryResearchRepository(
            layer_a_gravity_panel=self.pg_repo.get_layer_a_gravity_panel(),
            layer_b_target_panel=self.pg_repo.get_layer_b_target_panel(),
        )
        pd.testing.assert_frame_equal(
            self.pg_repo.get_layer_a_capability_panel(),
            self.fs_repo.get_layer_a_capability_panel(),
            rtol=1e-14,
            atol=1e-14,
        )
        pd.testing.assert_frame_equal(
            self.pg_repo.get_loco_density(),
            self.fs_repo.get_loco_density(),
            rtol=1e-14,
            atol=1e-14,
        )
        pd.testing.assert_frame_equal(
            self.pg_repo.get_layer_a_gravity_panel(),
            self.fs_repo.get_layer_a_gravity_panel(),
            rtol=1e-14,
            atol=1e-14,
        )
        pd.testing.assert_frame_equal(
            self.pg_repo.get_layer_b_target_panel(),
            self.fs_repo.get_layer_b_target_panel(),
            rtol=1e-14,
            atol=1e-14,
        )
        pd.testing.assert_frame_equal(
            self.pg_repo.get_layer_b_at_risk_complete(),
            self.fs_repo.get_layer_b_at_risk_complete(),
            rtol=1e-14,
            atol=1e-14,
        )
        pd.testing.assert_frame_equal(
            mem_repo.get_layer_b_at_risk_complete(),
            self.pg_repo.get_layer_b_at_risk_complete(),
            rtol=1e-14,
            atol=1e-14,
        )
        mys_2012_rd = self.pg_repo.get_layer_b_target_panel(year=2012, countries=["MYS"])["rd_expenditure_lag2"].iloc[0]
        self.assertTrue(pd.isna(mys_2012_rd))

        grav_chunks = list(
            self.pg_repo.get_layer_a_gravity_panel(
                years=[2012, 2013],
                countries=["USA", "MYS"],
                columns=("country", "year", "product_code", "lagged_density", "log_export_value"),
                chunk_size=11,
            )
        )
        self.assertGreater(len(grav_chunks), 1)
        self.assertEqual(
            list(pd.concat(grav_chunks, ignore_index=True).columns),
            ["country", "year", "product_code", "lagged_density", "log_export_value"],
        )

        dtw_pg = evaluate_dtw_clustering(repository=self.pg_repo, write_output=False)
        dtw_fs = evaluate_dtw_clustering(repository=self.fs_repo, write_output=False)
        self.assertEqual(dtw_pg["pam_medoids"], dtw_fs["pam_medoids"])
        self.assertAlmostEqual(dtw_pg["cophenetic_correlation"], dtw_fs["cophenetic_correlation"], places=6)

    def test_real_repository_baseline_parity_contracts_and_econometrics(self):
        from src.machine_learning.chronological_cv import load_layer_b_features

        real_fs = FileSystemResearchRepository()
        rep_a_csv = validate_layer_a_contracts()
        rep_a_repo = validate_layer_a_contracts(repository=real_fs)
        self.assertEqual(rep_a_csv, rep_a_repo)

        df_a_disk = real_fs.get_layer_a_capability_panel()
        df_a_fresh = run_data_preparation(repository=real_fs, write_output=False)
        df_a_disk_s = df_a_disk.sort_values(["country", "year", "product_code"]).reset_index(drop=True)
        df_a_fresh_s = df_a_fresh[df_a_disk_s.columns].sort_values(["country", "year", "product_code"]).reset_index(drop=True)

        self.assertEqual(len(df_a_fresh_s), 93312)
        self.assertTrue(df_a_fresh_s["Trade_Status"].equals(df_a_disk_s["Trade_Status"]))
        self.assertTrue(df_a_fresh_s["is_target"].equals(df_a_disk_s["is_target"]))
        self.assertEqual(float((df_a_fresh_s["capability"] - df_a_disk_s["capability"]).abs().max()), 0.0)
        self.assertLess(float((df_a_fresh_s["rca"] - df_a_disk_s["rca"]).abs().max()), 1e-6)

        wdi_long = real_fs.get_raw_wdi_long()
        from src.storage.research_interface import pivot_wdi_long_to_wide
        self.assertTrue(pivot_wdi_long_to_wide(wdi_long).equals(real_fs.get_raw_wdi_wide()))

        df_b_disk = real_fs.get_layer_b_target_panel()
        self.pg_repo.save_layer_b_target_panel(df_b_disk, version_id="baseline-b")
        rep_b_fs = validate_layer_b_contracts()
        rep_b_pg = validate_layer_b_contracts(repository=self.pg_repo)
        self.assertEqual(rep_b_fs["complete_case_sample"], 4147)
        self.assertEqual(rep_b_pg["complete_case_sample"], 4147)
        self.assertEqual(rep_b_pg["entry_events"], rep_b_fs["entry_events"])

        hyp_fs = run_layer_b_models(write_output=False)
        hyp_pg = run_layer_b_models(write_output=False, repository=self.pg_repo)
        pd.testing.assert_frame_equal(hyp_fs, hyp_pg, atol=1e-10)

        ml_fs_df, base_fs, exp_fs = load_layer_b_features()
        ml_pg_df, base_pg, exp_pg = load_layer_b_features(repository=self.pg_repo)
        self.assertEqual(base_fs, base_pg)
        self.assertEqual(exp_fs, exp_pg)
        pd.testing.assert_frame_equal(ml_fs_df, ml_pg_df, rtol=1e-12, atol=1e-12)

    def test_cli_backend_and_sync_db_flags_without_breaking_safe_default(self):
        self.assertEqual(run_pipeline.main([]), 0)

        with patch("run_pipeline.create_research_repository", return_value=self.pg_repo):
            code = run_pipeline.main(["--backend", "postgresql", "--stage", "data-preparation"])
        self.assertEqual(code, 0)
        self.assertFalse(self.pg_repo.dataset_exists("layer_a_capability_panel"))

        with patch("run_pipeline.create_research_repository", return_value=self.pg_repo), \
             patch("run_pipeline.run_stage_data_preparation", return_value={"ok": True}) as mock_prep:
            code2 = run_pipeline.main(["--backend", "postgresql", "--stage", "data-preparation", "--sync-db"])
        self.assertEqual(code2, 0)
        mock_prep.assert_called_once_with(repository=self.pg_repo, sync_db=True, backend="postgresql")

if __name__ == "__main__":
    unittest.main()
