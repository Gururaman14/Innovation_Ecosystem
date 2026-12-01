"""Isolated unit tests for the controlled PostgreSQL data importer."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.import_to_postgres import (
    APPROVED_HASH_REGISTRY, DTW_ISO3_COLUMNS, EXPECTED_COUNTS, TOPOLOGICAL_IMPORT_ORDER,
    DatabasePreconditionError, ImportExecutionError, SourceIntegrityError,
    insert_dataset, prepare_dataset_payload, run_import, sanitize_error_message,
    verify_empty_precondition, verify_source_integrity,
)


class MockCursor:
    """Mock DB-API 2.0 cursor for isolated unit testing."""

    def __init__(self, count_responses=None, default_error=None, connection=None):
        self.executed_queries = []
        self.executed_values = []
        self.count_responses = count_responses if count_responses is not None else {}
        self.default_error = default_error
        self.closed = False
        self._current_count = 0
        self._table_query_count = {}
        self.connection = connection or MagicMock(encoding="UTF8")

    def mogrify(self, template, args):
        return b"(" + b", ".join(str(a).encode("utf-8") for a in args) + b")"

    def execute(self, query, params=None):
        if isinstance(query, bytes):
            query = query.decode("utf-8", errors="replace")
        self.executed_queries.append((query.strip(), params))
        if self.default_error:
            raise self.default_error

        # Determine count for fetchone if this is a count query
        if "count(*)" in query.lower():
            table_name = None
            for _, _, tbl in TOPOLOGICAL_IMPORT_ORDER:
                if tbl in query:
                    table_name = tbl
                    break
            if table_name:
                self._table_query_count[table_name] = self._table_query_count.get(table_name, 0) + 1
                query_idx = self._table_query_count[table_name]
                # Response can be a single int or a list [pre_check_val, post_check_val]
                val = self.count_responses.get(table_name, 0)
                if isinstance(val, list):
                    idx = min(query_idx - 1, len(val) - 1)
                    self._current_count = val[idx]
                else:
                    self._current_count = val
            else:
                self._current_count = 0

    def executemany(self, query, seq_of_params):
        if isinstance(query, bytes):
            query = query.decode("utf-8", errors="replace")
        self.executed_queries.append((query.strip(), f"{len(seq_of_params)} params"))
        if self.default_error:
            raise self.default_error

    def fetchone(self):
        return (self._current_count,)

    def close(self):
        self.closed = True


class MockConnection:
    """Mock DB-API 2.0 connection tracking transactions and cursor lifecycles."""

    def __init__(self, cursor: MockCursor):
        self.cursor_obj = cursor
        cursor.connection = self
        self.encoding = "UTF8"
        self.autocommit = False
        self.committed = False
        self.rolled_back = False
        self.closed = False

    def cursor(self):
        return self.cursor_obj

    def commit(self):
        self.committed = True

    def rollback(self):
        self.rolled_back = True

    def close(self):
        self.closed = True


class TestImportToPostgres(unittest.TestCase):
    def test_source_mapping_definitions(self):
        expected_keys = [
            "country_metadata", "product_mapping", "sector_distribution",
            "test_evaluation_frozen_thresholds", "dtw_cluster_assignments",
            "dtw_distance_matrix", "threshold_leakage_audit",
            "test_predictions", "frozen_threshold_artifacts",
        ]
        self.assertEqual([k for k, _, _ in TOPOLOGICAL_IMPORT_ORDER], expected_keys)
        self.assertEqual(len(TOPOLOGICAL_IMPORT_ORDER), 9)

    def test_expected_source_counts(self):
        self.assertEqual(sum(EXPECTED_COUNTS.values()), 2115)
        self.assertEqual(EXPECTED_COUNTS["country_metadata"], 18)
        self.assertEqual(EXPECTED_COUNTS["product_mapping"], 324)
        self.assertEqual(EXPECTED_COUNTS["sector_distribution"], 7)
        self.assertEqual(EXPECTED_COUNTS["dtw_cluster_assignments"], 18)
        self.assertEqual(EXPECTED_COUNTS["dtw_distance_matrix"], 18)
        self.assertEqual(EXPECTED_COUNTS["test_evaluation_frozen_thresholds"], 4)
        self.assertEqual(EXPECTED_COUNTS["threshold_leakage_audit"], 12)
        self.assertEqual(EXPECTED_COUNTS["test_predictions"], 1713)
        self.assertEqual(EXPECTED_COUNTS["frozen_threshold_artifacts"], 1)

    def test_hash_verification_success(self):
        sources = verify_source_integrity(base_dir=".")
        self.assertEqual(len(sources), 9)
        self.assertIn("country_metadata", sources)
        self.assertIn("frozen_threshold_artifacts", sources)
        self.assertEqual(len(sources["country_metadata"]), 18)
        self.assertEqual(len(sources["test_predictions"]), 1713)

    def test_hash_mismatch_abort(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            for rel_path in APPROVED_HASH_REGISTRY:
                p = tmppath / rel_path
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("corrupted content", encoding="utf-8")

            with self.assertRaises(SourceIntegrityError) as ctx:
                verify_source_integrity(base_dir=tmpdir)
            self.assertIn("SHA-256 mismatch", str(ctx.exception))

    def test_missing_source_file_abort(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(SourceIntegrityError) as ctx:
                verify_source_integrity(base_dir=tmpdir)
            self.assertIn("Approved source file missing", str(ctx.exception))

    def test_database_name_validation(self):
        with self.assertRaises(DatabasePreconditionError) as ctx:
            run_import(database="unauthorized_db", connect_fn=lambda: None)
        self.assertIn("Unauthorized target database", str(ctx.exception))

    def test_schema_name_validation(self):
        with self.assertRaises(DatabasePreconditionError) as ctx:
            run_import(schema="public", connect_fn=lambda: None)
        self.assertIn("Unauthorized target schema", str(ctx.exception))

    def test_empty_table_precondition_success(self):
        mock_cursor = MockCursor(count_responses={tbl: 0 for _, _, tbl in TOPOLOGICAL_IMPORT_ORDER})
        verify_empty_precondition(mock_cursor, schema="research")
        self.assertEqual(len(mock_cursor.executed_queries), 9)

    def test_existing_data_rejection(self):
        mock_cursor = MockCursor(count_responses={"country_metadata": 5})
        with self.assertRaises(DatabasePreconditionError) as ctx:
            verify_empty_precondition(mock_cursor, schema="research")
        self.assertIn("Existing data detected", str(ctx.exception))
        self.assertIn("country_metadata: 5 rows", str(ctx.exception))

    def test_column_mapping_and_payload_preparation(self):
        sources = verify_source_integrity(base_dir=".")

        cols, rows = prepare_dataset_payload("country_metadata", sources["country_metadata"])
        self.assertEqual(cols, ["iso3", "country", "reporter_code", "region", "economic_group", "sample_status", "notes"])
        self.assertEqual(len(rows), 18)
        self.assertEqual(rows[0][0], "USA")
        self.assertEqual(rows[0][1], "United States")
        self.assertIsInstance(rows[0][2], int)

        cols, rows = prepare_dataset_payload("sector_distribution", sources["sector_distribution"])
        self.assertEqual(cols, ["sector", "total_obs", "entry_events", "entry_rate_pct", "mean_density"])
        self.assertEqual(len(rows), 7)
        self.assertIsInstance(rows[0][1], int)
        self.assertIsInstance(rows[0][3], float)

        cols, rows = prepare_dataset_payload("test_predictions", sources["test_predictions"])
        self.assertEqual(cols, ["country", "year", "product_code", "actual_entry", "pred_prob_b2_macro", "pred_prob_b4_firth", "pred_prob_b6_elasticnet", "pred_prob_b7_xgboost"])
        self.assertEqual(len(rows), 1713)
        self.assertIsInstance(rows[0][1], int)
        self.assertIsInstance(rows[0][2], int)
        self.assertIsInstance(rows[0][4], float)

    def test_dtw_matrix_mapping_and_uppercase_identifiers(self):
        sources = verify_source_integrity(base_dir=".")
        cols, rows = prepare_dataset_payload("dtw_distance_matrix", sources["dtw_distance_matrix"])

        self.assertEqual(cols[0], "country_iso3")
        self.assertEqual(len(cols), 19)
        for iso3 in DTW_ISO3_COLUMNS:
            self.assertIn(f'"{iso3}"', cols)

        self.assertEqual(len(rows), 18)
        self.assertEqual(rows[0][0], "BRA")
        bra_idx = cols.index('"BRA"')
        self.assertEqual(rows[0][bra_idx], 0.0)

    def test_jsonb_payload_mapping(self):
        sources = verify_source_integrity(base_dir=".")
        cols, rows = prepare_dataset_payload("frozen_threshold_artifacts", sources["frozen_threshold_artifacts"])

        self.assertEqual(cols, ["artifact_id", "version", "validation_data_sha256", "created_timestamp_utc", "artifact_data"])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row[0], "frozen_threshold_selection")
        self.assertEqual(row[1], "2.0.0")
        self.assertEqual(row[2], "66dd69332d1c46936dfab310e5bd223efda00807defe20e460fb2b9a6c939912")
        self.assertEqual(row[3], "2026-11-30T10:54:15Z")
        parsed = json.loads(row[4])
        self.assertIn("artifact_metadata", parsed)
        self.assertIn("selected_thresholds", parsed)

    def test_sql_parameterization(self):
        class PlainMockCursor:
            def __init__(self):
                self.executed_queries = []
            def executemany(self, q, params):
                self.executed_queries.append((q, params))

        plain_cursor = PlainMockCursor()
        insert_dataset(plain_cursor, "research", "sample_table", ["col1", "col2"], [("a", 1), ("b", 2)])

        self.assertTrue(len(plain_cursor.executed_queries) > 0)
        q, _ = plain_cursor.executed_queries[0]
        self.assertIn("INSERT INTO research.sample_table (col1, col2) VALUES (%s, %s);", q)

    def test_import_ordering(self):
        responses = {tbl: [0, EXPECTED_COUNTS[tbl]] for _, _, tbl in TOPOLOGICAL_IMPORT_ORDER}
        mock_cursor = MockCursor(count_responses=responses)
        mock_conn = MockConnection(mock_cursor)

        run_import(connect_fn=lambda: mock_conn, base_dir=".")

        inserted_tables = []
        for q, _ in mock_cursor.executed_queries:
            if q.startswith("INSERT INTO"):
                tbl = q.split()[2].replace("research.", "")
                if not inserted_tables or inserted_tables[-1] != tbl:
                    inserted_tables.append(tbl)

        self.assertEqual(inserted_tables, [tbl for _, _, tbl in TOPOLOGICAL_IMPORT_ORDER])

    def test_transaction_commit_logic(self):
        responses = {tbl: [0, EXPECTED_COUNTS[tbl]] for _, _, tbl in TOPOLOGICAL_IMPORT_ORDER}
        mock_conn = MockConnection(MockCursor(count_responses=responses))

        results = run_import(connect_fn=lambda: mock_conn, base_dir=".")

        self.assertTrue(mock_conn.committed)
        self.assertFalse(mock_conn.rolled_back)
        self.assertEqual(sum(results.values()), 2115)

    def test_rollback_on_failure(self):
        mock_cursor = MockCursor(count_responses={tbl: 0 for _, _, tbl in TOPOLOGICAL_IMPORT_ORDER}, default_error=Exception("Simulated DB Crash"))
        mock_conn = MockConnection(mock_cursor)

        with self.assertRaises(ImportExecutionError) as ctx:
            run_import(connect_fn=lambda: mock_conn, base_dir=".")

        self.assertTrue(mock_conn.rolled_back)
        self.assertFalse(mock_conn.committed)
        self.assertIn("Simulated DB Crash", str(ctx.exception))

    def test_rollback_on_dry_run(self):
        responses = {tbl: [0, EXPECTED_COUNTS[tbl]] for _, _, tbl in TOPOLOGICAL_IMPORT_ORDER}
        mock_conn = MockConnection(MockCursor(count_responses=responses))

        results = run_import(connect_fn=lambda: mock_conn, base_dir=".", dry_run=True)

        self.assertTrue(mock_conn.rolled_back)
        self.assertFalse(mock_conn.committed)
        self.assertEqual(sum(results.values()), 2115)

    def test_connection_cleanup(self):
        responses = {tbl: [0, EXPECTED_COUNTS[tbl]] for _, _, tbl in TOPOLOGICAL_IMPORT_ORDER}
        mock_cursor = MockCursor(count_responses=responses)
        mock_conn = MockConnection(mock_cursor)

        run_import(connect_fn=lambda: mock_conn, base_dir=".")

        self.assertTrue(mock_cursor.closed)
        self.assertTrue(mock_conn.closed)

    def test_row_count_validation_failure(self):
        responses = {tbl: [0, EXPECTED_COUNTS[tbl]] for _, _, tbl in TOPOLOGICAL_IMPORT_ORDER}
        responses["country_metadata"] = [0, 17]
        mock_conn = MockConnection(MockCursor(count_responses=responses))

        with self.assertRaises(ImportExecutionError) as ctx:
            run_import(connect_fn=lambda: mock_conn, base_dir=".")

        self.assertTrue(mock_conn.rolled_back)
        self.assertFalse(mock_conn.committed)
        self.assertIn("Post-insert verification failed", str(ctx.exception))

    def test_credential_sanitization(self):
        raw_msg = "Connection failed for user postgres with password secret_pw_123 on localhost"
        sanitized = sanitize_error_message(raw_msg, "secret_pw_123")
        self.assertNotIn("secret_pw_123", sanitized)
        self.assertIn("********", sanitized)

    def test_no_live_database_connection_in_tests(self):
        with patch("psycopg2.connect") as mock_connect:
            responses = {tbl: [0, EXPECTED_COUNTS[tbl]] for _, _, tbl in TOPOLOGICAL_IMPORT_ORDER}
            mock_connect.return_value = MockConnection(MockCursor(count_responses=responses))

            results = run_import(base_dir=".")
            self.assertEqual(sum(results.values()), 2115)
            mock_connect.assert_called_once()


if __name__ == "__main__":
    unittest.main()
