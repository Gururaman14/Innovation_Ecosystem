"""
Isolated unit test suite for PostgreSQLDataRepository backend.
Strictly hermetic: uses mock connections and test doubles with ZERO connection to real PostgreSQL servers.
Validates protocol compliance, parameterized SQL queries, error handling, defensive copying,
and explicit no-silent-fallback behavior.
"""

import unittest
from unittest.mock import MagicMock, patch
import os
import json
import pandas as pd

from src.storage.interface import DataRepository
from src.storage.postgresql import (
    PostgreSQLDataRepository,
    DataRepositoryError,
    DataRepositoryConnectionError,
    DataRepositoryQueryError,
)


class MockCursor:
    """Mock DB-API 2.0 cursor for testing query execution and parameter binding."""

    def __init__(self, response_map=None, default_error=None):
        self.executed_queries = []
        self.response_map = response_map or {}
        self.default_error = default_error
        self.description = None
        self._current_records = []
        self.closed = False

    def execute(self, query, params=None):
        self.executed_queries.append((query.strip(), params))

        if self.default_error:
            raise self.default_error

        # Check for specific response based on query substring
        matched = False
        for pattern, (desc, rows) in self.response_map.items():
            if pattern.lower() in query.lower():
                self.description = [(col, None, None, None, None, None, None) for col in desc]
                self._current_records = rows
                matched = True
                break

        if not matched:
            self.description = [("col1", None, None, None, None, None, None)]
            self._current_records = []

    def fetchall(self):
        return list(self._current_records)

    def close(self):
        self.closed = True


class MockConnection:
    """Mock DB-API 2.0 connection."""

    def __init__(self, cursor_instance=None):
        self.cursor_instance = cursor_instance or MockCursor()
        self.closed = False

    def cursor(self):
        return self.cursor_instance

    def close(self):
        self.closed = True


class TestPostgreSQLDataRepository(unittest.TestCase):
    """Test suite for PostgreSQLDataRepository backend."""

    def setUp(self):
        # Sample response maps for analytical tables
        self.sample_responses = {
            "sector_distribution": (
                ["sector", "Total_Obs", "Entry_Events", "Entry_Rate_Pct", "Mean_Density"],
                [
                    ("Aerospace", 563, 18, 3.197, 0.234),
                    ("Pharmaceuticals", 324, 12, 3.704, 0.185),
                ],
            ),
            "dtw_distance_matrix": (
                ["country_iso3", "BRA", "USA"],
                [
                    ("BRA", 0.0, 55.19),
                    ("USA", 55.19, 0.0),
                ],
            ),
            "dtw_cluster_assignments": (
                ["Country", "Cluster_ID", "Cluster_Archetype", "Mean_Density_2024", "RD_Expenditure_2024", "Active_HighTech_Products_2024", "Total_Exports_Billion_USD_2024"],
                [
                    ("BRA", 1, "Catching-Up", 0.0693, 1.19, 240, 44.05),
                ],
            ),
            "product_mapping": (
                ["product_code", "product_name", "category", "is_target", "hs4_code", "hs4_description", "sector", "is_target_product"],
                [
                    (2801, "Fluorine", "Chemicals", 0, 2801, "Fluorine", "Chemicals", 0),
                    (8542, "Electronic ICs", "Electronics", 1, 8542, "Electronic ICs", "Electronics", 1),
                ],
            ),
            "country_metadata": (
                ["country", "iso3", "reporter_code", "region", "economic_group", "sample_status", "notes"],
                [
                    ("United States", "USA", 842, "North America", "Advanced", "Included", "Benchmark"),
                ],
            ),
            "test_predictions": (
                ["country", "year", "product_code", "actual_entry", "pred_prob_b2_macro", "pred_prob_b4_firth", "pred_prob_b6_elasticnet", "pred_prob_b7_xgboost"],
                [
                    ("BRA", 2019, 3002, 0, 0.0123, 0.0127, 0.0151, 0.0056),
                ],
            ),
            "test_evaluation_frozen_thresholds": (
                ["Model", "Test_Observations_N", "Test_Entry_Events_N", "Test_Prevalence", "Test_ROC_AUC", "Test_PR_AUC", "Test_Brier_Score", "Frozen_F1_Threshold", "Test_Precision_at_F1", "Test_Recall_at_F1", "Test_F1_Score", "Test_TP_at_F1", "Test_FP_at_F1", "Frozen_F2_Threshold", "Test_Precision_at_F2", "Test_Recall_at_F2", "Test_F2_Score", "Test_TP_at_F2", "Test_FP_at_F2"],
                [
                    ("Model_B2_Macro", 1713, 76, 0.044, 0.711, 0.093, 0.0415, 0.0774, 0.107, 0.303, 0.158, 23, 192, 0.0569, 0.097, 0.355, 0.232, 27, 250),
                ],
            ),
            "threshold_leakage_audit": (
                ["Model", "Evaluation_Type", "Threshold_Source", "Applied_Threshold", "Test_Precision", "Test_Recall", "Test_F1_Score", "Test_F2_Score", "True_Positives", "False_Positives", "Methodological_Validity"],
                [
                    ("Model_B2_Macro", "Flawed_Leaked_Test_Tuned", "2019-2024 Test Set", 0.0788, 0.111, 0.303, 0.162, 0.225, 23, 185, "INVALID"),
                ],
            ),
            "frozen_threshold_artifacts": (
                ["artifact_data"],
                [
                    (json.dumps({
                        "artifact_metadata": {"version": "2.0.0", "validation_data_sha256": "66dd6933"},
                        "selected_thresholds": {
                            "Model_B2_Macro": {"frozen_threshold_f1": 0.0774, "frozen_threshold_f2": 0.0569}
                        }
                    }),),
                ],
            ),
            "layer_a_gravity_panel": (
                ["country", "year", "product_code", "export_value_usd", "trade_status"],
                [
                    ("BRA", 2024, 2801, 1000000.0, "POSITIVE"),
                    ("USA", 2024, 8542, 5000000.0, "POSITIVE"),
                ],
            ),
        }

    # 1. Protocol compliance
    def test_protocol_compliance(self):
        """Verify PostgreSQLDataRepository adheres to DataRepository Protocol."""
        repo = PostgreSQLDataRepository()
        self.assertTrue(isinstance(repo, DataRepository))

    # 2. Default configuration
    def test_default_configuration(self):
        """Verify default connection parameters adhere to specified defaults."""
        repo = PostgreSQLDataRepository()
        self.assertEqual(repo.host, "localhost")
        self.assertEqual(repo.port, 5432)
        self.assertEqual(repo.database, "innovation_ecosystem")
        self.assertEqual(repo.schema, "research")
        self.assertEqual(repo.user, "postgres")
        self.assertEqual(repo.connect_timeout, 5)
        self.assertFalse(repo.has_gravity_panel)

    # 3. Explicit configuration override
    def test_custom_configuration(self):
        """Verify constructor parameters override defaults."""
        repo = PostgreSQLDataRepository(
            host="db.internal",
            port=5433,
            database="test_db",
            user="analyst",
            password="secret_password",
            schema="custom_schema",
            connect_timeout=10,
            has_gravity_panel=True,
        )
        self.assertEqual(repo.host, "db.internal")
        self.assertEqual(repo.port, 5433)
        self.assertEqual(repo.database, "test_db")
        self.assertEqual(repo.user, "analyst")
        self.assertEqual(repo.password, "secret_password")
        self.assertEqual(repo.schema, "custom_schema")
        self.assertEqual(repo.connect_timeout, 10)
        self.assertTrue(repo.has_gravity_panel)

    # 4. Connection URL parsing
    def test_connection_url_parsing(self):
        """Verify connection_url correctly populates parameters."""
        url = "postgresql://test_user:test_pwd@custom-host:5439/custom_db"
        repo = PostgreSQLDataRepository(connection_url=url)
        self.assertEqual(repo.host, "custom-host")
        self.assertEqual(repo.port, 5439)
        self.assertEqual(repo.database, "custom_db")
        self.assertEqual(repo.user, "test_user")
        self.assertEqual(repo.password, "test_pwd")

    # 5. Environment variable resolution
    def test_env_var_resolution(self):
        """Verify environment variables are read when constructor args are None."""
        env_vars = {
            "INNOVATION_DB_HOST": "env-host",
            "INNOVATION_DB_PORT": "5440",
            "INNOVATION_DB_NAME": "env_db",
            "INNOVATION_DB_USER": "env_user",
            "INNOVATION_DB_SCHEMA": "env_schema",
            "INNOVATION_DB_CONNECT_TIMEOUT": "8",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            repo = PostgreSQLDataRepository()
            self.assertEqual(repo.host, "env-host")
            self.assertEqual(repo.port, 5440)
            self.assertEqual(repo.database, "env_db")
            self.assertEqual(repo.user, "env_user")
            self.assertEqual(repo.schema, "env_schema")
            self.assertEqual(repo.connect_timeout, 8)

    # 6. Password sanitization in repr and errors
    def test_password_sanitization_in_repr(self):
        """Verify __repr__ never leaks the password."""
        repo = PostgreSQLDataRepository(password="super_sensitive_password")
        repr_str = repr(repo)
        self.assertNotIn("super_sensitive_password", repr_str)
        self.assertIn("user='postgres'", repr_str)
        self.assertIn("host='localhost':5432", repr_str)

    # 7. Connection failure raises DataRepositoryConnectionError
    def test_connection_failure_raises_connection_error(self):
        """Verify connection errors raise DataRepositoryConnectionError with sanitized message."""
        def failing_connect():
            raise Exception("connection to server at localhost:5432 failed: password was secret123")

        repo = PostgreSQLDataRepository(password="secret123", connect_fn=failing_connect)
        with self.assertRaises(DataRepositoryConnectionError) as ctx:
            repo.get_sector_distribution()

        self.assertNotIn("secret123", str(ctx.exception))
        self.assertIn("********", str(ctx.exception))

    # 8. No silent fallback to filesystem on connection error
    def test_no_silent_fallback_on_connection_error(self):
        """Verify that connection failure does NOT fallback to filesystem data."""
        def failing_connect():
            raise Exception("Database server offline")

        repo = PostgreSQLDataRepository(connect_fn=failing_connect)
        with self.assertRaises(DataRepositoryConnectionError):
            repo.get_sector_distribution()

    # 9. Missing table error handling
    def test_missing_table_raises_filenotfound(self):
        """Verify missing table query error raises FileNotFoundError."""
        class MockMissingTableCursor(MockCursor):
            def execute(self, query, params=None):
                if "SET search_path" in query:
                    return
                raise Exception('relation "research.sector_distribution" does not exist')

        mock_conn = MockConnection(MockMissingTableCursor())
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        with self.assertRaises(FileNotFoundError) as ctx:
            repo.get_sector_distribution()

        self.assertIn("does not exist", str(ctx.exception))

    # 10. get_sector_distribution success
    def test_get_sector_distribution_success(self):
        """Verify get_sector_distribution returns expected DataFrame and columns."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        df = repo.get_sector_distribution()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 2)
        self.assertIn("sector", df.columns)
        self.assertIn("Total_Obs", df.columns)
        self.assertIn("Entry_Rate_Pct", df.columns)
        self.assertEqual(df["sector"].iloc[0], "Aerospace")

    # 11. get_dtw_distance_matrix success
    def test_get_dtw_distance_matrix_success(self):
        """Verify get_dtw_distance_matrix sets country index matching index_col=0 contract."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        df = repo.get_dtw_distance_matrix()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(list(df.index), ["BRA", "USA"])
        self.assertEqual(list(df.columns), ["BRA", "USA"])
        self.assertEqual(df.loc["BRA", "USA"], 55.19)

    # 12. get_dtw_assignments success
    def test_get_dtw_assignments_success(self):
        """Verify get_dtw_assignments returns developmental position metrics."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        df = repo.get_dtw_assignments()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("Country", df.columns)
        self.assertIn("Cluster_ID", df.columns)
        self.assertEqual(df["Country"].iloc[0], "BRA")

    # 13. get_product_mapping success
    def test_get_product_mapping_success(self):
        """Verify get_product_mapping returns HS4 product metadata."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        df = repo.get_product_mapping()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("hs4_code", df.columns)
        self.assertIn("product_name", df.columns)
        self.assertEqual(df["hs4_code"].iloc[0], 2801)

    # 14. get_country_metadata success
    def test_get_country_metadata_success(self):
        """Verify get_country_metadata returns country reference metadata."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        df = repo.get_country_metadata()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("iso3", df.columns)
        self.assertIn("country", df.columns)
        self.assertEqual(df["iso3"].iloc[0], "USA")

    # 15. get_test_predictions success
    def test_get_test_predictions_success(self):
        """Verify get_test_predictions returns holdout predictions."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        df = repo.get_test_predictions()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("actual_entry", df.columns)
        self.assertIn("pred_prob_b7_xgboost", df.columns)
        self.assertEqual(df["country"].iloc[0], "BRA")

    # 16. get_frozen_evaluations success
    def test_get_frozen_evaluations_success(self):
        """Verify get_frozen_evaluations returns official evaluation metrics."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        df = repo.get_frozen_evaluations()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("Model", df.columns)
        self.assertIn("Test_F1_Score", df.columns)
        self.assertEqual(df["Model"].iloc[0], "Model_B2_Macro")

    # 17. get_threshold_leakage_audit success
    def test_get_threshold_leakage_audit_success(self):
        """Verify get_threshold_leakage_audit returns methodological audit."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        df = repo.get_threshold_leakage_audit()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertIn("Model", df.columns)
        self.assertIn("Methodological_Validity", df.columns)
        self.assertEqual(df["Evaluation_Type"].iloc[0], "Flawed_Leaked_Test_Tuned")

    # 18. get_frozen_thresholds parsed JSON dict
    def test_get_frozen_thresholds_success(self):
        """Verify get_frozen_thresholds returns deep-copied dictionary artifact."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        data = repo.get_frozen_thresholds()
        self.assertIsInstance(data, dict)
        self.assertIn("artifact_metadata", data)
        self.assertIn("selected_thresholds", data)
        self.assertEqual(
            data["selected_thresholds"]["Model_B2_Macro"]["frozen_threshold_f1"],
            0.0774,
        )

    # 19. get_frozen_thresholds empty result raises FileNotFoundError
    def test_get_frozen_thresholds_missing_raises_filenotfound(self):
        """Verify missing artifact record raises FileNotFoundError."""
        empty_responses = {"frozen_threshold_artifacts": (["artifact_data"], [])}
        mock_cursor = MockCursor(empty_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        with self.assertRaises(FileNotFoundError):
            repo.get_frozen_thresholds()

    # 20. Layer A gravity panel excluded by default
    def test_get_gravity_panel_excluded_by_default(self):
        """Verify gravity panel raises FileNotFoundError when has_gravity_panel=False."""
        repo = PostgreSQLDataRepository(has_gravity_panel=False)
        with self.assertRaises(FileNotFoundError) as ctx:
            repo.get_gravity_panel()
        self.assertIn("not provisioned in the initial PostgreSQL mirror", str(ctx.exception))

    # 21. Layer A gravity panel invalid year raises ValueError
    def test_get_gravity_panel_invalid_year(self):
        """Verify invalid year argument raises ValueError."""
        repo = PostgreSQLDataRepository(has_gravity_panel=True)
        with self.assertRaises(ValueError) as ctx:
            repo.get_gravity_panel(year="invalid_year")
        self.assertIn("Year filter must be an integer", str(ctx.exception))

    # 22. Layer A gravity panel parameterized query when provisioned
    def test_get_gravity_panel_parameterized_query(self):
        """Verify gravity panel executes parameterized query with explicit ORDER BY."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(has_gravity_panel=True, connect_fn=lambda: mock_conn)

        df = repo.get_gravity_panel(year=2024)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 2)

        # Check last executed query for parameter binding
        query, params = mock_cursor.executed_queries[-1]
        self.assertIn("WHERE year = %s", query)
        self.assertIn("ORDER BY country, year, product_code", query)
        self.assertEqual(params, (2024,))

    # 23. Defensive copying: DataFrame mutation does not alter subsequent calls
    def test_defensive_copying_dataframe(self):
        """Verify mutating a returned DataFrame does not affect subsequent calls."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        df1 = repo.get_sector_distribution()
        df1["sector"] = "MUTATED"

        df2 = repo.get_sector_distribution()
        self.assertEqual(df2["sector"].iloc[0], "Aerospace")

    # 24. Defensive copying: Dict mutation does not alter subsequent calls
    def test_defensive_copying_dict(self):
        """Verify mutating returned threshold dict does not affect subsequent calls."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        d1 = repo.get_frozen_thresholds()
        d1["artifact_metadata"]["version"] = "99.9.9"

        d2 = repo.get_frozen_thresholds()
        self.assertEqual(d2["artifact_metadata"]["version"], "2.0.0")

    # 25. Parameterization for frozen threshold artifact query
    def test_parameterization_frozen_thresholds(self):
        """Verify artifact_id query uses %s parameter binding."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        repo.get_frozen_thresholds()
        query, params = mock_cursor.executed_queries[-1]
        self.assertIn("WHERE artifact_id = %s", query)
        self.assertEqual(params, ("frozen_threshold_selection",))

    # 26. Deterministic ordering verified across all analytical queries
    def test_deterministic_ordering_in_queries(self):
        """Verify all analytical accessor queries contain explicit ORDER BY clauses."""
        mock_cursor = MockCursor(self.sample_responses)
        mock_conn = MockConnection(mock_cursor)
        repo = PostgreSQLDataRepository(connect_fn=lambda: mock_conn)

        accessors = [
            ("get_sector_distribution", "ORDER BY sector"),
            ("get_dtw_distance_matrix", "ORDER BY country_iso3"),
            ("get_dtw_assignments", "ORDER BY country"),
            ("get_product_mapping", "ORDER BY hs4_code"),
            ("get_country_metadata", "ORDER BY iso3"),
            ("get_test_predictions", "ORDER BY country, year, product_code"),
            ("get_frozen_evaluations", "ORDER BY model"),
            ("get_threshold_leakage_audit", "ORDER BY model, evaluation_type"),
        ]

        for method_name, expected_order in accessors:
            getattr(repo, method_name)()
            query, _ = mock_cursor.executed_queries[-1]
            self.assertIn(expected_order.lower(), query.lower())


if __name__ == "__main__":
    unittest.main()
