"""
Isolated, hermetic test suite for Phase 7.3E.2 dashboard backend selection,
cache isolation, error propagation, repository injection, Layer A limitations,
and credential safety. Uses mocks and synthetic fixtures only (zero live PostgreSQL).
"""

import json
import logging
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

from src.storage import (
    FileSystemDataRepository, InMemoryDataRepository, create_repository,
    get_repository_cache_identity, get_storage_backend_name, is_layer_a_excluded_error,
)
from src.storage.postgresql import DataRepositoryConnectionError, DataRepositoryQueryError, PostgreSQLDataRepository
import dashboard.app as dashboard_app
from dashboard.data_loader import load_cached_data
from dashboard.views.policy_simulator import render_policy_simulator
from dashboard.views.siting import render_enterprise_siting


def _build_synthetic_pg_responses():
    """Return minimal valid DB-API response tuples for mocked PostgreSQLDataRepository."""
    return {
        "sector_distribution": (
            ["sector", "Total_Obs", "Entry_Events", "Entry_Rate_Pct", "Mean_Density"],
            [("Aerospace", 563, 18, 3.197, 0.234)],
        ),
        "dtw_distance_matrix": (
            ["country_iso3", "BRA", "USA"],
            [("BRA", 0.0, 55.19), ("USA", 55.19, 0.0)],
        ),
        "dtw_cluster_assignments": (
            [
                "Country",
                "Cluster_ID",
                "Cluster_Archetype",
                "Mean_Density_2024",
                "RD_Expenditure_2024",
                "Active_HighTech_Products_2024",
                "Total_Exports_Billion_USD_2024",
            ],
            [("BRA", 1, "Catching-Up", 0.0693, 1.19, 240, 44.05)],
        ),
        "product_mapping": (
            [
                "product_code",
                "product_name",
                "category",
                "is_target",
                "hs4_code",
                "hs4_description",
                "sector",
                "is_target_product",
            ],
            [(8542, "Electronic ICs", "Electronics", 1, 8542, "Electronic ICs", "Electronics", 1)],
        ),
        "country_metadata": (
            ["country", "iso3", "reporter_code", "region", "economic_group", "sample_status", "notes"],
            [("Brazil", "BRA", 76, "Latin America", "Emerging", "Included", "Sample")],
        ),
        "test_predictions": (
            [
                "country",
                "year",
                "product_code",
                "actual_entry",
                "pred_prob_b2_macro",
                "pred_prob_b4_firth",
                "pred_prob_b6_elasticnet",
                "pred_prob_b7_xgboost",
            ],
            [("BRA", 2019, 8542, 0, 0.012, 0.013, 0.015, 0.006)],
        ),
        "test_evaluation_frozen_thresholds": (
            ["Model", "Test_ROC_AUC"],
            [("Model_B7_XGBoost", 0.825)],
        ),
        "threshold_leakage_audit": (
            ["Model", "Evaluation_Type"],
            [("Model_B7_XGBoost", "Corrected_Frozen_Training_F1")],
        ),
        "frozen_threshold_artifacts": (
            ["artifact_data"],
            [(json.dumps({"artifact_metadata": {"version": "2.0.0", "validation_data_sha256": "pg_sha"}, "selected_thresholds": {}}),)],
        ),
    }


class _MockCursor:
    def __init__(self, responses):
        self._responses = responses
        self.description = None
        self._rows = []

    def execute(self, query, params=None):
        for pattern, (cols, rows) in self._responses.items():
            if pattern in query.lower():
                self.description = [(c, None, None, None, None, None, None) for c in cols]
                self._rows = rows
                return
        self.description = [("col", None, None, None, None, None, None)]
        self._rows = []

    def fetchall(self):
        return list(self._rows)

    def close(self):
        pass


class _MockConn:
    def __init__(self, responses):
        self._responses = responses

    def cursor(self):
        return _MockCursor(self._responses)

    def close(self):
        pass


class TestBackendFactory(unittest.TestCase):
    """Verify explicit storage backend selection and lazy PostgreSQL import."""

    def test_unset_env_defaults_to_filesystem(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(get_storage_backend_name(), "filesystem")
            repo = create_repository()
            self.assertIsInstance(repo, FileSystemDataRepository)

    def test_blank_env_defaults_to_filesystem(self):
        with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "   "}, clear=True):
            self.assertEqual(get_storage_backend_name(), "filesystem")
            repo = create_repository()
            self.assertIsInstance(repo, FileSystemDataRepository)

    def test_explicit_filesystem_backend(self):
        with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "FileSystem"}, clear=True):
            self.assertEqual(get_storage_backend_name(), "filesystem")
            repo = create_repository()
            self.assertIsInstance(repo, FileSystemDataRepository)

    def test_explicit_postgresql_backend_without_live_connection(self):
        with patch.dict(
            os.environ,
            {
                "INNOVATION_STORAGE_BACKEND": "PostgreSQL",
                "INNOVATION_DB_HOST": "pg-mock-host",
                "INNOVATION_DB_PORT": "5439",
                "INNOVATION_DB_NAME": "innovation_ecosystem",
                "INNOVATION_DB_SCHEMA": "research",
            },
            clear=True,
        ):
            self.assertEqual(get_storage_backend_name(), "postgresql")
            repo = create_repository()
            self.assertIsInstance(repo, PostgreSQLDataRepository)
            self.assertEqual(repo.host, "pg-mock-host")
            self.assertEqual(repo.port, 5439)
            self.assertEqual(repo.database, "innovation_ecosystem")
            self.assertEqual(repo.schema, "research")

    def test_invalid_or_inmemory_backend_rejected_explicitly(self):
        for bad_val in ("memory", "in_memory", "sqlite", "postgres_invalid"):
            with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": bad_val}, clear=True):
                with self.assertRaises(ValueError):
                    get_storage_backend_name()
                with self.assertRaises(ValueError):
                    create_repository()

    def test_lazy_postgresql_import(self):
        saved_pg = sys.modules.pop("src.storage.postgresql", None)
        try:
            with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "filesystem"}, clear=True):
                repo = create_repository()
                self.assertIsInstance(repo, FileSystemDataRepository)
                self.assertNotIn("src.storage.postgresql", sys.modules)

            with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "postgresql"}, clear=True):
                repo = create_repository()
                self.assertIn("src.storage.postgresql", sys.modules)
                self.assertEqual(type(repo).__name__, "PostgreSQLDataRepository")
        finally:
            if saved_pg is not None:
                sys.modules["src.storage.postgresql"] = saved_pg


class TestCacheIsolation(unittest.TestCase):
    """Verify Streamlit cache isolation across backends and credential exclusion."""

    def setUp(self):
        load_cached_data.clear()

    def tearDown(self):
        load_cached_data.clear()

    def test_cache_identities_are_distinct_and_credential_free(self):
        secret = "SuperSecretDbPass!999"
        fs_repo = FileSystemDataRepository()
        pg_repo_a = PostgreSQLDataRepository(
            connection_url=f"postgresql://analyst:{secret}@db-a.local:5432/innovation_ecosystem",
            schema="research",
        )
        pg_repo_b = PostgreSQLDataRepository(
            host="db-b.local",
            port=5432,
            database="innovation_ecosystem",
            user="analyst",
            password=secret,
            schema="staging",
        )
        mem_repo = InMemoryDataRepository()

        id_fs = get_repository_cache_identity(fs_repo)
        id_pg_a = get_repository_cache_identity(pg_repo_a)
        id_pg_b = get_repository_cache_identity(pg_repo_b)
        id_mem = get_repository_cache_identity(mem_repo)

        self.assertEqual(len({id_fs, id_pg_a, id_pg_b, id_mem}), 4)
        for ident in (id_fs, id_pg_a, id_pg_b, id_mem):
            self.assertNotIn(secret, ident)

    def test_cached_loader_does_not_collide_between_filesystem_and_postgresql(self):
        pg_responses = _build_synthetic_pg_responses()
        pg_repo = PostgreSQLDataRepository(connect_fn=lambda: _MockConn(pg_responses))

        with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "filesystem"}, clear=True):
            fs_res = load_cached_data()

        with patch("dashboard.data_loader.create_repository", return_value=pg_repo):
            with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "postgresql"}, clear=True):
                pg_res = load_cached_data()

        # Filesystem has 7 sectors, 1713 predictions; mocked PostgreSQL has 1 row each
        self.assertGreater(len(fs_res[0]), 1)
        self.assertEqual(len(pg_res[0]), 1)
        self.assertEqual(pg_res[6]["artifact_metadata"]["validation_data_sha256"], "pg_sha")
        self.assertNotEqual(
            fs_res[6]["artifact_metadata"]["validation_data_sha256"],
            pg_res[6]["artifact_metadata"]["validation_data_sha256"],
        )

    def test_cache_clear_remains_functional(self):
        calls = 0

        def make_conn():
            nonlocal calls
            calls += 1
            return _MockConn(_build_synthetic_pg_responses())

        pg_repo = PostgreSQLDataRepository(connect_fn=make_conn)
        load_cached_data(_repository=pg_repo)
        first_count = calls
        load_cached_data(_repository=pg_repo)
        self.assertEqual(calls, first_count)

        load_cached_data.clear()
        load_cached_data(_repository=pg_repo)
        self.assertGreater(calls, first_count)


class TestErrorPropagationAndCredentialSafety(unittest.TestCase):
    """Verify DB errors propagate uncaching without filesystem fallback or password leaks."""

    def setUp(self):
        load_cached_data.clear()

    def tearDown(self):
        load_cached_data.clear()

    def test_connection_failure_propagates_and_is_not_cached_or_fallen_back(self):
        secret = "UltraSecretPgPass!987"
        should_fail = True

        def toggle_connect():
            if should_fail:
                raise Exception(f"password authentication failed for password={secret}")
            return _MockConn(_build_synthetic_pg_responses())

        pg_repo = PostgreSQLDataRepository(password=secret, connect_fn=toggle_connect)

        with patch("src.storage.filesystem.FileSystemDataRepository.__init__", side_effect=AssertionError("Unexpected filesystem fallback")):
            with self.assertRaises(DataRepositoryConnectionError) as ctx:
                load_cached_data(_repository=pg_repo)

            self.assertNotIn(secret, str(ctx.exception))
            self.assertIn("********", str(ctx.exception))

            # Recover connection: failed call must NOT have been cached
            should_fail = False
            res = load_cached_data(_repository=pg_repo)
            self.assertIsNotNone(res[0])
            self.assertEqual(len(res[0]), 1)

    def test_query_error_propagates_without_filesystem_fallback(self):
        class FailingQueryCursor:
            def execute(self, query, params=None):
                if "SET search_path" in query:
                    return
                raise Exception("permission denied for schema research")

            def close(self):
                pass

        class FailingQueryConn:
            def cursor(self):
                return FailingQueryCursor()

            def close(self):
                pass

        pg_repo = PostgreSQLDataRepository(connect_fn=lambda: FailingQueryConn())
        with patch("src.storage.filesystem.FileSystemDataRepository.__init__", side_effect=AssertionError("Unexpected filesystem fallback")):
            with self.assertRaises(DataRepositoryQueryError):
                load_cached_data(_repository=pg_repo)

    def test_dashboard_app_error_ui_sanitized_and_stops_without_leaking_password(self):
        secret = "UltraSecretPgPass!987"
        pg_repo = PostgreSQLDataRepository(
            password=secret,
            connect_fn=lambda: (_ for _ in ()).throw(Exception(f"failed with {secret}")),
        )

        mock_st = MagicMock()
        log_records = []

        class ListHandler(logging.Handler):
            def emit(self, record):
                log_records.append(self.format(record))

        handler = ListHandler()
        dash_logger = logging.getLogger("innovation_ecosystem.dashboard")
        pg_logger = logging.getLogger("innovation_ecosystem.storage.postgresql")
        dash_logger.addHandler(handler)
        pg_logger.addHandler(handler)

        try:
            with patch.object(dashboard_app, "st", mock_st):
                with patch("src.storage.filesystem.FileSystemDataRepository.__init__", side_effect=AssertionError("Unexpected filesystem fallback")):
                    result = dashboard_app.load_dashboard_datasets(pg_repo)

            self.assertIsNone(result)
            mock_st.error.assert_called_once()
            mock_st.stop.assert_called_once()
            error_ui_text = mock_st.error.call_args[0][0]
            self.assertNotIn(secret, error_ui_text)
            self.assertIn("PostgreSQL", error_ui_text)
            for msg in log_records:
                self.assertNotIn(secret, msg)
        finally:
            dash_logger.removeHandler(handler)
            pg_logger.removeHandler(handler)

    def test_dashboard_app_rejects_invalid_backend_safely(self):
        mock_st = MagicMock()
        with patch.object(dashboard_app, "st", mock_st):
            with patch.dict(os.environ, {"INNOVATION_STORAGE_BACKEND": "invalid_db"}, clear=True):
                repo = dashboard_app.resolve_dashboard_repository()
        self.assertIsNone(repo)
        mock_st.error.assert_called_once()
        mock_st.stop.assert_called_once()


class TestRepositoryInjectionAndLayerALimitation(unittest.TestCase):
    """Verify view injection and explicit Layer A exclusion messages under PostgreSQL."""

    def test_dispatch_view_passes_selected_repository_to_siting_and_simulator(self):
        pg_repo = PostgreSQLDataRepository(connect_fn=lambda: _MockConn(_build_synthetic_pg_responses()))

        with patch.object(dashboard_app, "render_enterprise_siting") as mock_siting:
            dashboard_app.dispatch_view("Enterprise Siting", pg_repo, None, None, None, None, None, None)
            mock_siting.assert_called_once_with(repository=pg_repo)

        with patch.object(dashboard_app, "render_policy_simulator") as mock_sim:
            dashboard_app.dispatch_view("R&D Policy Simulator", pg_repo, None, None, None, None, None, None)
            mock_sim.assert_called_once_with(repository=pg_repo)

    def test_siting_view_reports_layer_a_limitation_without_filesystem_fallback(self):
        pg_repo = PostgreSQLDataRepository(
            has_gravity_panel=False,
            connect_fn=lambda: _MockConn(_build_synthetic_pg_responses()),
        )
        mock_st = MagicMock()

        with patch("dashboard.views.siting.st", mock_st):
            with patch("src.storage.filesystem.FileSystemDataRepository.__init__", side_effect=AssertionError("Silent filesystem fallback detected")):
                render_enterprise_siting(repository=pg_repo)

        mock_st.warning.assert_called_once()
        mock_st.info.assert_called_once()
        mock_st.stop.assert_called_once()
        warning_text = mock_st.warning.call_args[0][0]
        self.assertIn("Layer A", warning_text)
        self.assertIn("PostgreSQL", warning_text)

    def test_policy_simulator_view_reports_layer_a_limitation_without_filesystem_fallback(self):
        pg_repo = PostgreSQLDataRepository(
            has_gravity_panel=False,
            connect_fn=lambda: _MockConn(_build_synthetic_pg_responses()),
        )
        mock_st = MagicMock()

        with patch("dashboard.views.policy_simulator.st", mock_st):
            with patch("src.storage.filesystem.FileSystemDataRepository.__init__", side_effect=AssertionError("Silent filesystem fallback detected")):
                render_policy_simulator(repository=pg_repo)

        mock_st.warning.assert_called_once()
        mock_st.info.assert_called_once()
        mock_st.stop.assert_called_once()
        warning_text = mock_st.warning.call_args[0][0]
        self.assertIn("Layer A", warning_text)
        self.assertIn("PostgreSQL", warning_text)

    def test_layer_a_classification_specificity(self):
        pg_repo = PostgreSQLDataRepository(has_gravity_panel=False)
        pg_provisioned_repo = PostgreSQLDataRepository(has_gravity_panel=True)
        fs_repo = FileSystemDataRepository()

        # 1. Exact PostgreSQL Layer A exclusion error -> True
        layer_a_err = FileNotFoundError(
            "Required dataset 'gravity_panel' (table 'research.layer_a_gravity_panel') "
            "is not provisioned in the initial PostgreSQL mirror."
        )
        self.assertTrue(is_layer_a_excluded_error(pg_repo, layer_a_err))

        # 2. Missing unrelated PostgreSQL relations -> False even with has_gravity_panel=False
        missing_sector = FileNotFoundError(
            "Required table 'research.sector_distribution' does not exist in schema 'research'."
        )
        missing_dtw = FileNotFoundError(
            "Required table 'research.dtw_cluster_assignments' does not exist in schema 'research'."
        )
        self.assertFalse(is_layer_a_excluded_error(pg_repo, missing_sector))
        self.assertFalse(is_layer_a_excluded_error(pg_repo, missing_dtw))

        # 3. Generic FileNotFoundError -> False
        self.assertFalse(is_layer_a_excluded_error(pg_repo, FileNotFoundError("generic missing file")))

        # 4. Provisioned PostgreSQL or Filesystem -> False
        self.assertFalse(is_layer_a_excluded_error(pg_provisioned_repo, layer_a_err))
        self.assertFalse(is_layer_a_excluded_error(fs_repo, layer_a_err))

    def test_siting_view_missing_non_layer_a_tables_does_not_claim_layer_a_exclusion(self):
        for missing_table in ("sector_distribution", "dtw_cluster_assignments"):
            class MissingTableCursor(_MockCursor):
                def execute(self, query, params=None):
                    if missing_table in query.lower():
                        raise Exception(f'relation "research.{missing_table}" does not exist')
                    super().execute(query, params)

            class MissingTableConn(_MockConn):
                def cursor(self):
                    return MissingTableCursor(self._responses)

            pg_repo = PostgreSQLDataRepository(
                has_gravity_panel=False,
                connect_fn=lambda: MissingTableConn(_build_synthetic_pg_responses()),
            )
            mock_st = MagicMock()

            with patch("dashboard.views.siting.st", mock_st):
                with patch("src.storage.filesystem.FileSystemDataRepository.__init__", side_effect=AssertionError("Silent filesystem fallback detected")):
                    render_enterprise_siting(repository=pg_repo)

            mock_st.warning.assert_not_called()
            mock_st.error.assert_called_once()
            mock_st.stop.assert_called_once()
            self.assertIn(missing_table, mock_st.error.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
