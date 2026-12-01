import logging
import os
import unittest
from unittest.mock import MagicMock, patch

from src.storage.postgresql import DataRepositoryConnectionError, DataRepositoryQueryError, PostgreSQLDataRepository
import dashboard.app as dashboard_app
from dashboard.data_loader import load_cached_data
from tests.pg_mock_helpers import _MockConn, _build_synthetic_pg_responses


class TestErrorPropagationAndCredentialSafety(unittest.TestCase):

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


if __name__ == '__main__':
    unittest.main()
