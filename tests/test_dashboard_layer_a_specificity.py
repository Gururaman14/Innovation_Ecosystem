import unittest
from unittest.mock import MagicMock, patch

from src.storage import FileSystemDataRepository, is_layer_a_excluded_error
from src.storage.postgresql import PostgreSQLDataRepository
from dashboard.views.siting import render_enterprise_siting
from tests.pg_mock_helpers import _MockConn, _MockCursor, _build_synthetic_pg_responses


class TestLayerAErrorSpecificity(unittest.TestCase):

    def test_layer_a_classification_specificity(self):
        pg_repo = PostgreSQLDataRepository(has_gravity_panel=False)
        pg_provisioned_repo = PostgreSQLDataRepository(has_gravity_panel=True)
        fs_repo = FileSystemDataRepository()

        layer_a_err = FileNotFoundError(
            "Required dataset 'gravity_panel' (table 'research.layer_a_gravity_panel') "
            "is not provisioned in the initial PostgreSQL mirror."
        )
        self.assertTrue(is_layer_a_excluded_error(pg_repo, layer_a_err))

        missing_sector = FileNotFoundError(
            "Required table 'research.sector_distribution' does not exist in schema 'research'."
        )
        missing_dtw = FileNotFoundError(
            "Required table 'research.dtw_cluster_assignments' does not exist in schema 'research'."
        )
        self.assertFalse(is_layer_a_excluded_error(pg_repo, missing_sector))
        self.assertFalse(is_layer_a_excluded_error(pg_repo, missing_dtw))

        self.assertFalse(is_layer_a_excluded_error(pg_repo, FileNotFoundError("generic missing file")))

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


if __name__ == '__main__':
    unittest.main()
