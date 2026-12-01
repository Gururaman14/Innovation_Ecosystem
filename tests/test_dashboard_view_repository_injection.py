import unittest
from unittest.mock import MagicMock, patch

from src.storage.postgresql import PostgreSQLDataRepository
import dashboard.app as dashboard_app
from dashboard.views.policy_simulator import render_policy_simulator
from dashboard.views.siting import render_enterprise_siting
from tests.pg_mock_helpers import _MockConn, _build_synthetic_pg_responses


class TestDashboardViewRepositoryInjection(unittest.TestCase):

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


if __name__ == '__main__':
    unittest.main()
