import io
import unittest
from unittest.mock import MagicMock, patch

import run_pipeline


class TestPipelineOrchestration(unittest.TestCase):
    """
    Isolated unit tests for master pipeline CLI argument parsing,
    safe default execution, composite validation, stage routing,
    conflict rejection, and failure propagation.

    All pipeline stage functions are strictly mocked to ensure
    zero research models, DTW engines, or filesystem persistence
    are invoked during testing.
    """

    def setUp(self):
        # Create a mock for each of the 5 pipeline stages
        self.mock_contracts = MagicMock()
        self.mock_econometrics = MagicMock()
        self.mock_decision = MagicMock()
        self.mock_dtw = MagicMock()
        self.mock_tests = MagicMock()

        self.patches = [
            patch.object(run_pipeline, "run_stage_contracts", self.mock_contracts),
            patch.object(run_pipeline, "run_stage_econometrics", self.mock_econometrics),
            patch.object(run_pipeline, "run_stage_decision_analytics", self.mock_decision),
            patch.object(run_pipeline, "run_stage_dtw", self.mock_dtw),
            patch.object(run_pipeline, "run_stage_tests", self.mock_tests),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    def test_default_invocation_executes_no_stages_and_exits_cleanly(self):
        """A bare invocation (no CLI args) must print help and exit 0 without running any stage."""
        with patch("sys.stdout", new_callable=io.StringIO) as fake_out:
            exit_code = run_pipeline.main([])

        self.assertEqual(exit_code, 0)
        self.mock_contracts.assert_not_called()
        self.mock_econometrics.assert_not_called()
        self.mock_decision.assert_not_called()
        self.mock_dtw.assert_not_called()
        self.mock_tests.assert_not_called()

        output = fake_out.getvalue()
        self.assertIn("SAFE DEFAULT", output)
        self.assertIn("--validate", output)
        self.assertIn("--all", output)

    def test_explicit_stage_contracts_routing(self):
        """--stage contracts must invoke only run_stage_contracts."""
        exit_code = run_pipeline.main(["--stage", "contracts"])
        self.assertEqual(exit_code, 0)
        self.mock_contracts.assert_called_once()
        self.mock_econometrics.assert_not_called()
        self.mock_decision.assert_not_called()
        self.mock_dtw.assert_not_called()
        self.mock_tests.assert_not_called()

    def test_explicit_stage_econometrics_routing(self):
        """--stage econometrics must invoke only run_stage_econometrics."""
        exit_code = run_pipeline.main(["--stage", "econometrics"])
        self.assertEqual(exit_code, 0)
        self.mock_econometrics.assert_called_once()
        self.mock_contracts.assert_not_called()
        self.mock_decision.assert_not_called()
        self.mock_dtw.assert_not_called()
        self.mock_tests.assert_not_called()

    def test_explicit_stage_decision_analytics_routing(self):
        """--stage decision-analytics must invoke only run_stage_decision_analytics."""
        exit_code = run_pipeline.main(["--stage", "decision-analytics"])
        self.assertEqual(exit_code, 0)
        self.mock_decision.assert_called_once()
        self.mock_contracts.assert_not_called()
        self.mock_econometrics.assert_not_called()
        self.mock_dtw.assert_not_called()
        self.mock_tests.assert_not_called()

    def test_explicit_stage_dtw_routing(self):
        """--stage dtw must invoke only run_stage_dtw."""
        exit_code = run_pipeline.main(["--stage", "dtw"])
        self.assertEqual(exit_code, 0)
        self.mock_dtw.assert_called_once()
        self.mock_contracts.assert_not_called()
        self.mock_econometrics.assert_not_called()
        self.mock_decision.assert_not_called()
        self.mock_tests.assert_not_called()

    def test_explicit_stage_tests_routing(self):
        """--stage tests must invoke only run_stage_tests."""
        exit_code = run_pipeline.main(["--stage", "tests"])
        self.assertEqual(exit_code, 0)
        self.mock_tests.assert_called_once()
        self.mock_contracts.assert_not_called()
        self.mock_econometrics.assert_not_called()
        self.mock_decision.assert_not_called()
        self.mock_dtw.assert_not_called()

    def test_explicit_all_flag_executes_all_stages_in_order(self):
        """--all must invoke all 5 stages in the established pipeline order."""
        manager = MagicMock()
        manager.attach_mock(self.mock_contracts, "contracts")
        manager.attach_mock(self.mock_econometrics, "econometrics")
        manager.attach_mock(self.mock_decision, "decision")
        manager.attach_mock(self.mock_dtw, "dtw")
        manager.attach_mock(self.mock_tests, "tests")

        exit_code = run_pipeline.main(["--all"])
        self.assertEqual(exit_code, 0)

        expected_calls = [
            unittest.mock.call.contracts(),
            unittest.mock.call.econometrics(),
            unittest.mock.call.decision(),
            unittest.mock.call.dtw(),
            unittest.mock.call.tests(),
        ]
        self.assertEqual(manager.mock_calls, expected_calls)

    def test_explicit_stage_all_executes_all_stages_in_order(self):
        """--stage all must invoke all 5 stages in the established pipeline order."""
        manager = MagicMock()
        manager.attach_mock(self.mock_contracts, "contracts")
        manager.attach_mock(self.mock_econometrics, "econometrics")
        manager.attach_mock(self.mock_decision, "decision")
        manager.attach_mock(self.mock_dtw, "dtw")
        manager.attach_mock(self.mock_tests, "tests")

        exit_code = run_pipeline.main(["--stage", "all"])
        self.assertEqual(exit_code, 0)

        expected_calls = [
            unittest.mock.call.contracts(),
            unittest.mock.call.econometrics(),
            unittest.mock.call.decision(),
            unittest.mock.call.dtw(),
            unittest.mock.call.tests(),
        ]
        self.assertEqual(manager.mock_calls, expected_calls)

    def test_composite_validate_flag_routes_only_read_only_stages(self):
        """--validate must execute contracts -> decision-analytics -> tests, and omit econometrics and dtw."""
        manager = MagicMock()
        manager.attach_mock(self.mock_contracts, "contracts")
        manager.attach_mock(self.mock_decision, "decision")
        manager.attach_mock(self.mock_tests, "tests")

        with patch("sys.stdout", new_callable=io.StringIO) as fake_out:
            exit_code = run_pipeline.main(["--validate"])

        self.assertEqual(exit_code, 0)
        expected_calls = [
            unittest.mock.call.contracts(),
            unittest.mock.call.decision(),
            unittest.mock.call.tests(),
        ]
        self.assertEqual(manager.mock_calls, expected_calls)

        # Output-generating stages must strictly NOT be invoked
        self.mock_econometrics.assert_not_called()
        self.mock_dtw.assert_not_called()

        output = fake_out.getvalue()
        self.assertIn("COMPOSITE VALIDATION COMPLETED SUCCESSFULLY", output)

    def test_conflict_validate_and_all(self):
        """Combining --validate with --all must be rejected with SystemExit."""
        with patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as cm:
                run_pipeline.main(["--validate", "--all"])
            self.assertEqual(cm.exception.code, 2)

    def test_conflict_validate_and_stage(self):
        """Combining --validate with --stage must be rejected with SystemExit."""
        with patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as cm:
                run_pipeline.main(["--validate", "--stage", "contracts"])
            self.assertEqual(cm.exception.code, 2)

    def test_conflict_all_and_individual_stage(self):
        """Combining --all with an individual --stage must be rejected with SystemExit."""
        with patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as cm:
                run_pipeline.main(["--all", "--stage", "dtw"])
            self.assertEqual(cm.exception.code, 2)

    def test_invalid_stage_choice(self):
        """Supplying an unrecognized stage name must be rejected by argparse."""
        with patch("sys.stderr", new_callable=io.StringIO):
            with self.assertRaises(SystemExit) as cm:
                run_pipeline.main(["--stage", "unrecognized_stage"])
            self.assertEqual(cm.exception.code, 2)

    def test_failure_propagation_in_composite_validation(self):
        """If a stage fails during --validate, subsequent stages must not execute and the exception must propagate."""
        self.mock_contracts.side_effect = RuntimeError("Simulated Stage 1 failure")

        with patch("sys.stdout", new_callable=io.StringIO) as fake_out:
            with self.assertRaises(RuntimeError) as cm:
                run_pipeline.main(["--validate"])
            self.assertIn("Simulated Stage 1 failure", str(cm.exception))

        self.mock_decision.assert_not_called()
        self.mock_tests.assert_not_called()
        self.assertNotIn("COMPOSITE VALIDATION COMPLETED SUCCESSFULLY", fake_out.getvalue())

    def test_failure_propagation_in_full_pipeline(self):
        """If a stage fails during --all, subsequent stages must not execute and the exception must propagate."""
        self.mock_econometrics.side_effect = RuntimeError("Simulated Stage 2 failure")

        with patch("sys.stdout", new_callable=io.StringIO) as fake_out:
            with self.assertRaises(RuntimeError) as cm:
                run_pipeline.main(["--all"])
            self.assertIn("Simulated Stage 2 failure", str(cm.exception))

        self.mock_contracts.assert_called_once()
        self.mock_decision.assert_not_called()
        self.mock_dtw.assert_not_called()
        self.mock_tests.assert_not_called()
        self.assertNotIn("PIPELINE EXECUTION COMPLETED SUCCESSFULLY", fake_out.getvalue())


if __name__ == "__main__":
    unittest.main()
