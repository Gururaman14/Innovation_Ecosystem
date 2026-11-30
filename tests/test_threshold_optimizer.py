import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from config import RESULTS_DIR
from src.decision_analytics.threshold_optimizer import (
    compute_classification_metrics,
    evaluate_threshold_grid,
    find_optimal_thresholds,
    evaluate_untouched_test_set,
    evaluate_frozen_thresholds,
    freeze_threshold_selection,
    run_threshold_optimization,
    compute_file_sha256,
)

ARTIFACT_PATH = Path("artifacts") / "threshold_selection.json"
OOF_FILE = RESULTS_DIR / "machine_learning" / "training_chronological_oof_predictions.csv"
TEST_FILE = RESULTS_DIR / "machine_learning" / "test_predictions_untouched.csv"


class TestClassificationMetrics(unittest.TestCase):

    def test_hand_calculated_synthetic_metrics(self):
        y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
        y_prob = np.array([0.9, 0.8, 0.7, 0.4, 0.2, 0.6, 0.5, 0.3, 0.2, 0.1])

        metrics = compute_classification_metrics(
            y_true, y_prob, threshold=0.50, cost_fn_ratio=5.0
        )

        self.assertEqual(metrics["tp"], 3)
        self.assertEqual(metrics["fp"], 2)
        self.assertEqual(metrics["fn"], 2)
        self.assertEqual(metrics["tn"], 3)
        self.assertAlmostEqual(metrics["precision"], 0.6, places=5)
        self.assertAlmostEqual(metrics["recall"], 0.6, places=5)
        self.assertAlmostEqual(metrics["specificity"], 0.6, places=5)
        self.assertAlmostEqual(metrics["fpr"], 0.4, places=5)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.6, places=5)
        self.assertAlmostEqual(metrics["f1_score"], 0.6, places=5)
        self.assertAlmostEqual(metrics["f2_score"], 0.6, places=5)
        self.assertAlmostEqual(metrics["mcc"], 0.2, places=5)
        self.assertAlmostEqual(metrics["enterprise_cost"], 12.0, places=2)
        self.assertAlmostEqual(metrics["normalized_cost"], 0.48, places=5)

    def test_imbalanced_rare_event_case(self):
        np.random.seed(123)

        n = 1000
        n_pos = 40

        y_true = np.zeros(n, dtype=int)
        y_true[:n_pos] = 1

        y_prob = np.zeros(n)
        y_prob[:n_pos] = np.random.beta(2, 8, n_pos)
        y_prob[n_pos:] = np.random.beta(1, 20, n - n_pos)

        grid = evaluate_threshold_grid(
            y_true,
            y_prob,
            thresholds=np.linspace(0.01, 0.30, 30)
        )

        self.assertEqual(len(grid), 30)

        recalls = grid["recall"].values
        self.assertTrue(
            np.all(np.diff(recalls) <= 1e-7),
            "Recall must be monotonically non-increasing."
        )

        specificities = grid["specificity"].values
        self.assertTrue(
            np.all(np.diff(specificities) >= -1e-7),
            "Specificity must be monotonically non-decreasing."
        )


class TestEdgeCasesAndDefensiveGuards(unittest.TestCase):

    def test_all_zeros_probabilities(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.zeros(4)

        m = compute_classification_metrics(
            y_true, y_prob, threshold=0.10
        )

        self.assertEqual(m["tp"], 0)
        self.assertEqual(m["fp"], 0)
        self.assertEqual(m["fn"], 2)
        self.assertEqual(m["tn"], 2)
        self.assertEqual(m["precision"], 0.0)
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["specificity"], 1.0)
        self.assertEqual(m["f1_score"], 0.0)

    def test_all_ones_probabilities(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.ones(4)

        m = compute_classification_metrics(
            y_true, y_prob, threshold=0.50
        )

        self.assertEqual(m["tp"], 2)
        self.assertEqual(m["fp"], 2)
        self.assertEqual(m["fn"], 0)
        self.assertEqual(m["tn"], 0)
        self.assertEqual(m["precision"], 0.50)
        self.assertEqual(m["recall"], 1.0)
        self.assertEqual(m["specificity"], 0.0)

    def test_invalid_array_lengths(self):
        y_true = np.array([0, 1, 0])
        y_prob = np.array([0.2, 0.4])

        with self.assertRaises(ValueError):
            compute_classification_metrics(
                y_true, y_prob, threshold=0.5
            )

    def test_empty_arrays(self):
        with self.assertRaises(ValueError):
            compute_classification_metrics(
                np.array([]), np.array([]), threshold=0.5
            )

    def test_probabilities_outside_bounds(self):
        y_true = np.array([0, 1])

        with self.assertRaises(ValueError):
            compute_classification_metrics(
                y_true, np.array([-0.05, 0.5]), threshold=0.5
            )

        with self.assertRaises(ValueError):
            compute_classification_metrics(
                y_true, np.array([0.5, 1.05]), threshold=0.5
            )


class TestTemporalLeakageAndExpandingWindow(unittest.TestCase):

    def test_oof_predictions_temporal_boundaries(self):
        if not OOF_FILE.exists():
            self.skipTest(f"OOF predictions file {OOF_FILE} not found.")

        df_oof = pd.read_csv(OOF_FILE)
        years = df_oof["year"].unique()

        self.assertTrue(
            all(y in [2015, 2016, 2017, 2018] for y in years),
            f"OOF predictions must strictly be within 2015-2018. Found: {years}"
        )

        self.assertTrue(
            all(y < 2019 for y in years),
            "Leakage violation: Training OOF predictions contain years >= 2019!"
        )

    def test_test_predictions_temporal_boundaries(self):
        if not TEST_FILE.exists():
            self.skipTest(f"Test predictions file {TEST_FILE} not found.")

        df_test = pd.read_csv(TEST_FILE)
        years = df_test["year"].unique()

        self.assertTrue(
            all(y >= 2019 for y in years),
            f"Test set must strictly contain years >= 2019. Found: {years}"
        )

        self.assertEqual(
            len(df_test), 1713,
            f"Test set size must be 1,713. Got: {len(df_test)}"
        )

        self.assertEqual(
            int(df_test["actual_entry"].sum()), 76,
            "Test set positive events must be 76."
        )


class TestFrozenArtifactIntegrity(unittest.TestCase):

    def test_frozen_artifact_existence_and_schema(self):
        self.assertTrue(
            ARTIFACT_PATH.exists(),
            f"Missing frozen threshold artifact: {ARTIFACT_PATH}"
        )

        with open(ARTIFACT_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("artifact_metadata", data)
        self.assertIn("selected_thresholds", data)

        meta = data["artifact_metadata"]

        self.assertEqual(
            meta["artifact_name"], "frozen_threshold_selection"
        )
        self.assertIn(meta["version"], ["1.0.0", "2.0.0"])
        self.assertIn("Strictly Leakage-Free", meta["evaluation_principle"])
        self.assertEqual(
            meta["validation_window"],
            "2015-2018 Expanding Chronological Folds"
        )
        self.assertEqual(
            meta["test_set_isolation"],
            "Preserved 100% Untouched (2019-2024)"
        )
        self.assertIn("validation_data_sha256", meta)

        models = data["selected_thresholds"]

        required_models = [
            "Model_B2_Macro",
            "Model_B4_Firth",
            "Model_B6_ElasticNet",
            "Model_B7_XGBoost"
        ]

        for model in required_models:
            self.assertIn(model, models)

            spec = models[model]

            self.assertIn("frozen_threshold_f1", spec)
            self.assertIn("frozen_threshold_f2", spec)

            self.assertGreater(spec["frozen_threshold_f1"], 0.0)
            self.assertLess(spec["frozen_threshold_f1"], 1.0)

            self.assertGreater(spec["frozen_threshold_f2"], 0.0)
            self.assertLess(spec["frozen_threshold_f2"], 1.0)

            self.assertEqual(spec["validation_n"], 1195)
            self.assertEqual(spec["validation_events"], 37)


class TestThresholdOptimizationFunctions(unittest.TestCase):

    def test_find_optimal_thresholds_interface(self):
        np.random.seed(42)

        y_true = np.random.binomial(1, 0.05, 200)
        y_prob = np.random.uniform(0.01, 0.30, 200)

        opt = find_optimal_thresholds(y_true, y_prob)

        self.assertIn("f1_optimal", opt)
        self.assertIn("f2_optimal", opt)
        self.assertIn("youden_optimal", opt)
        self.assertIn("cost_optimal", opt)

        self.assertIn("threshold", opt["f1_optimal"])
        self.assertIn("threshold", opt["f2_optimal"])
        self.assertGreater(opt["f1_optimal"]["threshold"], 0.0)

    def test_evaluate_untouched_test_set_execution(self):
        if not TEST_FILE.exists() or not ARTIFACT_PATH.exists():
            self.skipTest(
                "Missing test predictions or frozen artifact."
            )

        df_eval, df_comp = evaluate_untouched_test_set(
            test_filepath=TEST_FILE,
            frozen_artifact_path=ARTIFACT_PATH
        )

        self.assertIsInstance(df_eval, pd.DataFrame)
        self.assertIsInstance(df_comp, pd.DataFrame)

        self.assertEqual(len(df_eval), 4)
        self.assertIn("Test_Precision_at_F1", df_eval.columns)
        self.assertIn("Test_Recall_at_F1", df_eval.columns)
        self.assertIn("Test_F1_Score", df_eval.columns)
        self.assertIn("Frozen_F1_Threshold", df_eval.columns)

        self.assertEqual(len(df_comp), 12)
        self.assertIn("Methodological_Validity", df_comp.columns)


class TestThresholdFreezingSafeguards(unittest.TestCase):

    def test_evaluate_frozen_thresholds_read_only(self):
        """Test 1: Verify read-only evaluation returns expected structures without file mutations."""
        if not TEST_FILE.exists() or not ARTIFACT_PATH.exists():
            self.skipTest("Missing test predictions or frozen artifact.")

        official_csv = RESULTS_DIR / "decision_analytics" / "test_evaluation_frozen_thresholds.csv"
        hash_before_json = compute_file_sha256(ARTIFACT_PATH)
        hash_before_csv = compute_file_sha256(official_csv) if official_csv.exists() else None

        df_official, df_leakage, summary = evaluate_frozen_thresholds(
            test_filepath=TEST_FILE,
            artifact_path=ARTIFACT_PATH,
            write_outputs=False
        )

        self.assertIsInstance(df_official, pd.DataFrame)
        self.assertIsInstance(df_leakage, pd.DataFrame)
        self.assertIsInstance(summary, dict)

        self.assertEqual(len(df_official), 4)
        self.assertEqual(len(df_leakage), 12)
        self.assertEqual(len(summary), 4)

        for m_name in ["Model_B2_Macro", "Model_B4_Firth", "Model_B6_ElasticNet", "Model_B7_XGBoost"]:
            self.assertIn(m_name, summary)
            self.assertIn("optimal_f1", summary[m_name])
            self.assertIn("optimal_f2", summary[m_name])
            self.assertIn("threshold", summary[m_name]["optimal_f1"])
            self.assertIn("f1_score", summary[m_name]["optimal_f1"])
            self.assertIn("recall", summary[m_name]["optimal_f1"])

        # Assert no file modification
        self.assertEqual(compute_file_sha256(ARTIFACT_PATH), hash_before_json)
        if official_csv.exists():
            self.assertEqual(compute_file_sha256(official_csv), hash_before_csv)

    def test_freeze_threshold_selection_overwrite_protection(self):
        """Test 2: Verify FileExistsError is raised when attempting to overwrite without permission."""
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = Path(tmpdir) / "protected_thresholds.json"
            initial_content = json.dumps({"test": "immutable_baseline"}, indent=2)
            with open(temp_path, "w", encoding="utf-8") as f:
                f.write(initial_content)

            hash_before = compute_file_sha256(temp_path)

            dummy_summary = {
                "Model_B2_Macro": {
                    "optimal_f1": {"threshold": 0.08, "f1_score": 0.15, "precision": 0.1, "recall": 0.3},
                    "optimal_f2": {"threshold": 0.05, "f2_score": 0.22, "precision": 0.08, "recall": 0.4},
                    "validation_sample_N": 100,
                    "validation_events": 10
                }
            }

            # Attempt freezing without overwrite permission
            with self.assertRaises(FileExistsError):
                freeze_threshold_selection(
                    dummy_summary,
                    filepath_oof=OOF_FILE if OOF_FILE.exists() else temp_path,
                    artifact_path=temp_path,
                    overwrite=False
                )

            # Confirm contents and hash are strictly unchanged
            with open(temp_path, "r", encoding="utf-8") as f:
                content_after = f.read()
            self.assertEqual(content_after, initial_content)
            self.assertEqual(compute_file_sha256(temp_path), hash_before)

    def test_freeze_threshold_selection_explicit_overwrite(self):
        """Test 3: Verify explicit overwrite allows writing to a designated temporary destination."""
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = Path(tmpdir) / "test_freeze.json"
            temp_oof = Path(tmpdir) / "test_oof.csv"
            pd.DataFrame({"test": [1, 2]}).to_csv(temp_oof, index=False)

            # Initial write
            dummy_summary = {
                "Model_B2_Macro": {
                    "optimal_f1": {"threshold": 0.08, "f1_score": 0.15, "precision": 0.1, "recall": 0.3},
                    "optimal_f2": {"threshold": 0.05, "f2_score": 0.22, "precision": 0.08, "recall": 0.4},
                    "validation_sample_N": 100,
                    "validation_events": 10
                }
            }
            freeze_threshold_selection(dummy_summary, filepath_oof=temp_oof, artifact_path=temp_path, overwrite=False)
            self.assertTrue(temp_path.exists())

            # Explicit overwrite with updated summary
            dummy_summary["Model_B2_Macro"]["optimal_f1"]["threshold"] = 0.09
            res = freeze_threshold_selection(dummy_summary, filepath_oof=temp_oof, artifact_path=temp_path, overwrite=True)

            self.assertIn("selected_thresholds", res)
            with open(temp_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["selected_thresholds"]["Model_B2_Macro"]["frozen_threshold_f1"], 0.09)

            # Verify repository-level artifact was untouched
            self.assertTrue(ARTIFACT_PATH.exists())

    def test_evaluate_untouched_test_set_write_control(self):
        """Test 4: Verify default writes nothing, explicit flag writes only to temporary directory."""
        if not TEST_FILE.exists() or not ARTIFACT_PATH.exists():
            self.skipTest("Missing test predictions or frozen artifact.")

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_out = Path(tmpdir) / "decision_analytics"

            # Default: write_outputs=False -> no files created in temp_out
            evaluate_untouched_test_set(
                test_filepath=TEST_FILE,
                frozen_artifact_path=ARTIFACT_PATH,
                write_outputs=False,
                output_dir=temp_out
            )
            self.assertFalse((temp_out / "test_evaluation_frozen_thresholds.csv").exists())

            # Explicit: write_outputs=True -> files created in temp_out
            df_eval, df_comp = evaluate_untouched_test_set(
                test_filepath=TEST_FILE,
                frozen_artifact_path=ARTIFACT_PATH,
                write_outputs=True,
                output_dir=temp_out
            )
            p_eval = temp_out / "test_evaluation_frozen_thresholds.csv"
            p_leak = temp_out / "threshold_leakage_audit_comparison.csv"
            self.assertTrue(p_eval.exists())
            self.assertTrue(p_leak.exists())

            df_disk_eval = pd.read_csv(p_eval)
            self.assertEqual(len(df_disk_eval), len(df_eval))
            self.assertEqual(list(df_disk_eval.columns), list(df_eval.columns))

    def test_routine_threshold_wrapper_immutability(self):
        """Test 5: Verify run_threshold_optimization does not recalibrate, freeze, or mutate artifacts."""
        if not ARTIFACT_PATH.exists():
            self.skipTest("Missing frozen threshold artifact.")

        hash_before = compute_file_sha256(ARTIFACT_PATH)

        summary = run_threshold_optimization(recalibrate=False)

        self.assertIsInstance(summary, dict)
        self.assertEqual(len(summary), 4)

        for m_name in ["Model_B2_Macro", "Model_B4_Firth", "Model_B6_ElasticNet", "Model_B7_XGBoost"]:
            self.assertIn(m_name, summary)
            self.assertIn("optimal_f1", summary[m_name])
            self.assertIn("threshold", summary[m_name]["optimal_f1"])
            self.assertIn("f1_score", summary[m_name]["optimal_f1"])
            self.assertIn("recall", summary[m_name]["optimal_f1"])

        # Verify artifact hash is strictly untouched
        hash_after = compute_file_sha256(ARTIFACT_PATH)
        self.assertEqual(hash_before, hash_after)

    def test_side_effect_remediation_on_repository_files(self):
        """Test 6: Verify evaluate_untouched_test_set does not mutate repository results."""
        if not TEST_FILE.exists() or not ARTIFACT_PATH.exists():
            self.skipTest("Missing test predictions or frozen artifact.")

        official_csv = RESULTS_DIR / "decision_analytics" / "test_evaluation_frozen_thresholds.csv"
        hash_before = compute_file_sha256(official_csv) if official_csv.exists() else None

        _ = evaluate_untouched_test_set(
            test_filepath=TEST_FILE,
            frozen_artifact_path=ARTIFACT_PATH,
            write_outputs=False
        )

        if official_csv.exists():
            hash_after = compute_file_sha256(official_csv)
            self.assertEqual(hash_before, hash_after)


if __name__ == "__main__":
    unittest.main()