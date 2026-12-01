import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from config import RESULTS_DIR
from src.decision_analytics.threshold_optimizer import (
    compute_file_sha256, evaluate_frozen_thresholds, evaluate_untouched_test_set,
    find_optimal_thresholds, freeze_threshold_selection, run_threshold_optimization,
)

ARTIFACT_PATH = Path('artifacts') / 'threshold_selection.json'
OOF_FILE = RESULTS_DIR / 'machine_learning' / 'training_chronological_oof_predictions.csv'
TEST_FILE = RESULTS_DIR / 'machine_learning' / 'test_predictions_untouched.csv'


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

        self.assertEqual(compute_file_sha256(ARTIFACT_PATH), hash_before_json)
        if official_csv.exists():
            self.assertEqual(compute_file_sha256(official_csv), hash_before_csv)

    def test_freeze_threshold_selection_overwrite_protection(self):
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

            with self.assertRaises(FileExistsError):
                freeze_threshold_selection(
                    dummy_summary,
                    filepath_oof=OOF_FILE if OOF_FILE.exists() else temp_path,
                    artifact_path=temp_path,
                    overwrite=False
                )

            with open(temp_path, "r", encoding="utf-8") as f:
                content_after = f.read()
            self.assertEqual(content_after, initial_content)
            self.assertEqual(compute_file_sha256(temp_path), hash_before)

    def test_freeze_threshold_selection_explicit_overwrite(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            temp_path = Path(tmpdir) / "test_freeze.json"
            temp_oof = Path(tmpdir) / "test_oof.csv"
            pd.DataFrame({"test": [1, 2]}).to_csv(temp_oof, index=False)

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

            dummy_summary["Model_B2_Macro"]["optimal_f1"]["threshold"] = 0.09
            res = freeze_threshold_selection(dummy_summary, filepath_oof=temp_oof, artifact_path=temp_path, overwrite=True)

            self.assertIn("selected_thresholds", res)
            with open(temp_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["selected_thresholds"]["Model_B2_Macro"]["frozen_threshold_f1"], 0.09)

            self.assertTrue(ARTIFACT_PATH.exists())

    def test_evaluate_untouched_test_set_write_control(self):
        if not TEST_FILE.exists() or not ARTIFACT_PATH.exists():
            self.skipTest("Missing test predictions or frozen artifact.")

        with tempfile.TemporaryDirectory() as tmpdir:
            temp_out = Path(tmpdir) / "decision_analytics"

            evaluate_untouched_test_set(
                test_filepath=TEST_FILE,
                frozen_artifact_path=ARTIFACT_PATH,
                write_outputs=False,
                output_dir=temp_out
            )
            self.assertFalse((temp_out / "test_evaluation_frozen_thresholds.csv").exists())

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

        hash_after = compute_file_sha256(ARTIFACT_PATH)
        self.assertEqual(hash_before, hash_after)

    def test_side_effect_remediation_on_repository_files(self):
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


if __name__ == '__main__':
    unittest.main()
