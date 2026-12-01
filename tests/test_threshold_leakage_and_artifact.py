import json
import unittest
from pathlib import Path
import pandas as pd

from config import RESULTS_DIR

ARTIFACT_PATH = Path('artifacts') / 'threshold_selection.json'
OOF_FILE = RESULTS_DIR / 'machine_learning' / 'training_chronological_oof_predictions.csv'
TEST_FILE = RESULTS_DIR / 'machine_learning' / 'test_predictions_untouched.csv'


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


if __name__ == '__main__':
    unittest.main()
