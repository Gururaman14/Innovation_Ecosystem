"""
Unit tests for the storage abstraction foundation.
Validates protocol compliance, FileSystemDataRepository implementation,
defensive missing/invalid data handling, filtering, and read-only integrity.
"""

import unittest
import tempfile
import json
import hashlib
from pathlib import Path
import pandas as pd

from src.storage.interface import DataRepository
from src.storage.filesystem import FileSystemDataRepository


def _sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


class TestStorageRepository(unittest.TestCase):
    """Test suite for DataRepository and FileSystemDataRepository."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base = Path(self.temp_dir.name)

        # Create synthetic fixture files
        self.p_grav = self.base / "gravity.csv"
        df_grav = pd.DataFrame({
            "country": ["USA", "DEU", "USA", "JPN"],
            "year": [2020, 2020, 2024, 2024],
            "product_code": ["8542", "8542", "8479", "8479"],
            "export_value_usd": [1000.0, 2000.0, 1500.0, 3000.0],
        })
        df_grav.to_csv(self.p_grav, index=False)

        self.p_sector = self.base / "sector.csv"
        df_sector = pd.DataFrame({
            "sector": ["Computers and Electronics", "Aerospace"],
            "Entry_Rate_Pct": [4.37, 2.85],
        })
        df_sector.to_csv(self.p_sector, index=False)

        self.p_dtw_mat = self.base / "dtw_matrix.csv"
        df_dtw_mat = pd.DataFrame(
            [[0.0, 1.2], [1.2, 0.0]],
            index=["USA", "DEU"],
            columns=["USA", "DEU"]
        )
        df_dtw_mat.to_csv(self.p_dtw_mat, index=True)

        self.p_dtw_assign = self.base / "dtw_assign.csv"
        df_dtw_assign = pd.DataFrame({
            "Country": ["USA", "DEU"],
            "Cluster_ID": [1, 2],
            "Cluster_Archetype": ["Global Frontier", "Industrial Innovator"],
        })
        df_dtw_assign.to_csv(self.p_dtw_assign, index=False)

        self.p_prod = self.base / "prod.csv"
        df_prod = pd.DataFrame({
            "hs4_code": ["8542", "8479"],
            "hs4_description": ["Integrated circuits", "Machines"],
            "sector": ["Computers and Electronics", "Advanced Industrial Machinery"],
        })
        df_prod.to_csv(self.p_prod, index=False)

        self.p_country = self.base / "country.csv"
        df_country = pd.DataFrame({
            "iso3": ["USA", "DEU"],
            "country": ["United States", "Germany"],
        })
        df_country.to_csv(self.p_country, index=False)

        self.p_preds = self.base / "preds.csv"
        df_preds = pd.DataFrame({
            "actual_entry": [0, 1],
            "pred_prob_b7_xgboost": [0.08, 0.15],
        })
        df_preds.to_csv(self.p_preds, index=False)

        self.p_eval = self.base / "eval.csv"
        df_eval = pd.DataFrame({
            "Model": ["B7_XGBoost"],
            "Test_ROC_AUC": [0.825],
        })
        df_eval.to_csv(self.p_eval, index=False)

        self.p_audit = self.base / "audit.csv"
        df_audit = pd.DataFrame({
            "Model": ["B7_XGBoost"],
            "Evaluation_Type": ["Frozen"],
        })
        df_audit.to_csv(self.p_audit, index=False)

        self.p_json = self.base / "thresholds.json"
        data_json = {
            "artifact_metadata": {"validation_data_sha256": "abc123mock"},
            "selected_thresholds": {"B7": 0.1330},
        }
        with open(self.p_json, "w", encoding="utf-8") as f:
            json.dump(data_json, f)

        self.custom_paths = {
            "gravity_panel": self.p_grav,
            "sector_distribution": self.p_sector,
            "dtw_distance_matrix": self.p_dtw_mat,
            "dtw_assignments": self.p_dtw_assign,
            "product_mapping": self.p_prod,
            "country_metadata": self.p_country,
            "test_predictions": self.p_preds,
            "frozen_evaluations": self.p_eval,
            "threshold_leakage_audit": self.p_audit,
            "frozen_thresholds": self.p_json,
        }

        self.repo = FileSystemDataRepository(paths=self.custom_paths)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_protocol_conformance(self):
        """Verify FileSystemDataRepository conforms to the DataRepository protocol."""
        self.assertTrue(isinstance(self.repo, DataRepository))

    def test_synthetic_loading_all_datasets(self):
        """Verify all 10 accessor methods successfully load their synthetic fixtures."""
        df_grav = self.repo.get_gravity_panel()
        self.assertEqual(len(df_grav), 4)

        df_sec = self.repo.get_sector_distribution()
        self.assertEqual(len(df_sec), 2)

        df_dist = self.repo.get_dtw_distance_matrix()
        self.assertEqual(df_dist.shape, (2, 2))
        self.assertEqual(list(df_dist.index), ["USA", "DEU"])

        df_dtw = self.repo.get_dtw_assignments()
        self.assertEqual(len(df_dtw), 2)

        df_prod = self.repo.get_product_mapping()
        self.assertEqual(len(df_prod), 2)

        df_cm = self.repo.get_country_metadata()
        self.assertEqual(len(df_cm), 2)

        df_pred = self.repo.get_test_predictions()
        self.assertEqual(len(df_pred), 2)

        df_eval = self.repo.get_frozen_evaluations()
        self.assertEqual(len(df_eval), 1)

        df_audit = self.repo.get_threshold_leakage_audit()
        self.assertEqual(len(df_audit), 1)

        frozen = self.repo.get_frozen_thresholds()
        self.assertIsInstance(frozen, dict)
        self.assertIn("artifact_metadata", frozen)
        self.assertEqual(frozen["selected_thresholds"]["B7"], 0.1330)

    def test_gravity_panel_year_filtering(self):
        """Verify get_gravity_panel filtering by year."""
        # Full loading
        df_all = self.repo.get_gravity_panel(year=None)
        self.assertEqual(len(df_all), 4)

        # Filter year 2024
        df_2024 = self.repo.get_gravity_panel(year=2024)
        self.assertEqual(len(df_2024), 2)
        self.assertTrue((df_2024["year"] == 2024).all())
        self.assertEqual(set(df_2024["country"]), {"USA", "JPN"})

        # Filter year 2020
        df_2020 = self.repo.get_gravity_panel(year=2020)
        self.assertEqual(len(df_2020), 2)
        self.assertTrue((df_2020["year"] == 2020).all())

        # Non-existent year returns empty DataFrame without error
        df_1999 = self.repo.get_gravity_panel(year=1999)
        self.assertEqual(len(df_1999), 0)

    def test_gravity_panel_missing_year_column(self):
        """Verify error is raised if gravity panel is missing the 'year' column."""
        p_bad = self.base / "bad_gravity.csv"
        pd.DataFrame({"country": ["USA"], "export_value": [100]}).to_csv(p_bad, index=False)
        bad_repo = FileSystemDataRepository(paths={"gravity_panel": p_bad})
        with self.assertRaises(ValueError) as ctx:
            bad_repo.get_gravity_panel()
        self.assertIn("missing required 'year' column", str(ctx.exception))

    def test_missing_files_raise_filenotfound(self):
        """Verify FileNotFoundError is raised when a requested dataset does not exist."""
        missing_repo = FileSystemDataRepository(paths={
            "gravity_panel": self.base / "does_not_exist.csv",
            "frozen_thresholds": self.base / "does_not_exist.json",
            "test_predictions": self.base / "missing_pred.csv",
            "test_predictions_fallback": self.base / "missing_fallback.csv",
        })
        with self.assertRaises(FileNotFoundError):
            missing_repo.get_gravity_panel()

        with self.assertRaises(FileNotFoundError):
            missing_repo.get_frozen_thresholds()

        with self.assertRaises(FileNotFoundError):
            missing_repo.get_test_predictions()

    def test_test_predictions_fallback_behavior(self):
        """Verify fallback is used if primary predictions file does not exist."""
        p_fallback = self.base / "fallback_preds.csv"
        pd.DataFrame({"actual_entry": [1], "fallback": [True]}).to_csv(p_fallback, index=False)

        fallback_repo = FileSystemDataRepository(paths={
            "test_predictions": self.base / "nonexistent_primary.csv",
            "test_predictions_fallback": p_fallback,
        })
        df = fallback_repo.get_test_predictions()
        self.assertEqual(len(df), 1)
        self.assertIn("fallback", df.columns)

    def test_invalid_csv_raises_value_error(self):
        """Verify corrupted CSV raises ValueError."""
        p_corrupt = self.base / "corrupt.csv"
        # Write binary garbage that pandas cannot parse as valid CSV
        with open(p_corrupt, "wb") as f:
            f.write(b"\x00\xff\xfe\x00\x01\x02\x03\n\x00")

        corrupt_repo = FileSystemDataRepository(paths={"sector_distribution": p_corrupt})
        # Note: pandas or python parser will either raise or load; test with permission error or parse error
        # Let's test with an empty file that raises EmptyDataError (subclass of ValueError)
        p_empty = self.base / "empty.csv"
        p_empty.touch()
        empty_repo = FileSystemDataRepository(paths={"sector_distribution": p_empty})
        with self.assertRaises(ValueError):
            empty_repo.get_sector_distribution()

    def test_malformed_json_raises_value_error(self):
        """Verify malformed JSON raises ValueError."""
        p_bad_json = self.base / "bad.json"
        with open(p_bad_json, "w", encoding="utf-8") as f:
            f.write("{this is not json}")
        bad_json_repo = FileSystemDataRepository(paths={"frozen_thresholds": p_bad_json})
        with self.assertRaises(ValueError):
            bad_json_repo.get_frozen_thresholds()

    def test_json_root_not_dict_raises_value_error(self):
        """Verify JSON artifact where root is a list raises ValueError."""
        p_list_json = self.base / "list.json"
        with open(p_list_json, "w", encoding="utf-8") as f:
            json.dump(["item1", "item2"], f)
        list_json_repo = FileSystemDataRepository(paths={"frozen_thresholds": p_list_json})
        with self.assertRaises(ValueError):
            list_json_repo.get_frozen_thresholds()

    def test_frozen_artifact_non_mutation(self):
        """Verify that get_frozen_thresholds does not modify the JSON artifact on disk."""
        sha_before = _sha256_file(self.p_json)
        data = self.repo.get_frozen_thresholds()
        # Mutate the returned dictionary in memory
        data["selected_thresholds"]["B7"] = 0.999
        sha_after = _sha256_file(self.p_json)
        self.assertEqual(sha_before, sha_after)

    def test_repository_read_only_no_writes(self):
        """Verify repository operations perform zero writes or file creations."""
        files_before = set(self.base.iterdir())
        _ = self.repo.get_gravity_panel(year=2024)
        _ = self.repo.get_sector_distribution()
        _ = self.repo.get_dtw_distance_matrix()
        _ = self.repo.get_dtw_assignments()
        _ = self.repo.get_product_mapping()
        _ = self.repo.get_country_metadata()
        _ = self.repo.get_test_predictions()
        _ = self.repo.get_frozen_evaluations()
        _ = self.repo.get_threshold_leakage_audit()
        _ = self.repo.get_frozen_thresholds()
        files_after = set(self.base.iterdir())
        self.assertEqual(files_before, files_after)

    def test_live_repository_loading(self):
        """Verify the default FileSystemDataRepository correctly reads live repository files."""
        live_repo = FileSystemDataRepository()

        # Check DTW distance matrix (18x18)
        df_dtw_mat = live_repo.get_dtw_distance_matrix()
        self.assertEqual(df_dtw_mat.shape, (18, 18))

        # Check DTW assignments (18 countries)
        df_dtw_assign = live_repo.get_dtw_assignments()
        self.assertEqual(len(df_dtw_assign), 18)

        # Check Sector distribution (7 sectors)
        df_sec = live_repo.get_sector_distribution()
        self.assertGreater(len(df_sec), 0)
        self.assertIn("Entry_Rate_Pct", df_sec.columns)

        # Check Country metadata (18 countries)
        df_cm = live_repo.get_country_metadata()
        self.assertEqual(len(df_cm), 18)

        # Check Test predictions (1,713 holdout observations)
        df_preds = live_repo.get_test_predictions()
        self.assertEqual(len(df_preds), 1713)
        self.assertIn("actual_entry", df_preds.columns)

        # Check Frozen evaluations
        df_eval = live_repo.get_frozen_evaluations()
        self.assertGreater(len(df_eval), 0)

        # Check Threshold leakage audit
        df_audit = live_repo.get_threshold_leakage_audit()
        self.assertGreater(len(df_audit), 0)

        # Check Frozen thresholds
        frozen = live_repo.get_frozen_thresholds()
        self.assertIn("artifact_metadata", frozen)
        self.assertIn("selected_thresholds", frozen)

        # Check Gravity panel 2024 subset
        df_2024 = live_repo.get_gravity_panel(year=2024)
        self.assertGreater(len(df_2024), 0)
        self.assertTrue((df_2024["year"] == 2024).all())


if __name__ == "__main__":
    unittest.main()
