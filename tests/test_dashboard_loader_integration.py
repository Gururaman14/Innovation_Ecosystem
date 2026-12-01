import unittest
import tempfile
from pathlib import Path
import pandas as pd

from src.storage.filesystem import FileSystemDataRepository
from src.decision_analytics.counterfactual_simulator import CounterfactualPolicySimulator
from dashboard.data_loader import load_cached_data


class TestDashboardDataLoaderRepositoryIntegration(unittest.TestCase):

    def setUp(self):
        load_cached_data.clear()

    def tearDown(self):
        load_cached_data.clear()

    def test_default_repository_loading(self):
        res = load_cached_data()
        self.assertIsInstance(res, tuple)
        self.assertEqual(len(res), 7)

        df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen = res

        self.assertIsNotNone(df_sectors)
        self.assertIsNotNone(df_dist)
        self.assertIsNotNone(df_dtw)
        self.assertIsNotNone(df_preds)
        self.assertIsNotNone(df_eval)
        self.assertIsNotNone(df_audit)
        self.assertIsNotNone(frozen)

        self.assertIsInstance(df_sectors, pd.DataFrame)
        self.assertIn("sector", df_sectors.columns)

        self.assertIsInstance(df_dist, pd.DataFrame)
        self.assertEqual(df_dist.shape, (18, 18))

        self.assertIsInstance(df_dtw, pd.DataFrame)
        self.assertIn("Cluster_ID", df_dtw.columns)

        self.assertIsInstance(df_preds, pd.DataFrame)
        self.assertIn("actual_entry", df_preds.columns)

        self.assertIsInstance(df_eval, pd.DataFrame)
        self.assertIn("Model", df_eval.columns)

        self.assertIsInstance(df_audit, pd.DataFrame)
        self.assertIn("Model", df_audit.columns)

        self.assertIsInstance(frozen, dict)
        self.assertIn("selected_thresholds", frozen)

    def test_repository_dependency_injection(self):
        custom_repo = FileSystemDataRepository()
        res = load_cached_data(_repository=custom_repo)
        self.assertIsInstance(res, tuple)
        self.assertEqual(len(res), 7)
        self.assertTrue(all(x is not None for x in res))

    def test_accessor_routing(self):
        calls = []

        class RecordingRepository(FileSystemDataRepository):
            def get_sector_distribution(self):
                calls.append("get_sector_distribution")
                return super().get_sector_distribution()

            def get_dtw_distance_matrix(self):
                calls.append("get_dtw_distance_matrix")
                return super().get_dtw_distance_matrix()

            def get_dtw_assignments(self):
                calls.append("get_dtw_assignments")
                return super().get_dtw_assignments()

            def get_test_predictions(self):
                calls.append("get_test_predictions")
                return super().get_test_predictions()

            def get_frozen_evaluations(self):
                calls.append("get_frozen_evaluations")
                return super().get_frozen_evaluations()

            def get_threshold_leakage_audit(self):
                calls.append("get_threshold_leakage_audit")
                return super().get_threshold_leakage_audit()

            def get_frozen_thresholds(self):
                calls.append("get_frozen_thresholds")
                return super().get_frozen_thresholds()

        rec_repo = RecordingRepository()
        res = load_cached_data(_repository=rec_repo)

        expected_calls = [
            "get_sector_distribution",
            "get_dtw_distance_matrix",
            "get_dtw_assignments",
            "get_test_predictions",
            "get_frozen_evaluations",
            "get_threshold_leakage_audit",
            "get_frozen_thresholds",
        ]
        self.assertEqual(calls, expected_calls)
        self.assertEqual(len(res), 7)

    def test_defensive_missing_file_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nonexistent.csv"
            fail_repo = FileSystemDataRepository(paths={
                "sector_distribution": p,
                "threshold_leakage_audit": p,
            })

            res = load_cached_data(_repository=fail_repo)
            self.assertEqual(len(res), 7)

            df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen = res

            self.assertIsNone(df_sectors)
            self.assertIsNone(df_audit)

            self.assertIsNotNone(df_dist)
            self.assertIsNotNone(df_dtw)
            self.assertIsNotNone(df_preds)
            self.assertIsNotNone(df_eval)
            self.assertIsNotNone(frozen)

    def test_defensive_corrupt_file_handling(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "corrupt.csv"
            p.write_text("")

            fail_repo = FileSystemDataRepository(paths={"dtw_assignments": p})
            res = load_cached_data(_repository=fail_repo)
            self.assertEqual(len(res), 7)

            df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen = res

            self.assertIsNone(df_dtw)

            self.assertIsNotNone(df_sectors)
            self.assertIsNotNone(df_dist)
            self.assertIsNotNone(df_preds)
            self.assertIsNotNone(df_eval)
            self.assertIsNotNone(df_audit)
            self.assertIsNotNone(frozen)


class TestPolicySimulatorCountryMetadataRepositoryIntegration(unittest.TestCase):

    def test_country_metadata_resolution_from_repository(self):
        repo = FileSystemDataRepository()
        df_cm = repo.get_country_metadata()
        self.assertIsInstance(df_cm, pd.DataFrame)
        self.assertIn("iso3", df_cm.columns)
        self.assertIn("country", df_cm.columns)
        self.assertIn("POL", df_cm["iso3"].tolist())
        self.assertIn("USA", df_cm["iso3"].tolist())

    def test_country_names_mapping_update_with_custom_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            p_cm = tmp_path / "custom_country_list.csv"
            pd.DataFrame({
                "iso3": ["ISL", "NZL"],
                "country": ["Iceland", "New Zealand"],
            }).to_csv(p_cm, index=False)

            custom_repo = FileSystemDataRepository(paths={"country_metadata": p_cm})
            df_cm = custom_repo.get_country_metadata()

            country_names = {"POL": "Poland", "USA": "United States"}
            if "iso3" in df_cm.columns and "country" in df_cm.columns:
                country_names.update(dict(zip(df_cm["iso3"], df_cm["country"])))

            self.assertEqual(country_names["ISL"], "Iceland")
            self.assertEqual(country_names["NZL"], "New Zealand")
            self.assertEqual(country_names["POL"], "Poland")

    def test_country_names_fallback_when_metadata_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_missing = Path(tmp) / "nonexistent_countries.csv"
            custom_repo = FileSystemDataRepository(paths={"country_metadata": p_missing})

            base_18_names = {
                "BRA": "Brazil", "CHN": "China", "CZE": "Czechia", "DEU": "Germany",
                "FRA": "France", "GBR": "United Kingdom", "IND": "India", "IRL": "Ireland",
                "ISR": "Israel", "JPN": "Japan", "KOR": "South Korea", "MEX": "Mexico",
                "MYS": "Malaysia", "NLD": "Netherlands", "POL": "Poland", "SGP": "Singapore",
                "TUR": "Türkiye", "USA": "United States",
            }
            country_names = dict(base_18_names)

            try:
                df_cm = custom_repo.get_country_metadata()
                if "iso3" in df_cm.columns and "country" in df_cm.columns:
                    country_names.update(dict(zip(df_cm["iso3"], df_cm["country"])))
            except (FileNotFoundError, ValueError):
                pass

            self.assertEqual(len(country_names), 18)
            self.assertEqual(country_names, base_18_names)

    def test_country_names_fallback_when_metadata_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_corrupt = Path(tmp) / "corrupt_countries.csv"
            p_corrupt.write_text("")

            custom_repo = FileSystemDataRepository(paths={"country_metadata": p_corrupt})

            base_18_names = {
                "BRA": "Brazil", "CHN": "China", "CZE": "Czechia", "DEU": "Germany",
                "FRA": "France", "GBR": "United Kingdom", "IND": "India", "IRL": "Ireland",
                "ISR": "Israel", "JPN": "Japan", "KOR": "South Korea", "MEX": "Mexico",
                "MYS": "Malaysia", "NLD": "Netherlands", "POL": "Poland", "SGP": "Singapore",
                "TUR": "Türkiye", "USA": "United States",
            }
            country_names = dict(base_18_names)

            try:
                df_cm = custom_repo.get_country_metadata()
                if "iso3" in df_cm.columns and "country" in df_cm.columns:
                    country_names.update(dict(zip(df_cm["iso3"], df_cm["country"])))
            except (FileNotFoundError, ValueError):
                pass

            self.assertEqual(len(country_names), 18)
            self.assertEqual(country_names, base_18_names)

    def test_simulator_engine_retains_repo_for_metadata(self):
        sim = CounterfactualPolicySimulator()
        self.assertTrue(hasattr(sim, "repo"))
        self.assertIsNotNone(sim.repo)

        df_cm = sim.repo.get_country_metadata()
        self.assertIsInstance(df_cm, pd.DataFrame)
        self.assertIn("iso3", df_cm.columns)
        self.assertIn("country", df_cm.columns)



if __name__ == '__main__':
    unittest.main()
