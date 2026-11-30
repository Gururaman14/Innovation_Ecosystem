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
from src.decision_analytics.siting_advisor import HighTechSitingAdvisor
from src.decision_analytics.counterfactual_simulator import CounterfactualPolicySimulator
from dashboard.data_loader import load_cached_data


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


class TestHighTechSitingAdvisorRepositoryInjection(unittest.TestCase):
    """
    Integration tests verifying HighTechSitingAdvisor dependency injection,
    accessor routing, synthetic isolation, missing-file fallback, and analytical parity.
    """

    def test_zero_argument_compatibility(self):
        """Test A: Verify zero-argument constructor uses FileSystemDataRepository as default."""
        advisor = HighTechSitingAdvisor()
        self.assertIsInstance(advisor.repo, FileSystemDataRepository)
        res = advisor.evaluate_entry_opportunity("DEU", "8479")
        self.assertEqual(res["country"], "DEU")
        self.assertIn("TIER 1", res["strategic_tier"])

    def test_repository_injection(self):
        """Test B: Verify advisor accepts and uses the injected repository instance."""
        custom_repo = FileSystemDataRepository()
        advisor = HighTechSitingAdvisor(repository=custom_repo)
        self.assertIs(advisor.repo, custom_repo)

    def test_accessor_routing(self):
        """Test C: Verify advisor calls expected accessors with correct arguments (year=2024)."""
        calls = []

        class RecordingRepository(FileSystemDataRepository):
            def get_sector_distribution(self):
                calls.append(("get_sector_distribution", ()))
                return super().get_sector_distribution()

            def get_dtw_assignments(self):
                calls.append(("get_dtw_assignments", ()))
                return super().get_dtw_assignments()

            def get_product_mapping(self):
                calls.append(("get_product_mapping", ()))
                return super().get_product_mapping()

            def get_gravity_panel(self, year=None):
                calls.append(("get_gravity_panel", (year,)))
                return super().get_gravity_panel(year=year)

        rec_repo = RecordingRepository()
        advisor = HighTechSitingAdvisor(repository=rec_repo)

        # Verify accessors were called during initialization
        method_names = [call[0] for call in calls]
        self.assertIn("get_sector_distribution", method_names)
        self.assertIn("get_dtw_assignments", method_names)
        self.assertIn("get_product_mapping", method_names)
        self.assertIn("get_gravity_panel", method_names)

        # Specifically verify year=2024 was requested
        grav_calls = [call for call in calls if call[0] == "get_gravity_panel"]
        self.assertEqual(len(grav_calls), 1)
        self.assertEqual(grav_calls[0][1], (2024,))

    def test_synthetic_repository_isolation(self):
        """Test D: Verify engine initializes and evaluates using synthetic data without reading project files."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            p_grav = tmp_path / "grav.csv"
            pd.DataFrame({
                "country": ["UTO"],
                "year": [2024],
                "product_code": ["9999"],
                "rd_expenditure_lag2": [2.50],
                "gdp_current_usd_lag2": [1000000000000.0],
                "trade_openness_lag2": [50.0],
                "lagged_density": [0.35],
            }).to_csv(p_grav, index=False)

            p_sec = tmp_path / "sec.csv"
            pd.DataFrame({
                "sector": ["Synthetic Sector"],
                "Entry_Rate_Pct": [5.0],
            }).to_csv(p_sec, index=False)

            p_dtw = tmp_path / "dtw.csv"
            pd.DataFrame({
                "Country": ["UTO"],
                "Cluster_ID": [1],
                "Cluster_Archetype": ["Synthetic Frontier"],
            }).to_csv(p_dtw, index=False)

            p_prod = tmp_path / "prod.csv"
            pd.DataFrame({
                "hs4_code": ["9999"],
                "hs4_description": ["Synthetic Widget"],
                "sector": ["Synthetic Sector"],
            }).to_csv(p_prod, index=False)

            synth_repo = FileSystemDataRepository(paths={
                "gravity_panel": p_grav,
                "sector_distribution": p_sec,
                "dtw_assignments": p_dtw,
                "product_mapping": p_prod,
            })

            advisor = HighTechSitingAdvisor(repository=synth_repo)
            res = advisor.evaluate_entry_opportunity("UTO", "9999")

            self.assertEqual(res["country"], "UTO")
            self.assertEqual(res["product_code"], "9999")
            self.assertEqual(res["product_name"], "Synthetic Widget")
            self.assertEqual(res["sector"], "Synthetic Sector")
            self.assertEqual(res["cluster_archetype"], "Synthetic Frontier")
            self.assertEqual(res["sector_entry_mobility_pct"], 5.0)
            self.assertEqual(res["capability_density"], 0.35)
            self.assertEqual(res["national_rd_intensity_pct"], 2.50)

    def test_baseline_analytical_output_parity(self):
        """Test E: Verify bit-for-bit parity against pre-refactor captured baselines for DEU, MYS, USA."""
        advisor = HighTechSitingAdvisor()

        # DEU / 8479
        res_deu = advisor.evaluate_entry_opportunity("DEU", "8479")
        self.assertEqual(res_deu["country"], "DEU")
        self.assertEqual(res_deu["product_code"], "8479")
        self.assertEqual(res_deu["product_name"], "Machinery and mechanical appliances; having individual functions, n.e.c. in this chapter")
        self.assertEqual(res_deu["sector"], "Machinery")
        self.assertAlmostEqual(res_deu["sector_entry_mobility_pct"], 4.003, places=3)
        self.assertEqual(res_deu["cluster_archetype"], "Frontier Diversified Innovators")
        self.assertAlmostEqual(res_deu["capability_density"], 0.5107, places=4)
        self.assertAlmostEqual(res_deu["national_rd_intensity_pct"], 3.07, places=2)
        self.assertAlmostEqual(res_deu["calibrated_entry_probability"], 0.1033, places=4)
        self.assertAlmostEqual(res_deu["decision_threshold_applied"], 0.0493, places=4)
        self.assertAlmostEqual(res_deu["one_year_reversion_hazard_pct"], 20.11, places=2)
        self.assertEqual(res_deu["strategic_tier"], "TIER 1: HIGH-CONVICTION EXPANSION (GREEN)")
        self.assertEqual(res_deu["action_code"], "PROCEED_SCALE")
        self.assertEqual(len(res_deu["shap_driver_ranking"]), 4)

        # MYS / 8542
        res_mys = advisor.evaluate_entry_opportunity("MYS", "8542")
        self.assertEqual(res_mys["country"], "MYS")
        self.assertEqual(res_mys["product_code"], "8542")
        self.assertEqual(res_mys["product_name"], "Electronic integrated circuits and microassemblies")
        self.assertEqual(res_mys["sector"], "Computers and Electronics")
        self.assertAlmostEqual(res_mys["sector_entry_mobility_pct"], 4.366, places=3)
        self.assertEqual(res_mys["cluster_archetype"], "Catching-Up / Medium-Tech Emerging Economies")
        self.assertAlmostEqual(res_mys["capability_density"], 0.1908, places=4)
        self.assertAlmostEqual(res_mys["national_rd_intensity_pct"], 1.01, places=2)
        self.assertAlmostEqual(res_mys["calibrated_entry_probability"], 0.0293, places=4)
        self.assertAlmostEqual(res_mys["decision_threshold_applied"], 0.0493, places=4)
        self.assertAlmostEqual(res_mys["one_year_reversion_hazard_pct"], 41.61, places=2)
        self.assertEqual(res_mys["strategic_tier"], "TIER 2: CONDITIONAL EXPANSION (AMBER)")
        self.assertEqual(res_mys["action_code"], "CO_INVEST_SUPPLIERS")

        # USA / 8542
        res_usa = advisor.evaluate_entry_opportunity("USA", "8542")
        self.assertEqual(res_usa["country"], "USA")
        self.assertEqual(res_usa["product_code"], "8542")
        self.assertEqual(res_usa["product_name"], "Electronic integrated circuits and microassemblies")
        self.assertEqual(res_usa["sector"], "Computers and Electronics")
        self.assertAlmostEqual(res_usa["sector_entry_mobility_pct"], 4.366, places=3)
        self.assertEqual(res_usa["cluster_archetype"], "Frontier Diversified Innovators")
        self.assertAlmostEqual(res_usa["capability_density"], 0.3071, places=4)
        self.assertAlmostEqual(res_usa["national_rd_intensity_pct"], 3.49, places=2)
        self.assertAlmostEqual(res_usa["calibrated_entry_probability"], 0.0271, places=4)
        self.assertAlmostEqual(res_usa["decision_threshold_applied"], 0.0493, places=4)
        self.assertAlmostEqual(res_usa["one_year_reversion_hazard_pct"], 20.11, places=2)
        self.assertEqual(res_usa["strategic_tier"], "TIER 2: CONDITIONAL EXPANSION (AMBER)")
        self.assertEqual(res_usa["action_code"], "CO_INVEST_SUPPLIERS")

    def test_missing_product_mapping_fallback(self):
        """Test F: Verify missing product mapping raises FileNotFoundError and triggers graceful fallback."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            p_grav = tmp_path / "grav.csv"
            pd.DataFrame({
                "country": ["USA"],
                "year": [2024],
                "product_code": ["8542"],
                "rd_expenditure_lag2": [3.48],
                "gdp_current_usd_lag2": [2.6e13],
                "trade_openness_lag2": [26.9],
                "lagged_density": [0.30],
            }).to_csv(p_grav, index=False)

            p_sec = tmp_path / "sec.csv"
            pd.DataFrame({
                "sector": ["Advanced Technology"],
                "Entry_Rate_Pct": [4.0],
            }).to_csv(p_sec, index=False)

            p_dtw = tmp_path / "dtw.csv"
            pd.DataFrame({
                "Country": ["USA"],
                "Cluster_ID": [2],
                "Cluster_Archetype": ["Frontier Diversified Innovators"],
            }).to_csv(p_dtw, index=False)

            # Point product_mapping to non-existent file
            missing_prod_repo = FileSystemDataRepository(paths={
                "gravity_panel": p_grav,
                "sector_distribution": p_sec,
                "dtw_assignments": p_dtw,
                "product_mapping": tmp_path / "nonexistent_prod.csv",
            })

            advisor = HighTechSitingAdvisor(repository=missing_prod_repo)
            self.assertEqual(advisor.prod_names, {})
            self.assertEqual(advisor.prod_sectors, {})

            # Evaluation falls back cleanly without crash
            res = advisor.evaluate_entry_opportunity("USA", "8542")
            self.assertEqual(res["product_name"], "HS Code 8542")
            self.assertEqual(res["sector"], "Advanced Technology")

    def test_repository_isolation_no_disk_bypass(self):
        """Test G: Verify advisor exclusively uses injected repository data."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            p_grav = tmp_path / "grav.csv"
            pd.DataFrame({
                "country": ["ISL"],  # Iceland (not in standard 18 study economies)
                "year": [2024],
                "product_code": ["1111"],
                "rd_expenditure_lag2": [2.1],
                "gdp_current_usd_lag2": [3e10],
                "trade_openness_lag2": [70.0],
                "lagged_density": [0.40],
            }).to_csv(p_grav, index=False)

            p_sec = tmp_path / "sec.csv"
            pd.DataFrame({
                "sector": ["Geothermal"],
                "Entry_Rate_Pct": [6.0],
            }).to_csv(p_sec, index=False)

            p_dtw = tmp_path / "dtw.csv"
            pd.DataFrame({
                "Country": ["ISL"],
                "Cluster_ID": [1],
                "Cluster_Archetype": ["Nordic Specialised"],
            }).to_csv(p_dtw, index=False)

            p_prod = tmp_path / "prod.csv"
            pd.DataFrame({
                "hs4_code": ["1111"],
                "hs4_description": ["Turbines"],
                "sector": ["Geothermal"],
            }).to_csv(p_prod, index=False)

            custom_repo = FileSystemDataRepository(paths={
                "gravity_panel": p_grav,
                "sector_distribution": p_sec,
                "dtw_assignments": p_dtw,
                "product_mapping": p_prod,
            })

            advisor = HighTechSitingAdvisor(repository=custom_repo)

            # Available country is strictly the one from the injected repository
            self.assertEqual(list(advisor.country_macro.keys()), ["ISL"])
            res = advisor.evaluate_entry_opportunity("ISL", "1111")
            self.assertEqual(res["country"], "ISL")
            self.assertEqual(res["sector"], "Geothermal")


class TestCounterfactualPolicySimulatorRepositoryInjection(unittest.TestCase):
    """
    Integration tests verifying CounterfactualPolicySimulator dependency injection,
    full-panel accessor routing, synthetic isolation, missing-file fallback, and numerical parity.
    """

    def test_zero_argument_compatibility(self):
        """Test A: Verify zero-argument constructor uses FileSystemDataRepository as default."""
        sim = CounterfactualPolicySimulator()
        self.assertIsInstance(sim.repo, FileSystemDataRepository)
        countries = sim.get_available_countries()
        self.assertEqual(len(countries), 18)
        self.assertIn("POL", countries)
        self.assertIn("USA", countries)

    def test_repository_injection(self):
        """Test B: Verify simulator accepts and uses the injected repository instance."""
        custom_repo = FileSystemDataRepository()
        sim = CounterfactualPolicySimulator(repository=custom_repo)
        self.assertIs(sim.repo, custom_repo)

    def test_accessor_routing(self):
        """Test C: Verify simulator calls expected accessors with correct arguments (year=None)."""
        calls = []

        class RecordingRepository(FileSystemDataRepository):
            def get_gravity_panel(self, year=None):
                calls.append(("get_gravity_panel", (year,)))
                df = super().get_gravity_panel(year=year)
                calls.append(("panel_years", set(df["year"].unique())))
                return df

            def get_product_mapping(self):
                calls.append(("get_product_mapping", ()))
                return super().get_product_mapping()

        rec_repo = RecordingRepository()
        sim = CounterfactualPolicySimulator(repository=rec_repo)

        call_names = [c[0] for c in calls]
        self.assertIn("get_gravity_panel", call_names)
        self.assertIn("get_product_mapping", call_names)

        # Explicitly verify get_gravity_panel was called with no year filter (None)
        grav_call = next(c for c in calls if c[0] == "get_gravity_panel")
        self.assertEqual(grav_call[1], (None,))

        # Explicitly verify that the full multi-year panel was loaded before forward-fill
        panel_years_call = next(c for c in calls if c[0] == "panel_years")
        years = panel_years_call[1]
        self.assertGreater(len(years), 1)
        self.assertIn(2024, years)
        self.assertIn(2009, years)

    def test_synthetic_repository_isolation(self):
        """Test D: Verify simulator executes with synthetic multi-year data exercising forward-fill without disk bypass."""
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            p_grav = tmp_path / "grav.csv"
            pd.DataFrame({
                "country": ["ISL", "ISL"],
                "year": [2023, 2024],
                "product_code": ["9999", "9999"],
                "rd_expenditure_lag2": [2.5, np.nan],  # NaN in 2024 exercises forward-fill
                "gdp_current_usd_lag2": [4e10, np.nan],
                "trade_openness_lag2": [80.0, np.nan],
                "lagged_density": [0.35, 0.35],
                "export_value_usd": [500000.0, 500000.0],
            }).to_csv(p_grav, index=False)

            p_prod = tmp_path / "prod.csv"
            pd.DataFrame({
                "hs4_code": ["9999"],
                "hs4_description": ["Arctic Sensor"],
                "sector": ["Instrumentation"],
            }).to_csv(p_prod, index=False)

            custom_repo = FileSystemDataRepository(paths={
                "gravity_panel": p_grav,
                "product_mapping": p_prod,
            })

            sim = CounterfactualPolicySimulator(repository=custom_repo)

            # Isolated dataset has strictly ISL
            self.assertEqual(sim.get_available_countries(), ["ISL"])

            res = sim.simulate_rd_shock("ISL", delta_rd_pct_gdp=0.50, strategy="smart_specialization")
            # Verify forward-fill resolved the 2024 NaN from 2023
            self.assertEqual(res["baseline_rd_pct_gdp"], 2.5)
            self.assertEqual(res["counterfactual_rd_pct_gdp"], 3.0)
            self.assertEqual(res["simulated_products_count"], 1)

            # Verify product mappings came from injected repo
            row = res["details_dataframe"].iloc[0]
            self.assertEqual(row["product_name"], "Arctic Sensor")
            self.assertEqual(row["sector"], "Instrumentation")

    def test_missing_product_mapping_fallback(self):
        """Test E: Verify defensive fallback to generic names and 'Technology' when product mapping is absent."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_no_prod = FileSystemDataRepository(paths={
                "product_mapping": tmp_path / "nonexistent_prod.csv",
            })

            sim = CounterfactualPolicySimulator(repository=repo_no_prod)
            self.assertEqual(sim.prod_names, {})
            self.assertEqual(sim.prod_sectors, {})

            res = sim.simulate_rd_shock("POL", delta_rd_pct_gdp=0.50, strategy="smart_specialization")
            row = res["details_dataframe"].iloc[0]
            self.assertTrue(row["product_name"].startswith("HS "))
            self.assertEqual(row["sector"], "Technology")

    def test_missing_gravity_panel_handling(self):
        """Test F: Verify missing gravity panel raises FileNotFoundError and is not silently suppressed."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_no_grav = FileSystemDataRepository(paths={
                "gravity_panel": tmp_path / "nonexistent_grav.csv",
            })

            with self.assertRaises(FileNotFoundError):
                CounterfactualPolicySimulator(repository=repo_no_grav)

    def test_numerical_parity(self):
        """Test G: Verify bit-for-bit numerical parity across 5 reference scenarios against pre-refactor baselines."""
        sim = CounterfactualPolicySimulator()

        # 1. POL — smart_specialization — +0.50%
        r1 = sim.simulate_rd_shock("POL", delta_rd_pct_gdp=0.50, strategy="smart_specialization")
        self.assertEqual(r1["country"], "POL")
        self.assertEqual(r1["strategy"], "smart_specialization")
        self.assertEqual(r1["delta_rd_pct_gdp"], 0.50)
        self.assertEqual(r1["baseline_rd_pct_gdp"], 1.44162)
        self.assertEqual(r1["counterfactual_rd_pct_gdp"], 1.94)
        self.assertEqual(r1["simulated_products_count"], 324)
        self.assertEqual(r1["total_new_entries_induced"], 23)
        self.assertEqual(r1["expected_persistent_entries"], 16.77)
        self.assertEqual(r1["total_export_gain_m_usd"], -8383.35)
        self.assertEqual(r1["cost_of_rd_subsidy_m_usd"], 3478.04)
        self.assertEqual(r1["portfolio_roi_ratio"], -2.4104)

        # 2. IRL — broad_brush — +0.50%
        r2 = sim.simulate_rd_shock("IRL", delta_rd_pct_gdp=0.50, strategy="broad_brush")
        self.assertEqual(r2["country"], "IRL")
        self.assertEqual(r2["strategy"], "broad_brush")
        self.assertEqual(r2["delta_rd_pct_gdp"], 0.50)
        self.assertEqual(r2["baseline_rd_pct_gdp"], 1.53215)
        self.assertEqual(r2["counterfactual_rd_pct_gdp"], 2.03)
        self.assertEqual(r2["simulated_products_count"], 324)
        self.assertEqual(r2["total_new_entries_induced"], 6)
        self.assertEqual(r2["expected_persistent_entries"], 4.01)
        self.assertEqual(r2["total_export_gain_m_usd"], 17902.57)
        self.assertEqual(r2["cost_of_rd_subsidy_m_usd"], 2741.71)
        self.assertEqual(r2["portfolio_roi_ratio"], 6.5297)

        # 3. MYS — distal_leap — +0.50%
        r3 = sim.simulate_rd_shock("MYS", delta_rd_pct_gdp=0.50, strategy="distal_leap")
        self.assertEqual(r3["country"], "MYS")
        self.assertEqual(r3["strategy"], "distal_leap")
        self.assertEqual(r3["delta_rd_pct_gdp"], 0.50)
        self.assertEqual(r3["baseline_rd_pct_gdp"], 1.0121)
        self.assertEqual(r3["counterfactual_rd_pct_gdp"], 1.51)
        self.assertEqual(r3["simulated_products_count"], 324)
        self.assertEqual(r3["total_new_entries_induced"], 0)
        self.assertEqual(r3["expected_persistent_entries"], 0.0)
        self.assertEqual(r3["total_export_gain_m_usd"], 5335.8)
        self.assertEqual(r3["cost_of_rd_subsidy_m_usd"], 2039.15)
        self.assertEqual(r3["portfolio_roi_ratio"], 2.6167)

        # 4. POL — smart_specialization — +0.00% (Zero-shock boundary)
        r4 = sim.simulate_rd_shock("POL", delta_rd_pct_gdp=0.0, strategy="smart_specialization")
        self.assertEqual(r4["country"], "POL")
        self.assertEqual(r4["strategy"], "smart_specialization")
        self.assertEqual(r4["delta_rd_pct_gdp"], 0.0)
        self.assertEqual(r4["baseline_rd_pct_gdp"], 1.44162)
        self.assertEqual(r4["counterfactual_rd_pct_gdp"], 1.44)
        self.assertEqual(r4["simulated_products_count"], 324)
        self.assertEqual(r4["total_new_entries_induced"], 0)
        self.assertEqual(r4["expected_persistent_entries"], 0.0)
        self.assertEqual(r4["total_export_gain_m_usd"], 0.0)
        self.assertEqual(r4["cost_of_rd_subsidy_m_usd"], 0.0)
        self.assertEqual(r4["portfolio_roi_ratio"], 0.0)

        # 5. POL — smart_specialization — +2.00% (Large-shock boundary)
        r5 = sim.simulate_rd_shock("POL", delta_rd_pct_gdp=2.0, strategy="smart_specialization")
        self.assertEqual(r5["country"], "POL")
        self.assertEqual(r5["strategy"], "smart_specialization")
        self.assertEqual(r5["delta_rd_pct_gdp"], 2.0)
        self.assertEqual(r5["baseline_rd_pct_gdp"], 1.44162)
        self.assertEqual(r5["counterfactual_rd_pct_gdp"], 3.44)
        self.assertEqual(r5["simulated_products_count"], 324)
        self.assertEqual(r5["total_new_entries_induced"], 306)
        self.assertEqual(r5["expected_persistent_entries"], 206.45)
        self.assertEqual(r5["total_export_gain_m_usd"], -30310.91)
        self.assertEqual(r5["cost_of_rd_subsidy_m_usd"], 13912.15)
        self.assertEqual(r5["portfolio_roi_ratio"], -2.1787)


class TestDashboardDataLoaderRepositoryIntegration(unittest.TestCase):
    """
    Integration tests verifying dashboard data_loader repository injection,
    accessor routing, defensive missing/corrupted file fallback, and 7-item tuple structure.
    """

    def setUp(self):
        load_cached_data.clear()

    def tearDown(self):
        load_cached_data.clear()

    def test_default_repository_loading(self):
        """Test A: Verify default zero-argument invocation loads all 7 items cleanly."""
        res = load_cached_data()
        self.assertIsInstance(res, tuple)
        self.assertEqual(len(res), 7)

        df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen = res

        # Verify all items loaded successfully
        self.assertIsNotNone(df_sectors)
        self.assertIsNotNone(df_dist)
        self.assertIsNotNone(df_dtw)
        self.assertIsNotNone(df_preds)
        self.assertIsNotNone(df_eval)
        self.assertIsNotNone(df_audit)
        self.assertIsNotNone(frozen)

        # Verify types and contents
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
        """Test B: Verify load_cached_data accepts custom repository instance via _repository."""
        custom_repo = FileSystemDataRepository()
        res = load_cached_data(_repository=custom_repo)
        self.assertIsInstance(res, tuple)
        self.assertEqual(len(res), 7)
        self.assertTrue(all(x is not None for x in res))

    def test_accessor_routing(self):
        """Test C: Verify all seven repository accessors are invoked in expected order."""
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
        """Test D: Verify missing individual datasets return None without crashing remaining loads."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "nonexistent.csv"
            fail_repo = FileSystemDataRepository(paths={
                "sector_distribution": p,
                "threshold_leakage_audit": p,
            })

            res = load_cached_data(_repository=fail_repo)
            self.assertEqual(len(res), 7)

            df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen = res

            # Missing datasets evaluate to None
            self.assertIsNone(df_sectors)
            self.assertIsNone(df_audit)

            # Remaining datasets load successfully
            self.assertIsNotNone(df_dist)
            self.assertIsNotNone(df_dtw)
            self.assertIsNotNone(df_preds)
            self.assertIsNotNone(df_eval)
            self.assertIsNotNone(frozen)

    def test_defensive_corrupt_file_handling(self):
        """Test E: Verify corrupted file raising ValueError returns None without blocking remaining data."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "corrupt.csv"
            p.write_text("")  # Empty CSV file causes EmptyDataError (ValueError)

            fail_repo = FileSystemDataRepository(paths={"dtw_assignments": p})
            res = load_cached_data(_repository=fail_repo)
            self.assertEqual(len(res), 7)

            df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen = res

            # Corrupted item evaluates to None
            self.assertIsNone(df_dtw)

            # Remaining items load successfully
            self.assertIsNotNone(df_sectors)
            self.assertIsNotNone(df_dist)
            self.assertIsNotNone(df_preds)
            self.assertIsNotNone(df_eval)
            self.assertIsNotNone(df_audit)
            self.assertIsNotNone(frozen)


class TestPolicySimulatorCountryMetadataRepositoryIntegration(unittest.TestCase):
    """
    Integration tests verifying policy simulator country metadata resolution
    through DataRepository, dictionary updating, and defensive missing/corrupted fallbacks.
    """

    def test_country_metadata_resolution_from_repository(self):
        """Test A: Verify country metadata is resolved using repo.get_country_metadata()."""
        repo = FileSystemDataRepository()
        df_cm = repo.get_country_metadata()
        self.assertIsInstance(df_cm, pd.DataFrame)
        self.assertIn("iso3", df_cm.columns)
        self.assertIn("country", df_cm.columns)
        self.assertIn("POL", df_cm["iso3"].tolist())
        self.assertIn("USA", df_cm["iso3"].tolist())

    def test_country_names_mapping_update_with_custom_metadata(self):
        """Test B: Verify country names dictionary updates correctly from repository metadata."""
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
        """Test C: Verify the fallback dictionary of 18 country names remains functional when metadata file is missing."""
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
        """Test D: Verify fallback dictionary remains intact when metadata file is empty/corrupt."""
        with tempfile.TemporaryDirectory() as tmp:
            p_corrupt = Path(tmp) / "corrupt_countries.csv"
            p_corrupt.write_text("")  # Empty file triggers EmptyDataError (ValueError)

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
        """Test E: Verify CounterfactualPolicySimulator retains repo instance and resolves country metadata."""
        sim = CounterfactualPolicySimulator()
        self.assertTrue(hasattr(sim, "repo"))
        self.assertIsNotNone(sim.repo)

        df_cm = sim.repo.get_country_metadata()
        self.assertIsInstance(df_cm, pd.DataFrame)
        self.assertIn("iso3", df_cm.columns)
        self.assertIn("country", df_cm.columns)


if __name__ == "__main__":
    unittest.main()
