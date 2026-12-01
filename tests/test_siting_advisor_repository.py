import unittest
import tempfile
from pathlib import Path
import pandas as pd

from src.storage.filesystem import FileSystemDataRepository
from src.decision_analytics.siting_advisor import HighTechSitingAdvisor


class TestHighTechSitingAdvisorRepositoryInjection(unittest.TestCase):

    def test_zero_argument_compatibility(self):
        advisor = HighTechSitingAdvisor()
        self.assertIsInstance(advisor.repo, FileSystemDataRepository)
        res = advisor.evaluate_entry_opportunity("DEU", "8479")
        self.assertEqual(res["country"], "DEU")
        self.assertIn("TIER 1", res["strategic_tier"])

    def test_repository_injection(self):
        custom_repo = FileSystemDataRepository()
        advisor = HighTechSitingAdvisor(repository=custom_repo)
        self.assertIs(advisor.repo, custom_repo)

    def test_accessor_routing(self):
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

        method_names = [call[0] for call in calls]
        self.assertIn("get_sector_distribution", method_names)
        self.assertIn("get_dtw_assignments", method_names)
        self.assertIn("get_product_mapping", method_names)
        self.assertIn("get_gravity_panel", method_names)

        grav_calls = [call for call in calls if call[0] == "get_gravity_panel"]
        self.assertEqual(len(grav_calls), 1)
        self.assertEqual(grav_calls[0][1], (2024,))

    def test_synthetic_repository_isolation(self):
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
        advisor = HighTechSitingAdvisor()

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

            missing_prod_repo = FileSystemDataRepository(paths={
                "gravity_panel": p_grav,
                "sector_distribution": p_sec,
                "dtw_assignments": p_dtw,
                "product_mapping": tmp_path / "nonexistent_prod.csv",
            })

            advisor = HighTechSitingAdvisor(repository=missing_prod_repo)
            self.assertEqual(advisor.prod_names, {})
            self.assertEqual(advisor.prod_sectors, {})

            res = advisor.evaluate_entry_opportunity("USA", "8542")
            self.assertEqual(res["product_name"], "HS Code 8542")
            self.assertEqual(res["sector"], "Advanced Technology")

    def test_repository_isolation_no_disk_bypass(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            p_grav = tmp_path / "grav.csv"
            pd.DataFrame({
                "country": ["ISL"],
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

            self.assertEqual(list(advisor.country_macro.keys()), ["ISL"])
            res = advisor.evaluate_entry_opportunity("ISL", "1111")
            self.assertEqual(res["country"], "ISL")
            self.assertEqual(res["sector"], "Geothermal")


if __name__ == '__main__':
    unittest.main()
