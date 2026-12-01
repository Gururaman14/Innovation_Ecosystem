import unittest
import tempfile
from pathlib import Path
import pandas as pd

from src.storage.filesystem import FileSystemDataRepository
from src.decision_analytics.siting_advisor import HighTechSitingAdvisor
from src.decision_analytics.counterfactual_simulator import CounterfactualPolicySimulator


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


class TestCounterfactualPolicySimulatorRepositoryInjection(unittest.TestCase):

    def test_zero_argument_compatibility(self):
        sim = CounterfactualPolicySimulator()
        self.assertIsInstance(sim.repo, FileSystemDataRepository)
        countries = sim.get_available_countries()
        self.assertEqual(len(countries), 18)
        self.assertIn("POL", countries)
        self.assertIn("USA", countries)

    def test_repository_injection(self):
        custom_repo = FileSystemDataRepository()
        sim = CounterfactualPolicySimulator(repository=custom_repo)
        self.assertIs(sim.repo, custom_repo)

    def test_accessor_routing(self):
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

        grav_call = next(c for c in calls if c[0] == "get_gravity_panel")
        self.assertEqual(grav_call[1], (None,))

        panel_years_call = next(c for c in calls if c[0] == "panel_years")
        years = panel_years_call[1]
        self.assertGreater(len(years), 1)
        self.assertIn(2024, years)
        self.assertIn(2009, years)

    def test_synthetic_repository_isolation(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)

            p_grav = tmp_path / "grav.csv"
            pd.DataFrame({
                "country": ["ISL", "ISL"],
                "year": [2023, 2024],
                "product_code": ["9999", "9999"],
                "rd_expenditure_lag2": [2.5, np.nan],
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

            self.assertEqual(sim.get_available_countries(), ["ISL"])

            res = sim.simulate_rd_shock("ISL", delta_rd_pct_gdp=0.50, strategy="smart_specialization")
            self.assertEqual(res["baseline_rd_pct_gdp"], 2.5)
            self.assertEqual(res["counterfactual_rd_pct_gdp"], 3.0)
            self.assertEqual(res["simulated_products_count"], 1)

            row = res["details_dataframe"].iloc[0]
            self.assertEqual(row["product_name"], "Arctic Sensor")
            self.assertEqual(row["sector"], "Instrumentation")

    def test_missing_product_mapping_fallback(self):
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
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_no_grav = FileSystemDataRepository(paths={
                "gravity_panel": tmp_path / "nonexistent_grav.csv",
            })

            with self.assertRaises(FileNotFoundError):
                CounterfactualPolicySimulator(repository=repo_no_grav)

    def test_numerical_parity(self):
        sim = CounterfactualPolicySimulator()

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


if __name__ == '__main__':
    unittest.main()
