import unittest
import tempfile
from pathlib import Path
import pandas as pd

from src.storage.filesystem import FileSystemDataRepository
from src.decision_analytics.counterfactual_simulator import CounterfactualPolicySimulator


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
