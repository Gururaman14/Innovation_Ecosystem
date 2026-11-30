"""
Automated unit tests for decision analytics, threshold optimization, and site selection advisor.
"""

import unittest
import numpy as np
from src.decision_analytics.threshold_optimizer import evaluate_threshold_grid
from src.decision_analytics.siting_advisor import HighTechSitingAdvisor
from src.decision_analytics.counterfactual_simulator import CounterfactualPolicySimulator


class TestDecisionAnalytics(unittest.TestCase):

    def test_threshold_grid_properties(self):
        np.random.seed(42)
        y_true = np.random.binomial(1, 0.04, 500)
        y_prob = np.random.uniform(0.01, 0.20, 500)
        grid = evaluate_threshold_grid(y_true, y_prob, thresholds=np.linspace(0.02, 0.15, 10))
        self.assertEqual(len(grid), 10)
        # Recall must be non-increasing with threshold
        recalls = grid['recall'].values
        self.assertTrue(np.all(np.diff(recalls) <= 1e-6))
        # Specificity must be non-decreasing with threshold
        specificities = grid['specificity'].values
        self.assertTrue(np.all(np.diff(specificities) >= -1e-6))

    def test_siting_advisor_execution(self):
        advisor = HighTechSitingAdvisor()
        res_deu = advisor.evaluate_entry_opportunity("DEU", "8479")
        self.assertEqual(res_deu["country"], "DEU")
        self.assertIn("TIER 1", res_deu["strategic_tier"])
        self.assertGreater(res_deu["capability_density"], 0.30)

        res_mys = advisor.evaluate_entry_opportunity("MYS", "8542")
        self.assertEqual(res_mys["country"], "MYS")
        self.assertIn("TIER 2", res_mys["strategic_tier"])

    def test_counterfactual_simulator(self):
        sim = CounterfactualPolicySimulator()
        res = sim.simulate_rd_shock("POL", delta_rd_pct_gdp=0.50, strategy="smart_specialization")
        self.assertEqual(res["country"], "POL")
        self.assertGreaterEqual(res["total_new_entries_induced"], 0)
        self.assertIn("expected_persistent_entries", res)
        self.assertEqual(res["simulated_products_count"], 324)

        countries = sim.get_available_countries()
        self.assertEqual(len(countries), 18)
        self.assertIn("POL", countries)
        self.assertIn("USA", countries)
        self.assertEqual(countries, sorted(sim.df_2024["country"].dropna().unique().tolist()))


if __name__ == "__main__":
    unittest.main()

