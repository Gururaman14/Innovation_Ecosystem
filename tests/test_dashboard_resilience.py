"""
Unit tests for dashboard error handling resilience and analytical edge cases.
Validates defensive loading, boundary values, and exception handling for
the enterprise siting advisor, policy simulator, and decision threshold analytics.
"""

import unittest
from pathlib import Path
import numpy as np
import pandas as pd

from src.decision_analytics.siting_advisor import HighTechSitingAdvisor
from src.decision_analytics.counterfactual_simulator import CounterfactualPolicySimulator


class TestDashboardResilience(unittest.TestCase):
    """Resilience tests for dashboard analytical backends and defensive guards."""

    @classmethod
    def setUpClass(cls):
        cls.advisor = HighTechSitingAdvisor()
        cls.simulator = CounterfactualPolicySimulator()

    def test_siting_advisor_valid_evaluation(self):
        """Verify normal execution returns all expected dashboard keys."""
        res = self.advisor.evaluate_entry_opportunity("DEU", "8479", risk_appetite="balanced")
        expected_keys = [
            "country",
            "product_code",
            "strategic_tier",
            "action_code",
            "actionable_recommendation",
            "capability_density",
            "calibrated_entry_probability",
            "one_year_reversion_hazard_pct",
            "sector_entry_mobility_pct",
            "decision_threshold_applied",
            "shap_driver_ranking",
        ]
        for key in expected_keys:
            self.assertIn(key, res, f"Expected key '{key}' missing from advisor output")

        self.assertIsInstance(res["shap_driver_ranking"], list)
        if len(res["shap_driver_ranking"]) > 0:
            top_shap = res["shap_driver_ranking"][0]
            self.assertIn("factor", top_shap)
            self.assertIn("weight", top_shap)
            self.assertIn("direction", top_shap)

    def test_siting_advisor_risk_profiles(self):
        """Verify all three supported risk profiles execute correctly."""
        for profile in ["conservative", "balanced", "aggressive"]:
            res = self.advisor.evaluate_entry_opportunity("USA", "8542", risk_appetite=profile)
            self.assertTrue(res["strategic_tier"].startswith("TIER"))
            self.assertIn("action_code", res)

    def test_siting_advisor_unknown_country_raises_value_error(self):
        """Verify that an unknown country raises ValueError handled by the dashboard banner."""
        with self.assertRaises(ValueError):
            self.advisor.evaluate_entry_opportunity("ZZZ", "8479")

    def test_siting_advisor_missing_product_fallback(self):
        """Verify that a product not in metadata falls back gracefully to default sector/name."""
        res = self.advisor.evaluate_entry_opportunity("JPN", "9999", risk_appetite="balanced")
        self.assertIn("9999", res["product_name"])
        self.assertGreaterEqual(res["calibrated_entry_probability"], 0.0)

    def test_simulator_available_countries(self):
        """Verify simulator returns sorted list of 18 study economies."""
        countries = self.simulator.get_available_countries()
        self.assertIsInstance(countries, list)
        self.assertEqual(len(countries), 18)
        self.assertIn("DEU", countries)
        self.assertIn("KOR", countries)
        self.assertIn("USA", countries)

    def test_simulator_strategies_execution(self):
        """Verify all three simulation strategies execute and produce required dashboard keys."""
        strategies = ["smart_specialization", "broad_brush", "distal_leap"]
        for strat in strategies:
            res = self.simulator.simulate_rd_shock("IRL", delta_rd_pct_gdp=0.50, strategy=strat)
            self.assertIn("total_new_entries_induced", res)
            self.assertIn("expected_persistent_entries", res)
            self.assertIn("total_export_gain_m_usd", res)
            self.assertIn("cost_of_rd_subsidy_m_usd", res)
            self.assertIn("details_dataframe", res)
            self.assertIsInstance(res["details_dataframe"], pd.DataFrame)
            self.assertFalse(res["details_dataframe"].empty)

    def test_simulator_boundary_shocks(self):
        """Verify zero shock and large shock run without numerical instability."""
        # Zero shock
        res_zero = self.simulator.simulate_rd_shock("POL", delta_rd_pct_gdp=0.0, strategy="smart_specialization")
        self.assertEqual(res_zero["cost_of_rd_subsidy_m_usd"], 0.0)
        self.assertEqual(res_zero["total_new_entries_induced"], 0)

        # Large shock (+2.0% GDP)
        res_large = self.simulator.simulate_rd_shock("POL", delta_rd_pct_gdp=2.0, strategy="smart_specialization")
        self.assertGreaterEqual(res_large["cost_of_rd_subsidy_m_usd"], 0.0)
        self.assertGreaterEqual(res_large["total_new_entries_induced"], 0)

    def test_simulator_unknown_country_raises_value_error(self):
        """Verify that an unknown country raises ValueError handled by the dashboard banner."""
        with self.assertRaises(ValueError):
            self.simulator.simulate_rd_shock("XYZ", delta_rd_pct_gdp=0.50)

    def test_decision_analytics_threshold_calculations(self):
        """Verify threshold evaluation and confusion matrix metric formulas under extreme cases."""
        # Case 1: Normal variation
        y_true = np.array([0, 1, 0, 1, 0, 0, 1, 0])
        y_prob = np.array([0.05, 0.25, 0.10, 0.80, 0.02, 0.15, 0.30, 0.08])
        tau = 0.20

        y_pred = (y_prob >= tau).astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        fp = int(((y_pred == 1) & (y_true == 0)).sum())
        fn = int(((y_pred == 0) & (y_true == 1)).sum())
        tn = int(((y_pred == 0) & (y_true == 0)).sum())

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
        specificity = tn / (tn + fp) if tn + fp else 0

        self.assertEqual(tp, 3)
        self.assertEqual(fp, 0)
        self.assertEqual(fn, 0)
        self.assertEqual(tn, 5)
        self.assertEqual(precision, 1.0)
        self.assertEqual(recall, 1.0)
        self.assertEqual(f1, 1.0)
        self.assertEqual(specificity, 1.0)

        # Case 2: Zero positive predictions (high threshold)
        tau_high = 0.99
        y_pred_zero = (y_prob >= tau_high).astype(int)
        tp_z = int(((y_pred_zero == 1) & (y_true == 1)).sum())
        fp_z = int(((y_pred_zero == 1) & (y_true == 0)).sum())
        fn_z = int(((y_pred_zero == 0) & (y_true == 1)).sum())
        tn_z = int(((y_pred_zero == 0) & (y_true == 0)).sum())

        precision_z = tp_z / (tp_z + fp_z) if tp_z + fp_z else 0
        recall_z = tp_z / (tp_z + fn_z) if tp_z + fn_z else 0
        f1_z = 2 * precision_z * recall_z / (precision_z + recall_z) if precision_z + recall_z else 0

        self.assertEqual(tp_z, 0)
        self.assertEqual(fp_z, 0)
        self.assertEqual(precision_z, 0.0)
        self.assertEqual(recall_z, 0.0)
        self.assertEqual(f1_z, 0.0)

    def test_safe_data_loading_simulation(self):
        """Verify that missing files return None without throwing unhandled exceptions."""
        def safe_load_csv(path: Path):
            if path.exists():
                try:
                    return pd.read_csv(path)
                except Exception:
                    return None
            return None

        non_existent = Path("data/non_existent_file.csv")
        self.assertIsNone(safe_load_csv(non_existent))


if __name__ == "__main__":
    unittest.main()
