import unittest
import numpy as np
import pandas as pd
from config import LAYER_A_PANEL
from src.econometrics.ppml import compute_interaction_variance_decomposition, get_verified_ppml_results
from src.econometrics.firth_logit import fit_firth_logit


class TestEconometricModels(unittest.TestCase):
    def test_ppml_variance_decomposition(self):
        df = pd.read_csv(LAYER_A_PANEL)
        sub = df[df['year'] >= 2011].dropna(subset=['export_value_usd', 'lagged_density', 'rd_expenditure_lag2']).copy()
        result = compute_interaction_variance_decomposition(sub)
        self.assertGreater(result["between_share_pct"], 90.0)
        self.assertLess(result["within_share_pct"], 10.0)

    def test_ppml_results_table(self):
        df = get_verified_ppml_results()
        self.assertEqual(len(df), 5)
        spec5 = df[df["Model_ID"] == "PPML_SPEC_5_DYAD_YEAR"].iloc[0]
        self.assertEqual(spec5["N"], 78538)
        self.assertEqual(spec5["Separated_Dyads_Dropped"], 85)
        self.assertAlmostEqual(spec5["Inter_Coef"], -0.2820, places=3)

    def test_firth_convergence(self):
        np.random.seed(42)
        X = np.random.randn(100, 3)
        X[:, 0] = 1.0
        y = (X[:, 1] + X[:, 2] > 0).astype(float)

        beta, se, cov = fit_firth_logit(X, y)
        self.assertFalse(np.isnan(beta).any())
        self.assertFalse(np.isnan(se).any())
        self.assertEqual(len(beta), 3)


if __name__ == "__main__":
    unittest.main()