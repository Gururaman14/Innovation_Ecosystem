import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from config import LAYER_A_PANEL, MODELS_DIR
import run_pipeline
from src.econometrics.ppml import compute_interaction_variance_decomposition, get_verified_ppml_results
from src.econometrics.firth_logit import (
    compute_logit_ame_contrast,
    fit_firth_logit,
    run_layer_b_models,
)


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


class TestFirthLogitDecouplingAndSafeguards(unittest.TestCase):

    def _create_synthetic_panel(self, seed=42):
        rng = np.random.RandomState(seed)
        countries = ["CTA", "CTB", "CTC", "CTD"]
        records = []
        for c in countries:
            for _ in range(30):
                density = float(rng.uniform(0.1, 0.8))
                rd = float(rng.uniform(0.5, 3.5))
                log_gdp = float(rng.uniform(9.0, 13.0))
                openness = float(rng.uniform(15.0, 60.0))
                z = -2.0 + 1.2 * density + 0.3 * rd + 0.1 * (density * rd) + 0.1 * (log_gdp - 11.0)
                p = 1.0 / (1.0 + np.exp(-z))
                entry = float(rng.binomial(1, p))
                records.append({
                    "country": c,
                    "gdp_current_usd_lag2": float(np.exp(log_gdp)),
                    "rd_expenditure_lag2": rd,
                    "lagged_density": density,
                    "trade_openness_lag2": openness,
                    "product_entry": entry,
                })
        return pd.DataFrame(records)

    def test_synthetic_dataframe_input(self):
        df_synthetic = self._create_synthetic_panel()
        df_hyp = run_layer_b_models(df=df_synthetic)
        self.assertEqual(df_hyp.shape, (5, 8))
        expected_test_ids = ["H1-A", "H1-B", "H1-C", "REL", "H2-A"]
        self.assertEqual(list(df_hyp["Test_ID"]), expected_test_ids)
        self.assertFalse(np.isnan(df_hyp.loc[df_hyp["Test_ID"] == "H1-A", "Point_Estimate"].iloc[0]))

    def test_explicit_filepath_input(self):
        df_synthetic = self._create_synthetic_panel()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "synthetic_layer_b.csv"
            df_synthetic.to_csv(tmp_csv, index=False)

            df_hyp = run_layer_b_models(filepath=tmp_csv)
            self.assertEqual(df_hyp.shape, (5, 8))
            self.assertEqual(list(df_hyp["Test_ID"]), ["H1-A", "H1-B", "H1-C", "REL", "H2-A"])

    def test_input_precedence(self):
        df_primary = self._create_synthetic_panel(seed=42)
        df_secondary = self._create_synthetic_panel(seed=123)

        res_primary = run_layer_b_models(df=df_primary)
        res_secondary = run_layer_b_models(df=df_secondary)

        primary_h1a = res_primary.loc[res_primary["Test_ID"] == "H1-A", "Point_Estimate"].iloc[0]
        secondary_h1a = res_secondary.loc[res_secondary["Test_ID"] == "H1-A", "Point_Estimate"].iloc[0]
        self.assertNotEqual(primary_h1a, secondary_h1a)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "secondary.csv"
            df_secondary.to_csv(tmp_csv, index=False)

            # df takes precedence over filepath
            df_hyp = run_layer_b_models(df=df_primary, filepath=tmp_csv)
            h1a_obtained = df_hyp.loc[df_hyp["Test_ID"] == "H1-A", "Point_Estimate"].iloc[0]
            self.assertAlmostEqual(h1a_obtained, primary_h1a, places=6)

    def test_default_no_write_behavior(self):
        df_synthetic = self._create_synthetic_panel()
        hyp_path = MODELS_DIR / "authoritative_hypothesis_matrix.csv"
        mtime_before = hyp_path.stat().st_mtime if hyp_path.exists() else None

        df_hyp = run_layer_b_models(df=df_synthetic)
        self.assertIsInstance(df_hyp, pd.DataFrame)
        self.assertEqual(len(df_hyp), 5)

        if hyp_path.exists():
            self.assertEqual(hyp_path.stat().st_mtime, mtime_before)

    def test_source_dataframe_not_mutated(self):
        df_synthetic = self._create_synthetic_panel()
        original_cols = list(df_synthetic.columns)
        df_copy = df_synthetic.copy(deep=True)

        _ = run_layer_b_models(df=df_synthetic)

        # Confirm original DataFrame columns did not gain engineered features
        self.assertEqual(list(df_synthetic.columns), original_cols)
        self.assertTrue(df_synthetic.equals(df_copy))

    def test_explicit_export_to_temporary_directory(self):
        df_synthetic = self._create_synthetic_panel()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_output = Path(tmp_dir) / "custom_models"
            df_hyp = run_layer_b_models(
                df=df_synthetic,
                write_output=True,
                output_dir=tmp_output,
            )

            exported_file = tmp_output / "authoritative_hypothesis_matrix.csv"
            self.assertTrue(exported_file.exists())

            df_loaded = pd.read_csv(exported_file)
            self.assertEqual(df_loaded.shape, (5, 8))
            self.assertEqual(list(df_loaded["Test_ID"]), list(df_hyp["Test_ID"]))

    def test_output_filename_and_csv_schema(self):
        df_synthetic = self._create_synthetic_panel()
        with tempfile.TemporaryDirectory() as tmp_dir:
            run_layer_b_models(
                df=df_synthetic,
                write_output=True,
                output_dir=tmp_dir,
            )

            exported_file = Path(tmp_dir) / "authoritative_hypothesis_matrix.csv"
            self.assertTrue(exported_file.exists())

            df_loaded = pd.read_csv(exported_file)
            expected_cols = [
                "Test_ID",
                "Target_Hypothesis",
                "Specification",
                "Metric",
                "Point_Estimate",
                "SE",
                "p_Value",
                "Verdict",
            ]
            self.assertEqual(list(df_loaded.columns), expected_cols)
            # Ensure no unnamed index column was written (index=False)
            self.assertNotIn("Unnamed: 0", df_loaded.columns)

    def test_no_creation_of_repository_output_files_during_default_execution(self):
        df_synthetic = self._create_synthetic_panel()
        hyp_path = MODELS_DIR / "authoritative_hypothesis_matrix.csv"
        size_before = hyp_path.stat().st_size if hyp_path.exists() else None
        mtime_before = hyp_path.stat().st_mtime if hyp_path.exists() else None

        _ = run_layer_b_models(df=df_synthetic, write_output=False)

        if hyp_path.exists():
            self.assertEqual(hyp_path.stat().st_size, size_before)
            self.assertEqual(hyp_path.stat().st_mtime, mtime_before)

    def test_delta_method_ame_contrast_computation(self):
        # Create synthetic design matrix and parameters
        rng = np.random.RandomState(42)
        cols = ["const", "density", "rd", "inter", "log_gdp", "openness"]
        X_df = pd.DataFrame(rng.uniform(0.1, 1.0, size=(50, len(cols))), columns=cols)
        X_df["const"] = 1.0
        X_df["inter"] = X_df["density"] * X_df["rd"]

        params = np.array([0.5, 1.2, 0.3, 0.4, 0.1, -0.2])
        A = rng.randn(len(cols), len(cols))
        cov_mat = (A.T @ A) * 0.01 + np.eye(len(cols)) * 0.001

        ame_dict = compute_logit_ame_contrast(params, cov_mat, X_df, dens_low=0.10, dens_high=0.50)

        required_keys = [
            "ame_low", "se_low", "ci_low", "p_low",
            "ame_high", "se_high", "ci_high", "p_high",
            "contrast", "se_contrast", "ci_contrast", "p_contrast",
        ]
        for key in required_keys:
            self.assertIn(key, ame_dict)

        self.assertAlmostEqual(ame_dict["contrast"], ame_dict["ame_high"] - ame_dict["ame_low"], places=7)
        self.assertGreater(ame_dict["se_low"], 0.0)
        self.assertGreater(ame_dict["se_high"], 0.0)
        self.assertGreater(ame_dict["se_contrast"], 0.0)
        self.assertTrue(0.0 <= ame_dict["p_low"] <= 1.0)
        self.assertTrue(0.0 <= ame_dict["p_high"] <= 1.0)
        self.assertTrue(0.0 <= ame_dict["p_contrast"] <= 1.0)

    def test_stage2_explicitly_enables_output_generation(self):
        source = inspect.getsource(run_pipeline.run_stage_econometrics)
        self.assertIn(
            "run_layer_b_models(write_output=True)",
            source,
            "Stage 2 in run_pipeline.py must explicitly invoke run_layer_b_models(write_output=True)"
        )


class TestPPMLDecouplingAndSafeguards(unittest.TestCase):

    def test_default_no_write_behavior(self):
        ppml_path = MODELS_DIR / "ppml_final_results.csv"
        mtime_before = ppml_path.stat().st_mtime if ppml_path.exists() else None
        size_before = ppml_path.stat().st_size if ppml_path.exists() else None

        df = get_verified_ppml_results()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 5)

        # Confirm official output file was not modified
        if ppml_path.exists():
            self.assertEqual(ppml_path.stat().st_mtime, mtime_before)
            self.assertEqual(ppml_path.stat().st_size, size_before)

        # Confirm existing specification assertions
        spec5 = df[df["Model_ID"] == "PPML_SPEC_5_DYAD_YEAR"].iloc[0]
        self.assertEqual(spec5["N"], 78538)
        self.assertEqual(spec5["Separated_Dyads_Dropped"], 85)
        self.assertAlmostEqual(spec5["Inter_Coef"], -0.2820, places=3)

    def test_explicit_export_to_temporary_destination(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "custom_ppml_results.csv"
            df = get_verified_ppml_results(write_output=True, filepath=tmp_csv)
            self.assertTrue(tmp_csv.exists())

            df_loaded = pd.read_csv(tmp_csv)
            self.assertEqual(len(df_loaded), 5)
            self.assertEqual(list(df_loaded.columns), list(df.columns))
            self.assertNotIn("Unnamed: 0", df_loaded.columns)

    def test_default_path_export_with_mocking(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            with patch("src.econometrics.ppml.MODELS_DIR", Path(tmp_dir)):
                df = get_verified_ppml_results(write_output=True)
                exported_file = Path(tmp_dir) / "ppml_final_results.csv"
                self.assertTrue(exported_file.exists())

                df_loaded = pd.read_csv(exported_file)
                self.assertEqual(len(df_loaded), 5)
                self.assertEqual(list(df_loaded.columns), list(df.columns))

    def test_write_gating_behavior(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "should_not_exist.csv"
            df = get_verified_ppml_results(write_output=False, filepath=tmp_csv)
            self.assertIsInstance(df, pd.DataFrame)
            self.assertFalse(tmp_csv.exists(), "Supplying filepath without write_output=True must not write file")

    def test_stage2_explicitly_enables_ppml_output(self):
        source = inspect.getsource(run_pipeline.run_stage_econometrics)
        self.assertIn(
            "get_verified_ppml_results(write_output=True)",
            source,
            "Stage 2 in run_pipeline.py must explicitly invoke get_verified_ppml_results(write_output=True)"
        )


if __name__ == "__main__":
    unittest.main()
