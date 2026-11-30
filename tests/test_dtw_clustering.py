import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from config import DTW_DISTANCE_MATRIX, TRAJECTORIES_DIR
import run_pipeline
from src.trajectory.dtw_engine import (
    build_trajectory_tensor,
    compute_dtw_distance_matrix,
    compute_multivariate_dtw,
    evaluate_dtw_clustering,
    find_exact_pam_medoids,
)


class TestDTWClustering(unittest.TestCase):

    def test_dtw_distance_properties(self):
        x = np.random.randn(10, 3)
        self.assertEqual(compute_multivariate_dtw(x, x, window=3), 0.0)

        y = np.random.randn(10, 3)
        d_xy = compute_multivariate_dtw(x, y, window=3)
        d_yx = compute_multivariate_dtw(y, x, window=3)
        self.assertAlmostEqual(d_xy, d_yx, places=5)

    def test_verified_distance_matrix(self):
        df_dist = pd.read_csv(DTW_DISTANCE_MATRIX, index_col=0)
        self.assertEqual(df_dist.shape, (18, 18))
        self.assertTrue(np.allclose(np.diag(df_dist.values), 0.0))
        self.assertTrue(np.allclose(df_dist.values, df_dist.values.T))

    def test_pam_medoids(self):
        df_dist = pd.read_csv(DTW_DISTANCE_MATRIX, index_col=0)
        res = find_exact_pam_medoids(df_dist, k=3)
        medoids = sorted(res["best_medoids"])
        self.assertEqual(medoids, ["FRA", "ISR", "MYS"])
        self.assertAlmostEqual(res["best_loss"], 269.1092, places=3)


class TestDTWDecouplingAndSafeguards(unittest.TestCase):

    def _create_synthetic_panel(self, countries=None):
        if countries is None:
            countries = ["CTA", "CTB", "CTC", "CTD"]
        years = [2020, 2021, 2022]
        records = []
        rng = np.random.RandomState(42)
        for c in countries:
            for yr in years:
                records.append({
                    "country": c,
                    "year": yr,
                    "lagged_density": float(rng.uniform(0.1, 0.9)),
                    "rd_expenditure_lag2": float(rng.uniform(0.5, 3.0)),
                    "export_value_usd": 2000000.0 if yr == 2022 else 500000.0,
                })
        return pd.DataFrame(records)

    def test_in_memory_dataframe_tensor_construction(self):
        df_synthetic = self._create_synthetic_panel()
        tensor, countries, years = build_trajectory_tensor(df=df_synthetic)
        self.assertEqual(tensor.shape, (4, 3, 3))
        self.assertEqual(countries, ["CTA", "CTB", "CTC", "CTD"])
        self.assertEqual(years, [2020, 2021, 2022])

    def test_mock_repository_injection(self):
        df_synthetic = self._create_synthetic_panel()
        mock_repo = MagicMock()
        mock_repo.get_gravity_panel.return_value = df_synthetic

        tensor, countries, years = build_trajectory_tensor(repository=mock_repo)
        mock_repo.get_gravity_panel.assert_called_once()
        self.assertEqual(tensor.shape, (4, 3, 3))
        self.assertEqual(countries, ["CTA", "CTB", "CTC", "CTD"])
        self.assertEqual(years, [2020, 2021, 2022])

    def test_explicit_filepath_input(self):
        df_synthetic = self._create_synthetic_panel()
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "custom_panel.csv"
            df_synthetic.to_csv(tmp_path, index=False)

            tensor, countries, years = build_trajectory_tensor(filepath=tmp_path)
            self.assertEqual(tensor.shape, (4, 3, 3))
            self.assertEqual(countries, ["CTA", "CTB", "CTC", "CTD"])
            self.assertEqual(years, [2020, 2021, 2022])

    def test_input_precedence(self):
        df_primary = self._create_synthetic_panel(countries=["CTA", "CTB", "CTC", "CTD"])
        df_secondary = self._create_synthetic_panel(countries=["X01", "X02", "X03"])

        mock_repo = MagicMock()
        mock_repo.get_gravity_panel.return_value = df_secondary

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_csv = Path(tmp_dir) / "secondary.csv"
            df_secondary.to_csv(tmp_csv, index=False)

            # 1. df takes precedence over repository and filepath
            tensor, countries, _ = build_trajectory_tensor(
                df=df_primary, repository=mock_repo, filepath=tmp_csv
            )
            self.assertEqual(countries, ["CTA", "CTB", "CTC", "CTD"])
            mock_repo.get_gravity_panel.assert_not_called()

            # 2. repository takes precedence over filepath
            mock_repo.reset_mock()
            mock_repo.get_gravity_panel.return_value = df_primary
            tensor, countries, _ = build_trajectory_tensor(
                repository=mock_repo, filepath=tmp_csv
            )
            self.assertEqual(countries, ["CTA", "CTB", "CTC", "CTD"])
            mock_repo.get_gravity_panel.assert_called_once()

    def test_compute_distance_matrix_no_write_by_default(self):
        df_synthetic = self._create_synthetic_panel()
        tensor, countries, _ = build_trajectory_tensor(df=df_synthetic)

        # Record mtime of frozen distance matrix if it exists
        dist_path = TRAJECTORIES_DIR / "dtw_distance_matrix.csv"
        mtime_before = dist_path.stat().st_mtime if dist_path.exists() else None

        df_dist = compute_dtw_distance_matrix(tensor, countries, window=3)
        self.assertEqual(df_dist.shape, (4, 4))
        self.assertTrue(np.allclose(np.diag(df_dist.values), 0.0))

        if dist_path.exists():
            self.assertEqual(dist_path.stat().st_mtime, mtime_before)

    def test_compute_distance_matrix_explicit_export_to_temp_dir(self):
        df_synthetic = self._create_synthetic_panel()
        tensor, countries, _ = build_trajectory_tensor(df=df_synthetic)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_output = Path(tmp_dir) / "trajectories"
            df_dist = compute_dtw_distance_matrix(
                tensor,
                countries,
                window=3,
                write_output=True,
                output_dir=tmp_output,
            )
            exported_csv = tmp_output / "dtw_distance_matrix.csv"
            self.assertTrue(exported_csv.exists())
            df_loaded = pd.read_csv(exported_csv, index_col=0)
            self.assertEqual(df_loaded.shape, (4, 4))
            self.assertTrue(np.allclose(df_dist.values, df_loaded.values))

    def test_evaluate_dtw_clustering_synthetic_no_write_by_default(self):
        df_synthetic = self._create_synthetic_panel()
        dist_path = TRAJECTORIES_DIR / "dtw_distance_matrix.csv"
        mtime_before = dist_path.stat().st_mtime if dist_path.exists() else None

        result = evaluate_dtw_clustering(df=df_synthetic)
        self.assertIn("cophenetic_correlation", result)
        self.assertIn("pam_medoids", result)
        self.assertIn("pam_loss", result)
        self.assertIn("cluster_assignments", result)
        self.assertEqual(len(result["pam_medoids"]), 3)
        self.assertEqual(len(result["cluster_assignments"]), 4)

        if dist_path.exists():
            self.assertEqual(dist_path.stat().st_mtime, mtime_before)

    def test_evaluate_dtw_clustering_explicit_export_to_temp_dir(self):
        df_synthetic = self._create_synthetic_panel()
        dist_path = TRAJECTORIES_DIR / "dtw_distance_matrix.csv"
        mtime_before = dist_path.stat().st_mtime if dist_path.exists() else None

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_output = Path(tmp_dir) / "output"
            result = evaluate_dtw_clustering(
                df=df_synthetic,
                write_output=True,
                output_dir=tmp_output,
            )
            exported_csv = tmp_output / "dtw_distance_matrix.csv"
            self.assertTrue(exported_csv.exists())
            self.assertIn("cophenetic_correlation", result)

        if dist_path.exists():
            self.assertEqual(dist_path.stat().st_mtime, mtime_before)

    def test_stage4_explicitly_enables_output_generation(self):
        source = inspect.getsource(run_pipeline.run_stage_dtw)
        self.assertIn(
            "evaluate_dtw_clustering(write_output=True)",
            source,
            "Stage 4 in run_pipeline.py must explicitly invoke evaluate_dtw_clustering(write_output=True)"
        )


if __name__ == "__main__":
    unittest.main()
