import unittest
import numpy as np
import pandas as pd
from config import DTW_DISTANCE_MATRIX
from src.trajectory.dtw_engine import compute_multivariate_dtw, find_exact_pam_medoids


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


if __name__ == "__main__":
    unittest.main()