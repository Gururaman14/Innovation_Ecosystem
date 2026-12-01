import unittest
import numpy as np

from src.decision_analytics.threshold_optimizer import compute_classification_metrics, evaluate_threshold_grid


class TestClassificationMetrics(unittest.TestCase):

    def test_hand_calculated_synthetic_metrics(self):
        y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
        y_prob = np.array([0.9, 0.8, 0.7, 0.4, 0.2, 0.6, 0.5, 0.3, 0.2, 0.1])

        metrics = compute_classification_metrics(
            y_true, y_prob, threshold=0.50, cost_fn_ratio=5.0
        )

        self.assertEqual(metrics["tp"], 3)
        self.assertEqual(metrics["fp"], 2)
        self.assertEqual(metrics["fn"], 2)
        self.assertEqual(metrics["tn"], 3)
        self.assertAlmostEqual(metrics["precision"], 0.6, places=5)
        self.assertAlmostEqual(metrics["recall"], 0.6, places=5)
        self.assertAlmostEqual(metrics["specificity"], 0.6, places=5)
        self.assertAlmostEqual(metrics["fpr"], 0.4, places=5)
        self.assertAlmostEqual(metrics["balanced_accuracy"], 0.6, places=5)
        self.assertAlmostEqual(metrics["f1_score"], 0.6, places=5)
        self.assertAlmostEqual(metrics["f2_score"], 0.6, places=5)
        self.assertAlmostEqual(metrics["mcc"], 0.2, places=5)
        self.assertAlmostEqual(metrics["enterprise_cost"], 12.0, places=2)
        self.assertAlmostEqual(metrics["normalized_cost"], 0.48, places=5)

    def test_imbalanced_rare_event_case(self):
        np.random.seed(123)

        n = 1000
        n_pos = 40

        y_true = np.zeros(n, dtype=int)
        y_true[:n_pos] = 1

        y_prob = np.zeros(n)
        y_prob[:n_pos] = np.random.beta(2, 8, n_pos)
        y_prob[n_pos:] = np.random.beta(1, 20, n - n_pos)

        grid = evaluate_threshold_grid(
            y_true,
            y_prob,
            thresholds=np.linspace(0.01, 0.30, 30)
        )

        self.assertEqual(len(grid), 30)

        recalls = grid["recall"].values
        self.assertTrue(
            np.all(np.diff(recalls) <= 1e-7),
            "Recall must be monotonically non-increasing."
        )

        specificities = grid["specificity"].values
        self.assertTrue(
            np.all(np.diff(specificities) >= -1e-7),
            "Specificity must be monotonically non-decreasing."
        )


class TestEdgeCasesAndDefensiveGuards(unittest.TestCase):

    def test_all_zeros_probabilities(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.zeros(4)

        m = compute_classification_metrics(
            y_true, y_prob, threshold=0.10
        )

        self.assertEqual(m["tp"], 0)
        self.assertEqual(m["fp"], 0)
        self.assertEqual(m["fn"], 2)
        self.assertEqual(m["tn"], 2)
        self.assertEqual(m["precision"], 0.0)
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["specificity"], 1.0)
        self.assertEqual(m["f1_score"], 0.0)

    def test_all_ones_probabilities(self):
        y_true = np.array([0, 0, 1, 1])
        y_prob = np.ones(4)

        m = compute_classification_metrics(
            y_true, y_prob, threshold=0.50
        )

        self.assertEqual(m["tp"], 2)
        self.assertEqual(m["fp"], 2)
        self.assertEqual(m["fn"], 0)
        self.assertEqual(m["tn"], 0)
        self.assertEqual(m["precision"], 0.50)
        self.assertEqual(m["recall"], 1.0)
        self.assertEqual(m["specificity"], 0.0)

    def test_invalid_array_lengths(self):
        y_true = np.array([0, 1, 0])
        y_prob = np.array([0.2, 0.4])

        with self.assertRaises(ValueError):
            compute_classification_metrics(
                y_true, y_prob, threshold=0.5
            )

    def test_empty_arrays(self):
        with self.assertRaises(ValueError):
            compute_classification_metrics(
                np.array([]), np.array([]), threshold=0.5
            )

    def test_probabilities_outside_bounds(self):
        y_true = np.array([0, 1])

        with self.assertRaises(ValueError):
            compute_classification_metrics(
                y_true, np.array([-0.05, 0.5]), threshold=0.5
            )

        with self.assertRaises(ValueError):
            compute_classification_metrics(
                y_true, np.array([0.5, 1.05]), threshold=0.5
            )


if __name__ == '__main__':
    unittest.main()
