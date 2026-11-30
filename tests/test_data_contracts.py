import unittest
from src.data_contracts import validate_layer_a_contracts, validate_layer_b_contracts, run_full_data_audit


class TestDataContracts(unittest.TestCase):
    def test_layer_a_contracts(self):
        res = validate_layer_a_contracts()
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["total_estimation_rows"], 79704)
        self.assertEqual(res["zero_export_rows"], 3797)
        self.assertEqual(res["hs8803_total_post2021"], 54)
        self.assertEqual(res["hs8803_sub_post2021"], 51)
        self.assertEqual(res["all_zero_separated_dyads"], 85)
        self.assertEqual(res["effective_estimation_sample_dyad_fe"], 78538)

    def test_layer_b_contracts(self):
        res = validate_layer_b_contracts()
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["complete_case_sample"], 4147)
        self.assertEqual(res["entry_events"], 166)
        self.assertAlmostEqual(res["entry_rate_pct"], 4.00289, places=3)
        self.assertEqual(res["unique_countries"], 18)

    def test_full_data_audit(self):
        rep_a, rep_b = run_full_data_audit()
        self.assertEqual(rep_a["status"], "PASS")
        self.assertEqual(rep_b["status"], "PASS")


if __name__ == "__main__":
    unittest.main()