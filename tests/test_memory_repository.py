"""Isolated unit tests for InMemoryDataRepository backend."""

import copy
import unittest
import pandas as pd

from src.storage.interface import DataRepository
from src.storage.memory import InMemoryDataRepository
from src.decision_analytics.siting_advisor import HighTechSitingAdvisor
from src.decision_analytics.counterfactual_simulator import CounterfactualPolicySimulator


class TestInMemoryDataRepository(unittest.TestCase):
    """Test suite for the InMemoryDataRepository backend."""

    def setUp(self):
        # Synthetic fixture DataFrames
        self.df_grav = pd.DataFrame({
            "country": ["USA", "DEU", "USA", "JPN"],
            "year": [2020, 2020, 2024, 2024],
            "product_code": ["8542", "8542", "8479", "8479"],
            "export_value_usd": [1000.0, 2000.0, 1500.0, 3000.0],
            "rd_expenditure_lag2": [2.5, 3.0, 2.7, 3.2],
            "trade_openness_lag2": [25.0, 45.0, 26.0, 40.0],
            "gdp_current_usd_lag2": [2.1e13, 3.8e12, 2.5e13, 4.2e12],
            "lagged_density": [0.35, 0.40, 0.45, 0.50],
        })

        self.df_sector = pd.DataFrame({
            "sector": ["Computers and Electronics", "Aerospace"],
            "Entry_Rate_Pct": [4.37, 2.85],
        })

        self.df_dtw_mat = pd.DataFrame(
            [[0.0, 1.2], [1.2, 0.0]],
            index=["USA", "DEU"],
            columns=["USA", "DEU"]
        )

        self.df_dtw_assign = pd.DataFrame({
            "Country": ["USA", "DEU"],
            "Cluster_ID": [1, 2],
            "Cluster_Archetype": ["Frontier Explorer", "Pace-Setter"],
        })

        self.df_prod = pd.DataFrame({
            "hs4_code": ["8542", "8479"],
            "product_code": ["8542", "8479"],
            "sector": ["Computers and Electronics", "Machinery"],
            "hs4_description": ["Electronic ICs", "Mechanical appliances"],
            "product_name": ["Electronic ICs", "Mechanical appliances"],
            "is_target": [1, 0],
            "target_sector": ["Semiconductors", "None"],
        })

        self.df_country = pd.DataFrame({
            "country": ["USA", "DEU"],
            "canonical_name": ["United States", "Germany"],
            "region": ["North America", "Europe"],
        })

        self.df_preds = pd.DataFrame({
            "country": ["USA", "DEU"],
            "product_code": ["8542", "8542"],
            "actual_entry": [1.0, 0.0],
            "pred_prob": [0.85, 0.15],
        })

        self.df_eval = pd.DataFrame({
            "Model": ["B7_XGBoost"],
            "Precision": [0.65],
            "Recall": [0.70],
            "F1": [0.67],
        })

        self.df_audit = pd.DataFrame({
            "Metric": ["F1_Score"],
            "Test_Tuned": [0.72],
            "Frozen_OOF": [0.67],
            "Delta": [0.05],
        })

        self.thresholds_dict = {
            "fingerprint": "a1b2c3d4e5f6sha256",
            "thresholds": {"B7_XGBoost": 0.42, "B2_Logit": 0.35},
            "parameters": {"cv_folds": 5, "objective": "f1_macro"},
        }

    def test_protocol_compliance(self):
        repo = InMemoryDataRepository()
        self.assertTrue(isinstance(repo, DataRepository))

    def test_gravity_panel_retrieval(self):
        repo = InMemoryDataRepository(gravity_panel=self.df_grav)
        df = repo.get_gravity_panel()
        self.assertEqual(len(df), 4)
        self.assertListEqual(list(df.columns), list(self.df_grav.columns))

    def test_gravity_panel_year_filtering(self):
        repo = InMemoryDataRepository(gravity_panel=self.df_grav)
        df_2024 = repo.get_gravity_panel(year=2024)
        self.assertEqual(len(df_2024), 2)
        self.assertTrue((df_2024["year"] == 2024).all())

        df_2020 = repo.get_gravity_panel(year=2020)
        self.assertEqual(len(df_2020), 2)
        self.assertTrue((df_2020["year"] == 2020).all())

    def test_gravity_panel_missing_year_validation(self):
        bad_df = pd.DataFrame({"country": ["USA"], "export_value_usd": [1000.0]})
        repo = InMemoryDataRepository(gravity_panel=bad_df)
        with self.assertRaises(ValueError) as ctx:
            repo.get_gravity_panel(year=2024)
        self.assertIn("missing required 'year' column", str(ctx.exception))

    def test_sector_distribution_retrieval(self):
        repo = InMemoryDataRepository(sector_distribution=self.df_sector)
        df = repo.get_sector_distribution()
        self.assertEqual(len(df), 2)
        self.assertEqual(list(df["sector"]), ["Computers and Electronics", "Aerospace"])

    def test_dtw_distance_matrix_retrieval(self):
        repo = InMemoryDataRepository(dtw_distance_matrix=self.df_dtw_mat)
        df = repo.get_dtw_distance_matrix()
        self.assertEqual(df.shape, (2, 2))
        self.assertEqual(df.loc["USA", "DEU"], 1.2)

    def test_dtw_assignments_retrieval(self):
        repo = InMemoryDataRepository(dtw_assignments=self.df_dtw_assign)
        df = repo.get_dtw_assignments()
        self.assertEqual(len(df), 2)
        self.assertIn("Cluster_Archetype", df.columns)

    def test_product_mapping_retrieval(self):
        repo = InMemoryDataRepository(product_mapping=self.df_prod)
        df = repo.get_product_mapping()
        self.assertEqual(len(df), 2)
        self.assertIn("hs4_code", df.columns)

    def test_country_metadata_retrieval(self):
        repo = InMemoryDataRepository(country_metadata=self.df_country)
        df = repo.get_country_metadata()
        self.assertEqual(len(df), 2)
        self.assertEqual(list(df["canonical_name"]), ["United States", "Germany"])

    def test_test_predictions_retrieval(self):
        repo = InMemoryDataRepository(test_predictions=self.df_preds)
        df = repo.get_test_predictions()
        self.assertEqual(len(df), 2)
        self.assertIn("pred_prob", df.columns)

    def test_frozen_evaluations_retrieval(self):
        repo = InMemoryDataRepository(frozen_evaluations=self.df_eval)
        df = repo.get_frozen_evaluations()
        self.assertEqual(len(df), 1)
        self.assertEqual(df["F1"].iloc[0], 0.67)

    def test_threshold_leakage_audit_retrieval(self):
        repo = InMemoryDataRepository(threshold_leakage_audit=self.df_audit)
        df = repo.get_threshold_leakage_audit()
        self.assertEqual(len(df), 1)
        self.assertEqual(df["Delta"].iloc[0], 0.05)

    def test_frozen_thresholds_retrieval(self):
        repo = InMemoryDataRepository(frozen_thresholds=self.thresholds_dict)
        data = repo.get_frozen_thresholds()
        self.assertIsInstance(data, dict)
        self.assertEqual(data["fingerprint"], "a1b2c3d4e5f6sha256")
        self.assertEqual(data["thresholds"]["B7_XGBoost"], 0.42)

    def test_missing_dataframe_accessor_raises_file_not_found(self):
        repo = InMemoryDataRepository()
        with self.assertRaises(FileNotFoundError):
            repo.get_gravity_panel()
        with self.assertRaises(FileNotFoundError):
            repo.get_sector_distribution()
        with self.assertRaises(FileNotFoundError):
            repo.get_dtw_distance_matrix()
        with self.assertRaises(FileNotFoundError):
            repo.get_dtw_assignments()
        with self.assertRaises(FileNotFoundError):
            repo.get_product_mapping()
        with self.assertRaises(FileNotFoundError):
            repo.get_country_metadata()
        with self.assertRaises(FileNotFoundError):
            repo.get_test_predictions()
        with self.assertRaises(FileNotFoundError):
            repo.get_frozen_evaluations()
        with self.assertRaises(FileNotFoundError):
            repo.get_threshold_leakage_audit()

    def test_missing_thresholds_raises_file_not_found(self):
        repo = InMemoryDataRepository()
        with self.assertRaises(FileNotFoundError):
            repo.get_frozen_thresholds()

    def test_non_dict_thresholds_raises_value_error(self):
        repo = InMemoryDataRepository(frozen_thresholds=["not", "a", "dict"])  # type: ignore
        with self.assertRaises(ValueError) as ctx:
            repo.get_frozen_thresholds()
        self.assertIn("must be a dict", str(ctx.exception))

    def test_mutation_protection_returned_dataframe(self):
        repo = InMemoryDataRepository(sector_distribution=self.df_sector)
        df1 = repo.get_sector_distribution()
        df1["Entry_Rate_Pct"] = 999.99
        df1.drop(index=0, inplace=True)

        df2 = repo.get_sector_distribution()
        self.assertEqual(len(df2), 2)
        self.assertEqual(df2["Entry_Rate_Pct"].iloc[0], 4.37)

    def test_mutation_protection_input_dataframe(self):
        df_input = self.df_sector.copy(deep=True)
        repo = InMemoryDataRepository(sector_distribution=df_input)

        df_input["Entry_Rate_Pct"] = 0.00
        df_input["new_col"] = "leak"

        df_stored = repo.get_sector_distribution()
        self.assertEqual(df_stored["Entry_Rate_Pct"].iloc[0], 4.37)
        self.assertNotIn("new_col", df_stored.columns)

    def test_mutation_protection_returned_thresholds_dict(self):
        repo = InMemoryDataRepository(frozen_thresholds=self.thresholds_dict)
        data1 = repo.get_frozen_thresholds()
        data1["thresholds"]["B7_XGBoost"] = 0.999
        data1["new_key"] = "leak"

        data2 = repo.get_frozen_thresholds()
        self.assertEqual(data2["thresholds"]["B7_XGBoost"], 0.42)
        self.assertNotIn("new_key", data2)

    def test_mutation_protection_input_thresholds_dict(self):
        input_dict = copy.deepcopy(self.thresholds_dict)
        repo = InMemoryDataRepository(frozen_thresholds=input_dict)

        input_dict["thresholds"]["B7_XGBoost"] = 0.0
        input_dict["fingerprint"] = "corrupted"

        stored_data = repo.get_frozen_thresholds()
        self.assertEqual(stored_data["thresholds"]["B7_XGBoost"], 0.42)
        self.assertEqual(stored_data["fingerprint"], "a1b2c3d4e5f6sha256")

    def test_high_tech_siting_advisor_integration(self):
        repo = InMemoryDataRepository(
            gravity_panel=self.df_grav,
            sector_distribution=self.df_sector,
            dtw_assignments=self.df_dtw_assign,
            product_mapping=self.df_prod,
        )

        advisor = HighTechSitingAdvisor(repository=repo)
        self.assertEqual(advisor.repo, repo)
        self.assertEqual(len(advisor.df_sectors), 2)
        self.assertIn("USA", advisor.country_clusters)

        res = advisor.evaluate_entry_opportunity("USA", "8542")
        self.assertEqual(res["country"], "USA")
        self.assertEqual(res["product_code"], "8542")
        self.assertEqual(res["product_name"], "Electronic ICs")
        self.assertEqual(res["cluster_archetype"], "Frontier Explorer")

    def test_counterfactual_policy_simulator_integration(self):
        repo = InMemoryDataRepository(
            gravity_panel=self.df_grav,
            product_mapping=self.df_prod,
        )

        sim = CounterfactualPolicySimulator(repository=repo)
        self.assertEqual(sim.repo, repo)
        self.assertEqual(len(sim.df_2024), 2)

        # Simulator mutates df_grav internally during initialization;
        # verify that repo's internal stored gravity panel was NOT corrupted!
        fresh_grav = repo.get_gravity_panel(year=2020)
        self.assertEqual(len(fresh_grav), 2)
        self.assertEqual(fresh_grav["rd_expenditure_lag2"].iloc[0], 2.5)

    # 23. Dict constructor hydration
    def test_dict_constructor_hydration(self):
        data_map = {
            "gravity_panel": self.df_grav,
            "sector_distribution": self.df_sector,
            "frozen_thresholds": self.thresholds_dict,
        }
        repo = InMemoryDataRepository(data=data_map)
        self.assertEqual(len(repo.get_gravity_panel()), 4)
        self.assertEqual(len(repo.get_sector_distribution()), 2)
        self.assertEqual(repo.get_frozen_thresholds()["fingerprint"], "a1b2c3d4e5f6sha256")


if __name__ == "__main__":
    unittest.main()
