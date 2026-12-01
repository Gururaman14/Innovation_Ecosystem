import json


def _build_synthetic_pg_responses():
    return {
        "sector_distribution": (
            ["sector", "Total_Obs", "Entry_Events", "Entry_Rate_Pct", "Mean_Density"],
            [("Aerospace", 563, 18, 3.197, 0.234)],
        ),
        "dtw_distance_matrix": (
            ["country_iso3", "BRA", "USA"],
            [("BRA", 0.0, 55.19), ("USA", 55.19, 0.0)],
        ),
        "dtw_cluster_assignments": (
            [
                "Country",
                "Cluster_ID",
                "Cluster_Archetype",
                "Mean_Density_2024",
                "RD_Expenditure_2024",
                "Active_HighTech_Products_2024",
                "Total_Exports_Billion_USD_2024",
            ],
            [("BRA", 1, "Catching-Up", 0.0693, 1.19, 240, 44.05)],
        ),
        "product_mapping": (
            [
                "product_code",
                "product_name",
                "category",
                "is_target",
                "hs4_code",
                "hs4_description",
                "sector",
                "is_target_product",
            ],
            [(8542, "Electronic ICs", "Electronics", 1, 8542, "Electronic ICs", "Electronics", 1)],
        ),
        "country_metadata": (
            ["country", "iso3", "reporter_code", "region", "economic_group", "sample_status", "notes"],
            [("Brazil", "BRA", 76, "Latin America", "Emerging", "Included", "Sample")],
        ),
        "test_predictions": (
            [
                "country",
                "year",
                "product_code",
                "actual_entry",
                "pred_prob_b2_macro",
                "pred_prob_b4_firth",
                "pred_prob_b6_elasticnet",
                "pred_prob_b7_xgboost",
            ],
            [("BRA", 2019, 8542, 0, 0.012, 0.013, 0.015, 0.006)],
        ),
        "test_evaluation_frozen_thresholds": (
            ["Model", "Test_ROC_AUC"],
            [("Model_B7_XGBoost", 0.825)],
        ),
        "threshold_leakage_audit": (
            ["Model", "Evaluation_Type"],
            [("Model_B7_XGBoost", "Corrected_Frozen_Training_F1")],
        ),
        "frozen_threshold_artifacts": (
            ["artifact_data"],
            [(json.dumps({"artifact_metadata": {"version": "2.0.0", "validation_data_sha256": "pg_sha"}, "selected_thresholds": {}}),)],
        ),
    }


class _MockCursor:
    def __init__(self, responses):
        self._responses = responses
        self.description = None
        self._rows = []

    def execute(self, query, params=None):
        for pattern, (cols, rows) in self._responses.items():
            if pattern in query.lower():
                self.description = [(c, None, None, None, None, None, None) for c in cols]
                self._rows = rows
                return
        self.description = [("col", None, None, None, None, None, None)]
        self._rows = []

    def fetchall(self):
        return list(self._rows)

    def close(self):
        pass


class _MockConn:
    def __init__(self, responses):
        self._responses = responses

    def cursor(self):
        return _MockCursor(self._responses)

    def close(self):
        pass
