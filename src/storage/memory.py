import copy
import pandas as pd

from src.utils.logger import get_logger


class InMemoryDataRepository:

    def __init__(
        self,
        gravity_panel=None,
        sector_distribution=None,
        dtw_distance_matrix=None,
        dtw_assignments=None,
        product_mapping=None,
        country_metadata=None,
        test_predictions=None,
        frozen_evaluations=None,
        threshold_leakage_audit=None,
        frozen_thresholds=None,
        data=None,
    ):
        self.logger = get_logger("storage.memory")
        self._data = {}

        provided = {
            "gravity_panel": gravity_panel,
            "sector_distribution": sector_distribution,
            "dtw_distance_matrix": dtw_distance_matrix,
            "dtw_assignments": dtw_assignments,
            "product_mapping": product_mapping,
            "country_metadata": country_metadata,
            "test_predictions": test_predictions,
            "frozen_evaluations": frozen_evaluations,
            "threshold_leakage_audit": threshold_leakage_audit,
            "frozen_thresholds": frozen_thresholds,
        }

        if data:
            for k, v in data.items():
                if k in provided and v is not None:
                    provided[k] = v

        for key, val in provided.items():
            if val is not None:
                self._data[key] = val.copy(deep=True) if isinstance(val, pd.DataFrame) else copy.deepcopy(val)

    def _get_df(self, key):
        if key not in self._data:
            self.logger.error("Dataset '%s' not available in in-memory repository", key)
            raise FileNotFoundError(f"Dataset '{key}' not available in in-memory repository")

        val = self._data[key]
        if not isinstance(val, pd.DataFrame):
            self.logger.error("Stored dataset '%s' is not a DataFrame, got %s", key, type(val).__name__)
            raise ValueError(f"Stored dataset '{key}' is not a DataFrame, got {type(val).__name__}")

        return val.copy(deep=True)

    def get_gravity_panel(self, year=None):
        df = self._get_df("gravity_panel")

        if "year" not in df.columns:
            self.logger.error("Gravity panel in in-memory repository missing required 'year' column")
            raise ValueError(f"Gravity panel missing required 'year' column. Available: {list(df.columns)}")

        if year is not None:
            return df[df["year"] == year].copy(deep=True)

        return df

    def get_sector_distribution(self) -> pd.DataFrame:
        return self._get_df("sector_distribution")

    def get_dtw_distance_matrix(self) -> pd.DataFrame:
        return self._get_df("dtw_distance_matrix")

    def get_dtw_assignments(self) -> pd.DataFrame:
        return self._get_df("dtw_assignments")

    def get_product_mapping(self) -> pd.DataFrame:
        return self._get_df("product_mapping")

    def get_country_metadata(self) -> pd.DataFrame:
        return self._get_df("country_metadata")

    def get_test_predictions(self) -> pd.DataFrame:
        return self._get_df("test_predictions")

    def get_frozen_evaluations(self) -> pd.DataFrame:
        return self._get_df("frozen_evaluations")

    def get_threshold_leakage_audit(self) -> pd.DataFrame:
        return self._get_df("threshold_leakage_audit")

    def get_frozen_thresholds(self):
        if "frozen_thresholds" not in self._data:
            self.logger.error("Dataset 'frozen_thresholds' not available in in-memory repository")
            raise FileNotFoundError("Dataset 'frozen_thresholds' not available in in-memory repository")

        val = self._data["frozen_thresholds"]
        if not isinstance(val, dict):
            self.logger.error("Frozen threshold artifact must be an object/dict, got %s", type(val).__name__)
            raise ValueError(f"Frozen threshold JSON artifact root must be a dict, got {type(val).__name__}")

        return copy.deepcopy(val)
