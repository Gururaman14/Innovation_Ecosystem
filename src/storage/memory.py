"""
In-memory implementation of the DataRepository interface.
Provides fast, zero-I/O synthetic data access for isolated testing,
ensuring strict defensive copying, mutation protection, and protocol compliance.
"""

from typing import Dict, Any, Optional
import copy
import pandas as pd

from src.utils.logger import get_logger
from src.storage.interface import DataRepository


class InMemoryDataRepository:
    """
    In-memory data repository implementing the DataRepository protocol.
    Designed for hermetic testing and isolated simulation runs without disk I/O.
    Enforces defensive copying on ingestion and retrieval to prevent state mutation.
    """

    def __init__(
        self,
        gravity_panel: Optional[pd.DataFrame] = None,
        sector_distribution: Optional[pd.DataFrame] = None,
        dtw_distance_matrix: Optional[pd.DataFrame] = None,
        dtw_assignments: Optional[pd.DataFrame] = None,
        product_mapping: Optional[pd.DataFrame] = None,
        country_metadata: Optional[pd.DataFrame] = None,
        test_predictions: Optional[pd.DataFrame] = None,
        frozen_evaluations: Optional[pd.DataFrame] = None,
        threshold_leakage_audit: Optional[pd.DataFrame] = None,
        frozen_thresholds: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize the in-memory repository with optional synthetic datasets.

        Parameters
        ----------
        gravity_panel : Optional[pd.DataFrame]
            Layer A gravity panel dataset.
        sector_distribution : Optional[pd.DataFrame]
            Sector entry distribution dataset.
        dtw_distance_matrix : Optional[pd.DataFrame]
            Pairwise DTW distance matrix.
        dtw_assignments : Optional[pd.DataFrame]
            DTW cluster assignments and developmental position metrics.
        product_mapping : Optional[pd.DataFrame]
            HS4 product metadata table.
        country_metadata : Optional[pd.DataFrame]
            Country reference metadata table.
        test_predictions : Optional[pd.DataFrame]
            Holdout test predictions dataset.
        frozen_evaluations : Optional[pd.DataFrame]
            Holdout evaluation results table under frozen thresholds.
        threshold_leakage_audit : Optional[pd.DataFrame]
            Threshold leakage audit comparison table.
        frozen_thresholds : Optional[Dict[str, Any]]
            Parsed dictionary of the frozen threshold selection artifact.
        data : Optional[Dict[str, Any]]
            Optional mapping to supply datasets as a dictionary.
        """
        self.logger = get_logger("storage.memory")
        self._data: Dict[str, Any] = {}

        provided: Dict[str, Any] = {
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

        # Override or merge dictionary data if provided
        if data:
            for k, v in data.items():
                if k in provided and v is not None:
                    provided[k] = v

        # Store defensive copies internally to isolate repository state from external mutation
        for key, val in provided.items():
            if val is not None:
                if isinstance(val, pd.DataFrame):
                    self._data[key] = val.copy(deep=True)
                elif isinstance(val, dict):
                    self._data[key] = copy.deepcopy(val)
                else:
                    self._data[key] = copy.deepcopy(val)

    def _get_df(self, key: str) -> pd.DataFrame:
        """
        Internal retrieval helper returning a defensive copy of a stored DataFrame.
        Raises FileNotFoundError if the dataset was not supplied to this repository.
        """
        if key not in self._data:
            self.logger.error("Dataset '%s' not available in in-memory repository", key)
            raise FileNotFoundError(f"Dataset '{key}' not available in in-memory repository")

        val = self._data[key]
        if not isinstance(val, pd.DataFrame):
            self.logger.error("Stored dataset '%s' is not a DataFrame, got %s", key, type(val).__name__)
            raise ValueError(f"Stored dataset '{key}' is not a DataFrame, got {type(val).__name__}")

        return val.copy(deep=True)

    def get_gravity_panel(self, year: Optional[int] = None) -> pd.DataFrame:
        """
        Return a defensive copy of the Layer A gravity panel dataset.

        Parameters
        ----------
        year : Optional[int], default None
            If specified, filters the panel to only rows where the 'year'
            column equals the specified integer year.
        """
        df = self._get_df("gravity_panel")

        if "year" not in df.columns:
            self.logger.error("Gravity panel in in-memory repository missing required 'year' column")
            raise ValueError(f"Gravity panel missing required 'year' column. Available: {list(df.columns)}")

        if year is not None:
            return df[df["year"] == year].copy(deep=True)

        return df

    def get_sector_distribution(self) -> pd.DataFrame:
        """Return a defensive copy of the sector entry distribution dataset."""
        return self._get_df("sector_distribution")

    def get_dtw_distance_matrix(self) -> pd.DataFrame:
        """Return a defensive copy of the pairwise DTW distance matrix."""
        return self._get_df("dtw_distance_matrix")

    def get_dtw_assignments(self) -> pd.DataFrame:
        """Return a defensive copy of the DTW cluster assignments dataset."""
        return self._get_df("dtw_assignments")

    def get_product_mapping(self) -> pd.DataFrame:
        """Return a defensive copy of the HS4 product mapping dataset."""
        return self._get_df("product_mapping")

    def get_country_metadata(self) -> pd.DataFrame:
        """Return a defensive copy of the country reference metadata dataset."""
        return self._get_df("country_metadata")

    def get_test_predictions(self) -> pd.DataFrame:
        """Return a defensive copy of the holdout prediction dataset."""
        return self._get_df("test_predictions")

    def get_frozen_evaluations(self) -> pd.DataFrame:
        """Return a defensive copy of official holdout evaluation results under frozen thresholds."""
        return self._get_df("frozen_evaluations")

    def get_threshold_leakage_audit(self) -> pd.DataFrame:
        """Return a defensive copy of the methodological threshold leakage audit comparison."""
        return self._get_df("threshold_leakage_audit")

    def get_frozen_thresholds(self) -> Dict[str, Any]:
        """
        Return a deep copy of the parsed frozen threshold selection dictionary.
        Raises FileNotFoundError if not provided, or ValueError if not a dictionary.
        """
        if "frozen_thresholds" not in self._data:
            self.logger.error("Dataset 'frozen_thresholds' not available in in-memory repository")
            raise FileNotFoundError("Dataset 'frozen_thresholds' not available in in-memory repository")

        val = self._data["frozen_thresholds"]
        if not isinstance(val, dict):
            self.logger.error("Frozen threshold artifact must be an object/dict, got %s", type(val).__name__)
            raise ValueError(f"Frozen threshold JSON artifact root must be a dict, got {type(val).__name__}")

        return copy.deepcopy(val)
