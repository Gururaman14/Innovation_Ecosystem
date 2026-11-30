"""
Filesystem implementation of the DataRepository interface.
Centralizes read-only ingestion of research panels, analytical outputs,
metadata, and frozen evaluation artifacts from local disk.
"""

from typing import Dict, Any, Optional, Union
import json
from pathlib import Path
import pandas as pd

from config import (
    LAYER_A_PANEL,
    SECTOR_DISTRIBUTION,
    DTW_DISTANCE_MATRIX,
    DTW_ASSIGNMENTS,
    B7_TEST_PREDICTIONS,
    RESULTS_DIR,
    METADATA_DIR,
)
from src.utils.logger import get_logger
from src.storage.interface import DataRepository


class FileSystemDataRepository:
    """
    Filesystem-backed implementation of DataRepository.
    Enforces read-only access, schema preservation, and explicit error handling.
    """

    def __init__(
        self,
        paths: Optional[Dict[str, Union[str, Path]]] = None,
        base_dir: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize the filesystem repository.

        Parameters
        ----------
        paths : Optional[Dict[str, Union[str, Path]]], default None
            Optional dictionary to explicitly override individual dataset file paths.
            Supported keys:
                - 'gravity_panel'
                - 'sector_distribution'
                - 'dtw_distance_matrix'
                - 'dtw_assignments'
                - 'product_mapping'
                - 'country_metadata'
                - 'test_predictions'
                - 'frozen_evaluations'
                - 'threshold_leakage_audit'
                - 'frozen_thresholds'
        base_dir : Optional[Union[str, Path]], default None
            Optional root directory used to resolve default relative paths during testing.
        """
        self.logger = get_logger("storage.filesystem")
        self.base_dir = Path(base_dir) if base_dir is not None else None

        # Standard default paths resolved against base_dir if provided
        def _resolve(p: Union[str, Path]) -> Path:
            path_obj = Path(p)
            if self.base_dir is not None and not path_obj.is_absolute():
                return self.base_dir / path_obj
            return path_obj

        default_test_pred = _resolve(RESULTS_DIR / "machine_learning" / "test_predictions_untouched.csv")
        default_fallback_pred = _resolve(B7_TEST_PREDICTIONS)

        self._paths: Dict[str, Path] = {
            "gravity_panel": _resolve(LAYER_A_PANEL),
            "sector_distribution": _resolve(SECTOR_DISTRIBUTION),
            "dtw_distance_matrix": _resolve(DTW_DISTANCE_MATRIX),
            "dtw_assignments": _resolve(DTW_ASSIGNMENTS),
            "product_mapping": _resolve(METADATA_DIR / "hs4_product_mapping.csv"),
            "country_metadata": _resolve(METADATA_DIR / "country_list.csv"),
            "test_predictions": default_test_pred,
            "test_predictions_fallback": default_fallback_pred,
            "frozen_evaluations": _resolve(RESULTS_DIR / "decision_analytics" / "test_evaluation_frozen_thresholds.csv"),
            "threshold_leakage_audit": _resolve(RESULTS_DIR / "decision_analytics" / "threshold_leakage_audit_comparison.csv"),
            "frozen_thresholds": _resolve(Path("artifacts") / "threshold_selection.json"),
        }

        # Apply custom path overrides if provided
        if paths:
            for key, val in paths.items():
                if key in self._paths or key == "test_predictions":
                    self._paths[key] = Path(val)

    def _read_csv(self, key: str, index_col: Optional[int] = None) -> pd.DataFrame:
        """
        Internal helper to safely read a CSV dataset with existence and error checks.
        """
        filepath = self._paths[key]
        if not filepath.exists():
            self.logger.error("Required dataset '%s' not found at: %s", key, filepath)
            raise FileNotFoundError(f"Required dataset '{key}' not found at: {filepath}")

        try:
            df = pd.read_csv(filepath, index_col=index_col)
        except Exception as exc:
            self.logger.error("Failed to read CSV dataset '%s' from %s: %s", key, filepath, exc, exc_info=True)
            raise ValueError(f"Failed to read CSV dataset '{key}' from {filepath}: {exc}") from exc

        return df

    def get_gravity_panel(self, year: Optional[int] = None) -> pd.DataFrame:
        """
        Return the Layer A gravity panel dataset.

        Parameters
        ----------
        year : Optional[int], default None
            If specified, filters the panel to only rows where 'year' equals the specified year.
        """
        df = self._read_csv("gravity_panel")

        if "year" not in df.columns:
            self.logger.error("Gravity panel at %s missing required 'year' column", self._paths["gravity_panel"])
            raise ValueError(f"Gravity panel missing required 'year' column. Available: {list(df.columns)}")

        if year is not None:
            return df[df["year"] == year].copy()

        return df

    def get_sector_distribution(self) -> pd.DataFrame:
        """Return the sector entry distribution dataset."""
        return self._read_csv("sector_distribution")

    def get_dtw_distance_matrix(self) -> pd.DataFrame:
        """Return the 18x18 pairwise DTW distance matrix (index_col=0)."""
        return self._read_csv("dtw_distance_matrix", index_col=0)

    def get_dtw_assignments(self) -> pd.DataFrame:
        """Return DTW cluster assignments and 2024 developmental position metrics."""
        return self._read_csv("dtw_assignments")

    def get_product_mapping(self) -> pd.DataFrame:
        """Return HS4 product mapping dataset."""
        return self._read_csv("product_mapping")

    def get_country_metadata(self) -> pd.DataFrame:
        """Return country reference metadata dataset."""
        return self._read_csv("country_metadata")

    def get_test_predictions(self) -> pd.DataFrame:
        """
        Return untouched holdout predictions.
        Falls back to B7 predictions file if untouched predictions are absent.
        """
        primary = self._paths["test_predictions"]
        fallback = self._paths.get("test_predictions_fallback")

        target = primary
        if not primary.exists() and fallback is not None and fallback.exists():
            self.logger.info("Primary holdout predictions not found at %s; using verified fallback at %s", primary, fallback)
            target = fallback

        if not target.exists():
            self.logger.error("Holdout predictions dataset not found at %s (and fallback %s unavailable)", primary, fallback)
            raise FileNotFoundError(f"Holdout predictions dataset not found at: {primary}")

        try:
            return pd.read_csv(target)
        except Exception as exc:
            self.logger.error("Failed to read predictions dataset from %s: %s", target, exc, exc_info=True)
            raise ValueError(f"Failed to read predictions dataset from {target}: {exc}") from exc

    def get_frozen_evaluations(self) -> pd.DataFrame:
        """Return official holdout evaluation results under frozen thresholds."""
        return self._read_csv("frozen_evaluations")

    def get_threshold_leakage_audit(self) -> pd.DataFrame:
        """Return methodological threshold leakage audit comparison."""
        return self._read_csv("threshold_leakage_audit")

    def get_frozen_thresholds(self) -> Dict[str, Any]:
        """Return parsed JSON dictionary for frozen threshold selection artifact."""
        filepath = self._paths["frozen_thresholds"]
        if not filepath.exists():
            self.logger.error("Frozen threshold selection artifact not found at: %s", filepath)
            raise FileNotFoundError(f"Frozen threshold selection artifact not found at: {filepath}")

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:
            self.logger.error("Failed to parse frozen threshold selection JSON from %s: %s", filepath, exc, exc_info=True)
            raise ValueError(f"Failed to parse frozen threshold selection JSON from {filepath}: {exc}") from exc

        if not isinstance(data, dict):
            self.logger.error("Frozen threshold JSON artifact must be an object/dict, got %s", type(data).__name__)
            raise ValueError(f"Frozen threshold JSON artifact root must be a dict, got {type(data).__name__}")

        return data
