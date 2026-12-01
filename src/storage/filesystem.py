import json
from pathlib import Path
import pandas as pd

from config import B7_TEST_PREDICTIONS, DTW_ASSIGNMENTS, DTW_DISTANCE_MATRIX, LAYER_A_PANEL, METADATA_DIR, RESULTS_DIR, SECTOR_DISTRIBUTION
from src.utils.logger import get_logger


class FileSystemDataRepository:

    def __init__(self, paths=None, base_dir=None):
        self.logger = get_logger("storage.filesystem")
        self.base_dir = Path(base_dir) if base_dir is not None else None

        def _resolve(p):
            path_obj = Path(p)
            if self.base_dir is not None and not path_obj.is_absolute():
                return self.base_dir / path_obj
            return path_obj

        self._paths = {
            "gravity_panel": _resolve(LAYER_A_PANEL),
            "sector_distribution": _resolve(SECTOR_DISTRIBUTION),
            "dtw_distance_matrix": _resolve(DTW_DISTANCE_MATRIX),
            "dtw_assignments": _resolve(DTW_ASSIGNMENTS),
            "product_mapping": _resolve(METADATA_DIR / "hs4_product_mapping.csv"),
            "country_metadata": _resolve(METADATA_DIR / "country_list.csv"),
            "test_predictions": _resolve(RESULTS_DIR / "machine_learning" / "test_predictions_untouched.csv"),
            "test_predictions_fallback": _resolve(B7_TEST_PREDICTIONS),
            "frozen_evaluations": _resolve(RESULTS_DIR / "decision_analytics" / "test_evaluation_frozen_thresholds.csv"),
            "threshold_leakage_audit": _resolve(RESULTS_DIR / "decision_analytics" / "threshold_leakage_audit_comparison.csv"),
            "frozen_thresholds": _resolve(Path("artifacts") / "threshold_selection.json"),
        }

        if paths:
            for key, val in paths.items():
                if key in self._paths or key == "test_predictions":
                    self._paths[key] = Path(val)

    def _read_csv(self, key, index_col=None):
        filepath = self._paths[key]
        if not filepath.exists():
            self.logger.error("Required dataset '%s' not found at: %s", key, filepath)
            raise FileNotFoundError(f"Required dataset '{key}' not found at: {filepath}")

        try:
            return pd.read_csv(filepath, index_col=index_col)
        except Exception as exc:
            self.logger.error("Failed to read CSV dataset '%s' from %s: %s", key, filepath, exc, exc_info=True)
            raise ValueError(f"Failed to read CSV dataset '{key}' from {filepath}: {exc}") from exc

    def get_gravity_panel(self, year=None):
        df = self._read_csv("gravity_panel")

        if "year" not in df.columns:
            self.logger.error("Gravity panel at %s missing required 'year' column", self._paths["gravity_panel"])
            raise ValueError(f"Gravity panel missing required 'year' column. Available: {list(df.columns)}")

        if year is not None:
            return df[df["year"] == year].copy()

        return df

    def get_sector_distribution(self) -> pd.DataFrame:
        return self._read_csv("sector_distribution")

    def get_dtw_distance_matrix(self) -> pd.DataFrame:
        return self._read_csv("dtw_distance_matrix", index_col=0)

    def get_dtw_assignments(self) -> pd.DataFrame:
        return self._read_csv("dtw_assignments")

    def get_product_mapping(self) -> pd.DataFrame:
        return self._read_csv("product_mapping")

    def get_country_metadata(self) -> pd.DataFrame:
        return self._read_csv("country_metadata")

    def get_test_predictions(self) -> pd.DataFrame:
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
        return self._read_csv("frozen_evaluations")

    def get_threshold_leakage_audit(self) -> pd.DataFrame:
        return self._read_csv("threshold_leakage_audit")

    def get_frozen_thresholds(self):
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
