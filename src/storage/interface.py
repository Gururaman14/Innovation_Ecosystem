from typing import Protocol, Dict, Any, Optional, runtime_checkable
import pandas as pd


@runtime_checkable
class DataRepository(Protocol):

    def get_gravity_panel(self, year: Optional[int] = None) -> pd.DataFrame:
        ...

    def get_sector_distribution(self) -> pd.DataFrame:
        ...

    def get_dtw_distance_matrix(self) -> pd.DataFrame:
        ...

    def get_dtw_assignments(self) -> pd.DataFrame:
        ...

    def get_product_mapping(self) -> pd.DataFrame:
        ...

    def get_country_metadata(self) -> pd.DataFrame:
        ...

    def get_test_predictions(self) -> pd.DataFrame:
        ...

    def get_frozen_evaluations(self) -> pd.DataFrame:
        ...

    def get_threshold_leakage_audit(self) -> pd.DataFrame:
        ...

    def get_frozen_thresholds(self) -> Dict[str, Any]:
        ...
