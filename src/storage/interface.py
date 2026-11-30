"""
Abstract storage repository interface for the Innovation Ecosystem Analytics project.
Defines explicit, strongly-typed contracts for accessing analytical datasets,
metadata, model predictions, and frozen evaluation artifacts.
"""

from typing import Protocol, Dict, Any, Optional, runtime_checkable
import pandas as pd


@runtime_checkable
class DataRepository(Protocol):
    """
    Protocol defining read-only data access contracts for the research platform.
    Implementations may back these accessors via local filesystem, relational
    databases (e.g. PostgreSQL), or remote artifact stores.
    """

    def get_gravity_panel(self, year: Optional[int] = None) -> pd.DataFrame:
        """
        Return the Layer A gravity panel dataset.

        Parameters
        ----------
        year : Optional[int], default None
            If specified, filters the panel to only rows where the 'year'
            column equals the specified integer year.

        Returns
        -------
        pd.DataFrame
            The gravity panel dataset (or filtered subset).
        """
        ...

    def get_sector_distribution(self) -> pd.DataFrame:
        """
        Return the sector entry distribution dataset containing empirical entry
        counts, entry rates (percentage), and mean relatedness density.

        Returns
        -------
        pd.DataFrame
            Sector entry distribution table.
        """
        ...

    def get_dtw_distance_matrix(self) -> pd.DataFrame:
        """
        Return the 18x18 pairwise Dynamic Time Warping (DTW) distance matrix
        evaluating trajectory dissimilarity across study economies.

        Returns
        -------
        pd.DataFrame
            Pairwise DTW distance matrix with economy ISO3 codes as rows and columns.
        """
        ...

    def get_dtw_assignments(self) -> pd.DataFrame:
        """
        Return the DTW trajectory cluster assignments and 2024 developmental
        position indicators for each economy.

        Returns
        -------
        pd.DataFrame
            Cluster assignments table containing Country, Cluster_ID, Cluster_Archetype,
            and 2024 developmental indicators.
        """
        ...

    def get_product_mapping(self) -> pd.DataFrame:
        """
        Return the HS4 product mapping dataset linking HS4 codes to descriptions,
        target classifications, and high-technology sector categories.

        Returns
        -------
        pd.DataFrame
            HS4 product metadata table.
        """
        ...

    def get_country_metadata(self) -> pd.DataFrame:
        """
        Return the country reference metadata dataset containing ISO3 codes,
        canonical country names, reporter codes, and economic regional groupings.

        Returns
        -------
        pd.DataFrame
            Country metadata table.
        """
        ...

    def get_test_predictions(self) -> pd.DataFrame:
        """
        Return the untouched holdout prediction dataset (2019–2024 test sample, N=1,713)
        containing observed entry events ('actual_entry') and calibrated model predictions.

        Returns
        -------
        pd.DataFrame
            Holdout prediction dataset.
        """
        ...

    def get_frozen_evaluations(self) -> pd.DataFrame:
        """
        Return the official holdout evaluation results evaluated strictly under
        frozen decision thresholds selected during training-period cross-validation.

        Returns
        -------
        pd.DataFrame
            Holdout evaluation metrics table across models.
        """
        ...

    def get_threshold_leakage_audit(self) -> pd.DataFrame:
        """
        Return the methodological audit comparison documenting differences between
        test-tuned thresholds and frozen thresholds.

        Returns
        -------
        pd.DataFrame
            Threshold leakage audit comparison table.
        """
        ...

    def get_frozen_thresholds(self) -> Dict[str, Any]:
        """
        Return the parsed content of the frozen threshold selection artifact,
        including validation data SHA-256 fingerprint, cross-validation parameters,
        and selected decision thresholds for each model.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing artifact metadata and selected thresholds.
        """
        ...
