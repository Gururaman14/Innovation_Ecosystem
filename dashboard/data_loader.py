"""
Data loading and caching module for the Innovation Ecosystem Intelligence dashboard.
Provides safe, cached ingestion of analytical datasets, model predictions,
and frozen research artifacts with defensive fallback and error logging.
"""

from typing import Optional, Tuple, Dict, Any
import streamlit as st
import pandas as pd

from src.storage.interface import DataRepository
from src.storage.filesystem import FileSystemDataRepository
from src.utils.logger import get_logger

logger = get_logger("dashboard")


@st.cache_data
def load_cached_data(
    _repository: Optional[DataRepository] = None,
) -> Tuple[
    Optional[pd.DataFrame],
    Optional[pd.DataFrame],
    Optional[pd.DataFrame],
    Optional[pd.DataFrame],
    Optional[pd.DataFrame],
    Optional[pd.DataFrame],
    Optional[Dict[str, Any]],
]:
    """
    Safely load analytical artifacts and datasets required for the dashboard.
    Returns None for individual datasets that are missing or fail to parse,
    preventing full application crashes.

    Parameters
    ----------
    _repository : Optional[DataRepository], default None
        Optional repository instance for dependency injection.
        Prefixed with underscore to prevent Streamlit from hashing the repository instance.
    """
    logger.info("Loading cached analytical datasets and model artifacts")
    repo = _repository if _repository is not None else FileSystemDataRepository()

    df_sectors = None
    try:
        df_sectors = repo.get_sector_distribution()
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Sector distribution dataset unavailable: %s", exc)
    except Exception as exc:
        logger.error("Unexpected error loading sector distribution: %s", exc, exc_info=True)

    df_dist = None
    try:
        df_dist = repo.get_dtw_distance_matrix()
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("DTW distance matrix dataset unavailable: %s", exc)
    except Exception as exc:
        logger.error("Unexpected error loading DTW distance matrix: %s", exc, exc_info=True)

    df_dtw = None
    try:
        df_dtw = repo.get_dtw_assignments()
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("DTW assignments dataset unavailable: %s", exc)
    except Exception as exc:
        logger.error("Unexpected error loading DTW assignments: %s", exc, exc_info=True)

    df_preds = None
    try:
        df_preds = repo.get_test_predictions()
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Test predictions dataset unavailable: %s", exc)
    except Exception as exc:
        logger.error("Unexpected error loading test predictions: %s", exc, exc_info=True)

    df_eval = None
    try:
        df_eval = repo.get_frozen_evaluations()
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Frozen evaluation dataset unavailable: %s", exc)
    except Exception as exc:
        logger.error("Unexpected error loading frozen evaluations: %s", exc, exc_info=True)

    df_audit = None
    try:
        df_audit = repo.get_threshold_leakage_audit()
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Threshold leakage audit dataset unavailable: %s", exc)
    except Exception as exc:
        logger.error("Unexpected error loading threshold leakage audit: %s", exc, exc_info=True)

    frozen = None
    try:
        frozen = repo.get_frozen_thresholds()
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("Frozen threshold selection artifact unavailable: %s", exc)
    except Exception as exc:
        logger.error("Unexpected error loading frozen threshold selection: %s", exc, exc_info=True)

    logger.info(
        "Cached artifact loading complete (sectors=%s, dist=%s, dtw=%s, preds=%s, eval=%s, audit=%s, frozen=%s)",
        df_sectors is not None,
        df_dist is not None,
        df_dtw is not None,
        df_preds is not None,
        df_eval is not None,
        df_audit is not None,
        frozen is not None,
    )

    return df_sectors, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen
