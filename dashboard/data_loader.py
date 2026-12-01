import streamlit as st

from src.storage import create_repository, get_repository_cache_identity, is_data_repository_error
from src.utils.logger import get_logger

logger = get_logger("dashboard")


def _load_item(loader_fn, label):
    try:
        return loader_fn()
    except (FileNotFoundError, ValueError) as exc:
        logger.warning("%s unavailable: %s", label, exc)
        return None
    except Exception as exc:
        if is_data_repository_error(exc):
            logger.error("Repository backend error loading %s: %s", label, exc)
            raise
        logger.error("Unexpected error loading %s: %s", label, exc, exc_info=True)
        return None


@st.cache_data
def _load_cached_data_for_backend(backend_identity, _repository):
    logger.info("Loading cached analytical datasets and model artifacts (backend=%s)", backend_identity)

    df_sectors = _load_item(_repository.get_sector_distribution, "Sector distribution dataset")
    df_dist = _load_item(_repository.get_dtw_distance_matrix, "DTW distance matrix dataset")
    df_dtw = _load_item(_repository.get_dtw_assignments, "DTW assignments dataset")
    df_preds = _load_item(_repository.get_test_predictions, "Test predictions dataset")
    df_eval = _load_item(_repository.get_frozen_evaluations, "Frozen evaluation dataset")
    df_audit = _load_item(_repository.get_threshold_leakage_audit, "Threshold leakage audit dataset")
    frozen = _load_item(_repository.get_frozen_thresholds, "Frozen threshold selection artifact")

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


def load_cached_data(_repository=None, backend=None):
    repo = _repository if _repository is not None else create_repository(backend=backend)
    return _load_cached_data_for_backend(get_repository_cache_identity(repo), repo)


load_cached_data.clear = _load_cached_data_for_backend.clear
