"""
Data loading and caching module for the Innovation Ecosystem Intelligence dashboard.
Provides safe, cached ingestion of analytical datasets, model predictions,
and frozen research artifacts with defensive fallback and error logging.
"""

import json
import streamlit as st
import pandas as pd

from config import (
    RESULTS_DIR,
    SECTOR_DISTRIBUTION,
    DTW_DISTANCE_MATRIX,
    DTW_ASSIGNMENTS,
    B7_TEST_PREDICTIONS,
)
from src.utils.logger import get_logger

logger = get_logger("dashboard")


@st.cache_data
def load_cached_data():
    """
    Safely load analytical artifacts and datasets required for the dashboard.
    Returns None for individual datasets that are missing or fail to parse,
    preventing full application crashes.
    """
    logger.info("Loading cached analytical datasets and model artifacts")

    df_sectors = None
    if SECTOR_DISTRIBUTION.exists():
        try:
            df_sectors = pd.read_csv(SECTOR_DISTRIBUTION)
        except Exception as exc:
            logger.error("Failed to read sector distribution from %s: %s", SECTOR_DISTRIBUTION, exc, exc_info=True)
            df_sectors = None
    else:
        logger.warning("Sector distribution file not found at %s", SECTOR_DISTRIBUTION)

    df_dist = None
    if DTW_DISTANCE_MATRIX.exists():
        try:
            df_dist = pd.read_csv(DTW_DISTANCE_MATRIX, index_col=0)
        except Exception as exc:
            logger.error("Failed to read DTW distance matrix from %s: %s", DTW_DISTANCE_MATRIX, exc, exc_info=True)
            df_dist = None
    else:
        logger.warning("DTW distance matrix not found at %s", DTW_DISTANCE_MATRIX)

    df_dtw = None
    if DTW_ASSIGNMENTS.exists():
        try:
            df_dtw = pd.read_csv(DTW_ASSIGNMENTS)
        except Exception as exc:
            logger.error("Failed to read DTW assignments from %s: %s", DTW_ASSIGNMENTS, exc, exc_info=True)
            df_dtw = None
    else:
        logger.warning("DTW assignments file not found at %s", DTW_ASSIGNMENTS)

    test_file = RESULTS_DIR / "machine_learning" / "test_predictions_untouched.csv"
    preds_target = test_file if test_file.exists() else B7_TEST_PREDICTIONS
    df_preds = None
    if preds_target.exists():
        try:
            df_preds = pd.read_csv(preds_target)
        except Exception as exc:
            logger.error("Failed to read predictions from %s: %s", preds_target, exc, exc_info=True)
            df_preds = None
    else:
        logger.warning("Predictions dataset not found at %s", preds_target)

    eval_file = RESULTS_DIR / "decision_analytics" / "test_evaluation_frozen_thresholds.csv"
    audit_file = RESULTS_DIR / "decision_analytics" / "threshold_leakage_audit_comparison.csv"
    artifact_file = RESULTS_DIR.parent / "artifacts" / "threshold_selection.json"

    df_eval = None
    if eval_file.exists():
        try:
            df_eval = pd.read_csv(eval_file)
        except Exception as exc:
            logger.error("Failed to read frozen evaluation results from %s: %s", eval_file, exc, exc_info=True)
            df_eval = None
    else:
        logger.warning("Frozen evaluation results not found at %s", eval_file)

    df_audit = None
    if audit_file.exists():
        try:
            df_audit = pd.read_csv(audit_file)
        except Exception as exc:
            logger.error("Failed to read threshold audit comparison from %s: %s", audit_file, exc, exc_info=True)
            df_audit = None
    else:
        logger.warning("Threshold audit comparison file not found at %s", audit_file)

    frozen = None
    if artifact_file.exists():
        try:
            with open(artifact_file, encoding="utf-8") as f:
                frozen = json.load(f)
        except Exception as exc:
            logger.error("Failed to parse threshold selection JSON from %s: %s", artifact_file, exc, exc_info=True)
            frozen = None
    else:
        logger.warning("Threshold selection JSON not found at %s", artifact_file)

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
