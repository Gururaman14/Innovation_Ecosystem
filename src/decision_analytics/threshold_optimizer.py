from typing import Dict, Any, Tuple, Optional
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from config import RESULTS_DIR

ARTIFACTS_DIR = Path("artifacts")
DECISION_DIR = RESULTS_DIR / "decision_analytics"
ML_DIR = RESULTS_DIR / "machine_learning"

for d in [ARTIFACTS_DIR, DECISION_DIR, ML_DIR]:
    d.mkdir(parents=True, exist_ok=True)

TRAINING_OOF_FILE = ML_DIR / "training_chronological_oof_predictions.csv"
TEST_PREDICTIONS_FILE = ML_DIR / "test_predictions_untouched.csv"
FROZEN_ARTIFACT_FILE = ARTIFACTS_DIR / "threshold_selection.json"


def compute_file_sha256(filepath: Path) -> str:
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest()


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: Optional[float] = None,
    cost_fn_ratio: float = 10.0,
    tau: Optional[float] = None
) -> Dict[str, Any]:

    if threshold is None and tau is not None:
        threshold = tau
    elif threshold is None:
        raise ValueError("A decision threshold must be specified via 'threshold' or 'tau'.")

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    if len(y_true) == 0 or len(y_prob) == 0:
        raise ValueError("Input arrays must not be empty.")

    if len(y_true) != len(y_prob):
        raise ValueError(
            f"Array length mismatch: y_true has {len(y_true)}, y_prob has {len(y_prob)}"
        )

    if np.any(np.isnan(y_prob)):
        raise ValueError("Predicted probabilities contain NaN values.")

    if np.any((y_prob < 0.0) | (y_prob > 1.0)):
        raise ValueError("Predicted probabilities outside valid range [0, 1].")

    y_pred = (y_prob >= threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))

    total_pos = tp + fn
    total_neg = tn + fp
    total_obs = len(y_true)

    prevalence = float(total_pos / total_obs) if total_obs > 0 else 0.0
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / total_pos) if total_pos > 0 else 0.0
    specificity = float(tn / total_neg) if total_neg > 0 else 0.0
    fpr = float(fp / total_neg) if total_neg > 0 else 0.0

    balanced_acc = float((recall + specificity) / 2.0)

    f1 = (
        float(2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0 else 0.0
    )

    f2 = (
        float(5.0 * precision * recall / (4.0 * precision + recall))
        if (4.0 * precision + recall) > 0 else 0.0
    )

    denom = np.sqrt(
        float(tp + fp) * float(tp + fn) *
        float(tn + fp) * float(tn + fn)
    )

    mcc = float((tp * tn - fp * fn) / denom) if denom > 0 else 0.0

    enterprise_cost = float(fp + cost_fn_ratio * fn)
    norm_cost = (
        float(enterprise_cost / (cost_fn_ratio * total_pos))
        if total_pos > 0 else 0.0
    )

    return {
        "threshold": round(float(threshold), 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "total_pos": total_pos,
        "total_neg": total_neg,
        "total_obs": total_obs,
        "prevalence": round(prevalence, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "specificity": round(specificity, 6),
        "fpr": round(fpr, 6),
        "balanced_accuracy": round(balanced_acc, 6),
        "f1_score": round(f1, 6),
        "f2_score": round(f2, 6),
        "mcc": round(mcc, 6),
        "enterprise_cost": round(enterprise_cost, 2),
        "normalized_cost": round(norm_cost, 6)
    }


def evaluate_threshold_grid(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray = np.linspace(0.01, 0.30, 100),
    cost_fn_ratio: float = 10.0
) -> pd.DataFrame:

    records = [
        compute_classification_metrics(
            y_true, y_prob, tau, cost_fn_ratio=cost_fn_ratio
        )
        for tau in thresholds
    ]

    return pd.DataFrame(records)


def find_optimal_thresholds(
    y_true: Optional[np.ndarray] = None,
    y_prob: Optional[np.ndarray] = None,
    grid: Optional[pd.DataFrame] = None,
    thresholds: Optional[np.ndarray] = None,
    cost_fn_ratio: float = 10.0
) -> Dict[str, Any]:

    if grid is None:
        if y_true is None or y_prob is None:
            raise ValueError("Either 'grid' or ('y_true', 'y_prob') must be provided.")

        if thresholds is None:
            thresholds = np.linspace(0.01, 0.50, 200)

        grid = evaluate_threshold_grid(
            y_true, y_prob, thresholds, cost_fn_ratio=cost_fn_ratio
        )

    opt_f1 = grid.loc[grid["f1_score"].idxmax()]
    opt_f2 = grid.loc[grid["f2_score"].idxmax()]

    youden_j = grid["recall"] + grid["specificity"] - 1.0
    opt_youden = grid.loc[youden_j.idxmax()]

    opt_cost = grid.loc[grid["normalized_cost"].idxmin()]

    return {
        "f1_optimal": {
            "threshold": float(opt_f1["threshold"]),
            "f1": float(opt_f1["f1_score"]),
            "precision": float(opt_f1["precision"]),
            "recall": float(opt_f1["recall"])
        },
        "f2_optimal": {
            "threshold": float(opt_f2["threshold"]),
            "f2": float(opt_f2["f2_score"]),
            "precision": float(opt_f2["precision"]),
            "recall": float(opt_f2["recall"])
        },
        "youden_optimal": {
            "threshold": float(opt_youden["threshold"]),
            "youden_j": float(youden_j.max()),
            "recall": float(opt_youden["recall"]),
            "specificity": float(opt_youden["specificity"])
        },
        "cost_optimal": {
            "threshold": float(opt_cost["threshold"]),
            "normalized_cost": float(opt_cost["normalized_cost"])
        }
    }


def optimize_threshold_on_training_oof(
    filepath: Path = TRAINING_OOF_FILE,
    cost_fn_ratio: float = 10.0,
    write_diagnostics: bool = False,
    output_dir: Optional[Path] = None
) -> Dict[str, Any]:

    if not filepath.exists():
        from src.machine_learning.chronological_cv import generate_training_chronological_oof
        df_oof = generate_training_chronological_oof()
    else:
        df_oof = pd.read_csv(filepath)

    y_true = df_oof["actual_entry"].values

    models = {
        "Model_B2_Macro": "pred_prob_b2_macro",
        "Model_B4_Firth": "pred_prob_b4_firth",
        "Model_B6_ElasticNet": "pred_prob_b6_elasticnet",
        "Model_B7_XGBoost": "pred_prob_b7_xgboost"
    }

    thresholds = np.linspace(0.01, 0.30, 100)
    optimization_summary = {}

    for model_name, prob_col in models.items():
        probs = df_oof[prob_col].values

        grid_df = evaluate_threshold_grid(
            y_true, probs,
            thresholds=thresholds,
            cost_fn_ratio=cost_fn_ratio
        )

        if write_diagnostics:
            target_dir = Path(output_dir) if output_dir is not None else DECISION_DIR
            target_dir.mkdir(parents=True, exist_ok=True)
            grid_df.to_csv(
                target_dir / f"training_oof_threshold_grid_{model_name.lower()}.csv",
                index=False
            )

        opt_f1 = grid_df.loc[grid_df["f1_score"].idxmax()].to_dict()
        opt_f2 = grid_df.loc[grid_df["f2_score"].idxmax()].to_dict()
        opt_mcc = grid_df.loc[grid_df["mcc"].idxmax()].to_dict()
        opt_cost = grid_df.loc[grid_df["enterprise_cost"].idxmin()].to_dict()

        optimization_summary[model_name] = {
            "validation_sample_N": len(df_oof),
            "validation_events": int(np.sum(y_true)),
            "validation_prevalence": float(np.mean(y_true)),
            "optimal_f1": opt_f1,
            "optimal_f2": opt_f2,
            "optimal_mcc": opt_mcc,
            "optimal_enterprise_cost": opt_cost
        }

    return optimization_summary


def analyze_fold_level_stability(
    filepath: Path = TRAINING_OOF_FILE,
    write_diagnostics: bool = False,
    output_dir: Optional[Path] = None
) -> pd.DataFrame:

    if not filepath.exists():
        from src.machine_learning.chronological_cv import generate_training_chronological_oof
        df_oof = generate_training_chronological_oof()
    else:
        df_oof = pd.read_csv(filepath)

    thresholds = np.linspace(0.01, 0.30, 100)

    models = {
        "Model_B2_Macro": "pred_prob_b2_macro",
        "Model_B4_Firth": "pred_prob_b4_firth",
        "Model_B6_ElasticNet": "pred_prob_b6_elasticnet",
        "Model_B7_XGBoost": "pred_prob_b7_xgboost"
    }

    fold_records = []

    for fname in sorted(df_oof["fold"].unique()):
        sub_f = df_oof[df_oof["fold"] == fname]
        y_f = sub_f["actual_entry"].values
        val_yr = int(sub_f["year"].iloc[0])

        for m_name, p_col in models.items():
            p_f = sub_f[p_col].values

            grid_f = evaluate_threshold_grid(
                y_f, p_f, thresholds=thresholds
            )

            best_f1_row = grid_f.loc[grid_f["f1_score"].idxmax()]
            best_f2_row = grid_f.loc[grid_f["f2_score"].idxmax()]

            fold_records.append({
                "Model": m_name,
                "Fold_ID": fname,
                "Validation_Year": val_yr,
                "Fold_Observations_N": len(sub_f),
                "Fold_Entry_Events_N": int(np.sum(y_f)),
                "Fold_Prevalence": float(np.mean(y_f)),
                "Opt_F1_Threshold": float(best_f1_row["threshold"]),
                "Opt_F1_Score": float(best_f1_row["f1_score"]),
                "Opt_F1_Precision": float(best_f1_row["precision"]),
                "Opt_F1_Recall": float(best_f1_row["recall"]),
                "Opt_F2_Threshold": float(best_f2_row["threshold"]),
                "Opt_F2_Score": float(best_f2_row["f2_score"]),
                "Opt_F2_Precision": float(best_f2_row["precision"]),
                "Opt_F2_Recall": float(best_f2_row["recall"])
            })

    df_fold_stab = pd.DataFrame(fold_records)

    if write_diagnostics:
        target_dir = Path(output_dir) if output_dir is not None else DECISION_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        df_fold_stab.to_csv(
            target_dir / "fold_level_threshold_stability.csv",
            index=False
        )

    return df_fold_stab


def freeze_threshold_selection(
    training_summary: Dict[str, Any],
    filepath_oof: Path = TRAINING_OOF_FILE,
    artifact_path: Path = FROZEN_ARTIFACT_FILE,
    overwrite: bool = False
) -> Dict[str, Any]:

    target_path = Path(artifact_path)
    if target_path.exists() and not overwrite:
        raise FileExistsError(
            f"Frozen artifact already exists at: {target_path}. "
            "Pass overwrite=True to explicitly overwrite."
        )

    data_hash = compute_file_sha256(filepath_oof)

    artifact = {
        "artifact_metadata": {
            "artifact_name": "frozen_threshold_selection",
            "version": "2.0.0",
            "previous_version": "1.0.0",
            "created_timestamp_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
            ),
            "evaluation_principle": (
                "Strictly Leakage-Free (Nested Chronological CV: "
                "Outer 2015-2018, Inner for Hyperparameters)"
            ),
            "validation_window": "2015-2018 Expanding Chronological Folds",
            "validation_dataset": str(filepath_oof.name),
            "validation_data_sha256": data_hash,
            "test_set_isolation": "Preserved 100% Untouched (2019-2024)",
            "primary_selection_rationale": (
                "For balanced research benchmarks, Max F1 is reported. "
                "For industrial/policy opportunity detection, Max F2 is frozen "
                "to reflect asymmetric costs where missing high-tech entry "
                "is costlier than a false alarm."
            )
        },
        "selected_thresholds": {
            model: {
                "frozen_threshold_f1": summary["optimal_f1"]["threshold"],
                "training_oof_f1": summary["optimal_f1"]["f1_score"],
                "training_oof_precision_at_f1": summary["optimal_f1"]["precision"],
                "training_oof_recall_at_f1": summary["optimal_f1"]["recall"],
                "frozen_threshold_f2": summary["optimal_f2"]["threshold"],
                "training_oof_f2": summary["optimal_f2"]["f2_score"],
                "training_oof_precision_at_f2": summary["optimal_f2"]["precision"],
                "training_oof_recall_at_f2": summary["optimal_f2"]["recall"],
                "validation_n": summary["validation_sample_N"],
                "validation_events": summary["validation_events"]
            }
            for model, summary in training_summary.items()
        }
    }

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)

    return artifact


def evaluate_untouched_test_set(
    test_filepath: Path = TEST_PREDICTIONS_FILE,
    artifact_path: Optional[Path] = None,
    frozen_artifact_path: Optional[Path] = None,
    write_outputs: bool = False,
    output_dir: Optional[Path] = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:

    if frozen_artifact_path is not None:
        target_artifact = Path(frozen_artifact_path)
    elif artifact_path is not None:
        target_artifact = Path(artifact_path)
    else:
        target_artifact = FROZEN_ARTIFACT_FILE

    if not test_filepath.exists():
        from src.machine_learning.chronological_cv import generate_untouched_test_predictions
        df_te = generate_untouched_test_predictions()
    else:
        df_te = pd.read_csv(test_filepath)

    with open(target_artifact, "r", encoding="utf-8") as f:
        artifact = json.load(f)

    frozen = artifact["selected_thresholds"]
    y_test = df_te["actual_entry"].values

    models = {
        "Model_B2_Macro": "pred_prob_b2_macro",
        "Model_B4_Firth": "pred_prob_b4_firth",
        "Model_B6_ElasticNet": "pred_prob_b6_elasticnet",
        "Model_B7_XGBoost": "pred_prob_b7_xgboost"
    }

    official_test_records = []
    leakage_comparison_records = []

    historical_leaked_thresholds = {
        "Model_B2_Macro": 0.0788,
        "Model_B4_Firth": 0.0788,
        "Model_B6_ElasticNet": 0.0493,
        "Model_B7_XGBoost": 0.0297
    }

    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        brier_score_loss
    )

    for m_name, p_col in models.items():
        p_te = df_te[p_col].values
        tau_f1 = frozen[m_name]["frozen_threshold_f1"]
        tau_f2 = frozen[m_name]["frozen_threshold_f2"]
        tau_leaked = historical_leaked_thresholds[m_name]

        auc = float(roc_auc_score(y_test, p_te))
        pr = float(average_precision_score(y_test, p_te))
        brier = float(brier_score_loss(y_test, p_te))

        res_f1 = compute_classification_metrics(y_test, p_te, tau_f1)
        res_f2 = compute_classification_metrics(y_test, p_te, tau_f2)
        res_leaked = compute_classification_metrics(y_test, p_te, tau_leaked)

        official_test_records.append({
            "Model": m_name,
            "Test_Observations_N": len(y_test),
            "Test_Entry_Events_N": int(np.sum(y_test)),
            "Test_Prevalence": float(np.mean(y_test)),
            "Test_ROC_AUC": round(auc, 4),
            "Test_PR_AUC": round(pr, 4),
            "Test_Brier_Score": round(brier, 4),
            "Frozen_F1_Threshold": tau_f1,
            "Test_Precision_at_F1": res_f1["precision"],
            "Test_Recall_at_F1": res_f1["recall"],
            "Test_F1_Score": res_f1["f1_score"],
            "Test_TP_at_F1": res_f1["tp"],
            "Test_FP_at_F1": res_f1["fp"],
            "Frozen_F2_Threshold": tau_f2,
            "Test_Precision_at_F2": res_f2["precision"],
            "Test_Recall_at_F2": res_f2["recall"],
            "Test_F2_Score": res_f2["f2_score"],
            "Test_TP_at_F2": res_f2["tp"],
            "Test_FP_at_F2": res_f2["fp"]
        })

        leakage_comparison_records.extend([
            {
                "Model": m_name,
                "Evaluation_Type": "Flawed_Leaked_Test_Tuned",
                "Threshold_Source": "2019-2024 Test Set (Snooping)",
                "Applied_Threshold": tau_leaked,
                "Test_Precision": res_leaked["precision"],
                "Test_Recall": res_leaked["recall"],
                "Test_F1_Score": res_leaked["f1_score"],
                "Test_F2_Score": res_leaked["f2_score"],
                "True_Positives": res_leaked["tp"],
                "False_Positives": res_leaked["fp"],
                "Methodological_Validity": "INVALID (Data Leakage / Over-Optimistic)"
            },
            {
                "Model": m_name,
                "Evaluation_Type": "Corrected_Frozen_Training_F1",
                "Threshold_Source": "2015-2018 Training OOF (Max F1)",
                "Applied_Threshold": tau_f1,
                "Test_Precision": res_f1["precision"],
                "Test_Recall": res_f1["recall"],
                "Test_F1_Score": res_f1["f1_score"],
                "Test_F2_Score": res_f1["f2_score"],
                "True_Positives": res_f1["tp"],
                "False_Positives": res_f1["fp"],
                "Methodological_Validity": "VALID (Leakage-Free)"
            },
            {
                "Model": m_name,
                "Evaluation_Type": "Corrected_Frozen_Training_F2",
                "Threshold_Source": "2015-2018 Training OOF (Max F2)",
                "Applied_Threshold": tau_f2,
                "Test_Precision": res_f2["precision"],
                "Test_Recall": res_f2["recall"],
                "Test_F1_Score": res_f2["f1_score"],
                "Test_F2_Score": res_f2["f2_score"],
                "True_Positives": res_f2["tp"],
                "False_Positives": res_f2["fp"],
                "Methodological_Validity": "VALID (Leakage-Free)"
            }
        ])

    df_official = pd.DataFrame(official_test_records)
    df_leakage = pd.DataFrame(leakage_comparison_records)

    target_dir = Path(output_dir) if output_dir is not None else DECISION_DIR

    if write_outputs:
        target_dir.mkdir(parents=True, exist_ok=True)
        df_official.to_csv(
            target_dir / "test_evaluation_frozen_thresholds.csv",
            index=False
        )
        df_leakage.to_csv(
            target_dir / "threshold_leakage_audit_comparison.csv",
            index=False
        )

    v1_artifact = ARTIFACTS_DIR / "threshold_selection_v1.json"

    if v1_artifact.exists():
        with open(v1_artifact, "r", encoding="utf-8") as f:
            v1_data = json.load(f)["selected_thresholds"]

        comp_records = []

        for m_name in models.keys():
            v1_spec = v1_data.get(m_name, {})
            v2_spec = frozen.get(m_name, {})

            v1_tau_f1 = v1_spec.get("frozen_threshold_f1", 0.0)
            v2_tau_f1 = v2_spec.get("frozen_threshold_f1", 0.0)
            v1_tau_f2 = v1_spec.get("frozen_threshold_f2", 0.0)
            v2_tau_f2 = v2_spec.get("frozen_threshold_f2", 0.0)

            p_te = df_te[models[m_name]].values

            m_v1_f1 = compute_classification_metrics(y_test, p_te, v1_tau_f1)
            m_v2_f1 = compute_classification_metrics(y_test, p_te, v2_tau_f1)
            m_v1_f2 = compute_classification_metrics(y_test, p_te, v1_tau_f2)
            m_v2_f2 = compute_classification_metrics(y_test, p_te, v2_tau_f2)

            comp_records.append({
                "Model": m_name,
                "V1_Frozen_F1_Thresh": v1_tau_f1,
                "V2_Nested_F1_Thresh": v2_tau_f1,
                "Delta_F1_Thresh": round(v2_tau_f1 - v1_tau_f1, 6),
                "V1_Test_Recall_F1": m_v1_f1["recall"],
                "V2_Test_Recall_F1": m_v2_f1["recall"],
                "V1_Test_Precision_F1": m_v1_f1["precision"],
                "V2_Test_Precision_F1": m_v2_f1["precision"],
                "V1_Frozen_F2_Thresh": v1_tau_f2,
                "V2_Nested_F2_Thresh": v2_tau_f2,
                "Delta_F2_Thresh": round(v2_tau_f2 - v1_tau_f2, 6),
                "V1_Test_Recall_F2": m_v1_f2["recall"],
                "V2_Test_Recall_F2": m_v2_f2["recall"],
                "V1_Test_Precision_F2": m_v1_f2["precision"],
                "V2_Test_Precision_F2": m_v2_f2["precision"]
            })

        df_v1_v2 = pd.DataFrame(comp_records)

        if write_outputs:
            df_v1_v2.to_csv(
                target_dir / "nested_vs_v1_threshold_comparison.csv",
                index=False
            )

    return df_official, df_leakage


def evaluate_frozen_thresholds(
    test_filepath: Path = TEST_PREDICTIONS_FILE,
    artifact_path: Optional[Path] = None,
    frozen_artifact_path: Optional[Path] = None,
    write_outputs: bool = False,
    output_dir: Optional[Path] = None
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Perform strictly read-only evaluation of untouched test predictions using
    existing frozen research thresholds.

    Evaluates holdout performance and leakage audit comparisons without recalibrating
    thresholds, without regenerating artifacts, and without mutating any files on disk.

    Parameters
    ----------
    test_filepath : Path, default TEST_PREDICTIONS_FILE
        Path to the untouched test predictions CSV (2019-2024 holdout).
    artifact_path : Optional[Path], default None
        Path to the frozen threshold JSON artifact.
    frozen_artifact_path : Optional[Path], default None
        Alias for artifact_path.
    write_outputs : bool, default False
        Whether to export evaluation CSVs. Default is False (strictly read-only).
    output_dir : Optional[Path], default None
        Target directory for CSV exports if write_outputs=True.

    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]
        - df_official: Official test evaluation metrics across models.
        - df_leakage: Methodological leakage comparison audit.
        - summary: Model-keyed dictionary matching consumer expectations for Stage 3 reporting.
    """
    if frozen_artifact_path is not None:
        target_artifact = Path(frozen_artifact_path)
    elif artifact_path is not None:
        target_artifact = Path(artifact_path)
    else:
        target_artifact = FROZEN_ARTIFACT_FILE

    df_official, df_leakage = evaluate_untouched_test_set(
        test_filepath=test_filepath,
        artifact_path=target_artifact,
        write_outputs=write_outputs,
        output_dir=output_dir
    )

    with open(target_artifact, "r", encoding="utf-8") as f:
        artifact_data = json.load(f)
    frozen_thresholds = artifact_data.get("selected_thresholds", {})

    models = [
        "Model_B2_Macro",
        "Model_B4_Firth",
        "Model_B6_ElasticNet",
        "Model_B7_XGBoost"
    ]

    summary = {}
    for m_name in models:
        row = df_official[df_official["Model"] == m_name]
        m_frozen = frozen_thresholds.get(m_name, {})

        tau_f1 = float(m_frozen.get("frozen_threshold_f1", 0.0))
        tau_f2 = float(m_frozen.get("frozen_threshold_f2", 0.0))

        if not row.empty:
            f1_score = float(row["Test_F1_Score"].iloc[0])
            prec_f1 = float(row["Test_Precision_at_F1"].iloc[0])
            recall_f1 = float(row["Test_Recall_at_F1"].iloc[0])
            f2_score = float(row["Test_F2_Score"].iloc[0])
            prec_f2 = float(row["Test_Precision_at_F2"].iloc[0])
            recall_f2 = float(row["Test_Recall_at_F2"].iloc[0])
            obs_n = int(row["Test_Observations_N"].iloc[0])
            events_n = int(row["Test_Entry_Events_N"].iloc[0])
            prev = float(row["Test_Prevalence"].iloc[0])
        else:
            f1_score = prec_f1 = recall_f1 = f2_score = prec_f2 = recall_f2 = prev = 0.0
            obs_n = events_n = 0

        summary[m_name] = {
            "validation_sample_N": obs_n,
            "validation_events": events_n,
            "validation_prevalence": prev,
            "optimal_f1": {
                "threshold": tau_f1,
                "f1_score": f1_score,
                "precision": prec_f1,
                "recall": recall_f1
            },
            "optimal_f2": {
                "threshold": tau_f2,
                "f2_score": f2_score,
                "precision": prec_f2,
                "recall": recall_f2
            },
            "frozen_threshold_f1": tau_f1,
            "frozen_threshold_f2": tau_f2,
            "test_f1_score": f1_score,
            "test_recall_at_f1": recall_f1,
            "test_precision_at_f1": prec_f1
        }

    return df_official, df_leakage, summary


def run_complete_threshold_pipeline(
    recalibrate: bool = True,
    overwrite_frozen: bool = False,
    write_outputs: bool = False,
    output_dir: Optional[Path] = None
) -> Dict[str, Any]:

    if recalibrate:
        print(
            "--- [Step 1/4] Optimizing Thresholds on Training-Only OOF Predictions (2015-2018) ---"
        )
        training_summary = optimize_threshold_on_training_oof(
            write_diagnostics=write_outputs,
            output_dir=output_dir
        )

        print("--- [Step 2/4] Evaluating Fold-Level Threshold Stability (Folds 1-4) ---")
        df_stability = analyze_fold_level_stability(
            write_diagnostics=write_outputs,
            output_dir=output_dir
        )

        print("--- [Step 3/4] Freezing Selected Thresholds to Machine-Readable Artifact ---")
        artifact = freeze_threshold_selection(
            training_summary,
            overwrite=overwrite_frozen
        )
    else:
        training_summary = {}
        df_stability = pd.DataFrame()
        with open(FROZEN_ARTIFACT_FILE, "r", encoding="utf-8") as f:
            artifact = json.load(f)

    print(
        "--- [Step 4/4] Evaluating Untouched Test Set (2019-2024) Using Frozen Thresholds ---"
    )
    df_official, df_leakage = evaluate_untouched_test_set(
        write_outputs=write_outputs,
        output_dir=output_dir
    )

    print("Pipeline Execution Completed Successfully.")

    return {
        "training_summary": training_summary,
        "stability_df": df_stability,
        "frozen_artifact": artifact,
        "official_test_results": df_official,
        "leakage_comparison": df_leakage
    }


def run_threshold_optimization(recalibrate: bool = False) -> Dict[str, Any]:
    """
    Standard entry point for threshold optimization and evaluation.

    By default (recalibrate=False), executes strictly read-only evaluation of existing
    frozen research thresholds on the holdout test set with zero filesystem mutations.

    If recalibrate=True, executes the training OOF threshold optimization workflow.
    """
    if recalibrate:
        return optimize_threshold_on_training_oof()

    _, _, summary = evaluate_frozen_thresholds(write_outputs=False)
    return summary


if __name__ == "__main__":
    results = evaluate_frozen_thresholds(write_outputs=False)