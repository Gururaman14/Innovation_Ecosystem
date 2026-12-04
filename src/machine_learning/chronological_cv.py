import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from config import LAYER_B_PANEL, RESULTS_DIR
from src.econometrics.firth_logit import fit_firth_logit

warnings.filterwarnings('ignore', category=FutureWarning)

ML_DIR = RESULTS_DIR / "machine_learning"
ML_DIR.mkdir(parents=True, exist_ok=True)


def load_layer_b_features(filepath=LAYER_B_PANEL, repository=None, df=None):
    if df is not None:
        df = df.copy()
    elif filepath != LAYER_B_PANEL or repository is None:
        df = pd.read_csv(filepath, dtype={'product_code': str})
        if 'product_code' in df.columns:
            df['product_code'] = df['product_code'].astype(str).str.zfill(4)
    elif hasattr(type(repository), "get_layer_b_at_risk_complete"):
        df = repository.get_layer_b_at_risk_complete()
    else:
        df = repository.get_layer_b_target_panel()

    if 'capability_lag2' in df.columns:
        df = df[df['capability_lag2'] == 0.0].copy()

    df = df.dropna(subset=['product_entry', 'lagged_density', 'rd_expenditure_lag2']).copy()
    df = df[df['gdp_current_usd_lag2'] > 0].copy().reset_index(drop=True)

    df['log_gdp'] = np.log(df['gdp_current_usd_lag2'])
    df['rd'] = df['rd_expenditure_lag2']
    df['density'] = df['lagged_density']
    df['openness'] = df['trade_openness_lag2']
    df['inter'] = df['density'] * df['rd']

    df['fdi'] = df['fdi_lag2']
    df['broadband'] = df['fixed_broadband_lag2']
    df['hightech_share'] = df['hightech_exports_lag2']
    df['internet_users'] = df['internet_users_lag2']
    df['log_pop'] = np.log(df['population_total_lag2'])
    df['log_scipub'] = np.log1p(df['scientific_publications_lag2'])

    base = ['density', 'rd', 'inter', 'log_gdp', 'openness']
    expanded = base + ['fdi', 'broadband', 'hightech_share', 'internet_users', 'log_pop', 'log_scipub']

    return df, base, expanded

def tune_b6_nested(df, features):
    years = sorted(df['year'].unique())
    val_years = [y for y in years if y >= 2014]
    if not val_years:
        return (1.0, 0.3), 0.0

    candidates = [(c, l1) for c in [0.1, 0.5, 1.0, 5.0, 10.0] for l1 in [0.1, 0.3, 0.5, 0.7]]
    best_score, best_params = -1.0, (1.0, 0.3)

    for c, l1 in candidates:
        scores = []
        for year in val_years:
            train = df['year'] < year
            valid = df['year'] == year
            y_train = df.loc[train, 'product_entry'].values.astype(int)
            y_valid = df.loc[valid, 'product_entry'].values.astype(int)

            if len(y_valid) == 0 or y_valid.sum() == 0:
                continue

            scaler = StandardScaler()
            X_train = scaler.fit_transform(df.loc[train, features].values)
            X_valid = scaler.transform(df.loc[valid, features].values)

            model = LogisticRegression(penalty='elasticnet', solver='saga', C=c, l1_ratio=l1, max_iter=2500, tol=1e-3, random_state=42)
            model.fit(X_train, y_train)
            scores.append(average_precision_score(y_valid, model.predict_proba(X_valid)[:, 1]))

        if scores and np.mean(scores) > best_score:
            best_score, best_params = float(np.mean(scores)), (c, l1)

    return best_params, best_score

def tune_b7_nested(df, features):
    years = sorted(df['year'].unique())
    val_years = [y for y in years if y >= 2014]

    candidates = [
        {"max_depth": 2, "learning_rate": 0.03, "n_estimators": 50},
        {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 50},
        {"max_depth": 2, "learning_rate": 0.03, "n_estimators": 100},
        {"max_depth": 3, "learning_rate": 0.03, "n_estimators": 50},
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 50},
        {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 100}
    ]

    if not val_years:
        return candidates[0], 0.0

    best_score, best_params = -1.0, candidates[0]

    for params in candidates:
        scores = []
        for year in val_years:
            train = df['year'] < year
            valid = df['year'] == year
            y_train = df.loc[train, 'product_entry'].values.astype(int)
            y_valid = df.loc[valid, 'product_entry'].values.astype(int)

            if len(y_valid) == 0 or y_valid.sum() == 0:
                continue

            model = xgb.XGBClassifier(**params, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, eval_metric="logloss", random_state=42, n_jobs=1)
            model.fit(df.loc[train, features].values, y_train)
            scores.append(average_precision_score(y_valid, model.predict_proba(df.loc[valid, features].values)[:, 1]))

        if scores and np.mean(scores) > best_score:
            best_score, best_params = float(np.mean(scores)), params

    return best_params, best_score

_MODEL_PRED_COLS: Dict[str, str] = {
    "Model_B2_Macro": "pred_prob_b2_macro",
    "Model_B4_Firth": "pred_prob_b4_firth",
    "Model_B6_ElasticNet": "pred_prob_b6_elasticnet",
    "Model_B7_XGBoost": "pred_prob_b7_xgboost",
}


def _compute_split_metrics(df_split: pd.DataFrame, split_type: str, validation_design: str, config_by_model: Optional[Dict[str, Dict[str, Any]]] = None) -> pd.DataFrame:
    y_true = df_split["actual_entry"].values.astype(int)
    n_obs = int(len(y_true))
    n_events = int(y_true.sum())
    prevalence = float(n_events / n_obs) if n_obs > 0 else 0.0
    rows: List[Dict[str, Any]] = []
    for model_name, prob_col in _MODEL_PRED_COLS.items():
        probs = np.clip(df_split[prob_col].values.astype(float), 1e-12, 1.0 - 1e-12)
        has_both = len(np.unique(y_true)) > 1
        rows.append({
            "split_type": split_type,
            "model_name": model_name,
            "validation_design": validation_design,
            "n_obs": n_obs,
            "n_events": n_events,
            "prevalence": prevalence,
            "roc_auc": round(float(roc_auc_score(y_true, probs)), 6) if has_both else 0.5,
            "pr_auc": round(float(average_precision_score(y_true, probs)), 6) if n_events > 0 else 0.0,
            "brier_score": round(float(brier_score_loss(y_true, probs)), 6),
            "log_loss": round(float(log_loss(y_true, probs, labels=[0, 1])), 6),
            "config_json": json.dumps((config_by_model or {}).get(model_name, {}), sort_keys=True),
        })
    return pd.DataFrame(rows)

def _rank_importance_rows(model_name: str, feature_names: List[str], values: np.ndarray, importance_type: str) -> List[Dict[str, Any]]:
    pairs = sorted(zip(feature_names, [float(v) for v in values]), key=lambda x: (-abs(x[1]), x[0]))
    return [
        {"model_name": model_name, "feature_name": feat, "importance_type": importance_type, "importance_value": val, "rank_order": idx + 1}
        for idx, (feat, val) in enumerate(pairs)
    ]

def _compute_oof_bundle(df: pd.DataFrame, base: List[str], expanded: List[str], nested: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df_tr = df[df['year'] <= 2018].copy().reset_index(drop=True)
    folds = [
        ('Fold_1', list(range(2011, 2015)), 2015),
        ('Fold_2', list(range(2011, 2016)), 2016),
        ('Fold_3', list(range(2011, 2017)), 2017),
        ('Fold_4', list(range(2011, 2018)), 2018)
    ]
    records, hyper_logs = [], []

    for name, train_years, val_year in folds:
        train = df_tr['year'].isin(train_years)
        valid = df_tr['year'] == val_year
        if not train.any() or not valid.any():
            continue
        y_train = df_tr.loc[train, 'product_entry'].values.astype(int)
        y_valid = df_tr.loc[valid, 'product_entry'].values.astype(int)

        X_train = sm.add_constant(df_tr.loc[train, base].values, has_constant='add')
        X_valid = sm.add_constant(df_tr.loc[valid, base].values, has_constant='add')

        b2 = sm.GLM(y_train, X_train, family=sm.families.Binomial()).fit(disp=False)
        p_b2 = b2.predict(X_valid)

        beta, _, _ = fit_firth_logit(X_train, y_train)
        p_b4 = 1.0 / (1.0 + np.exp(-np.clip(X_valid @ beta, -30.0, 30.0)))

        scaler = StandardScaler()
        X_train_b6 = scaler.fit_transform(df_tr.loc[train, expanded].values)
        X_valid_b6 = scaler.transform(df_tr.loc[valid, expanded].values)

        if nested:
            params_b6, score_b6 = tune_b6_nested(df_tr.loc[train], expanded)
        else:
            params_b6, score_b6 = (10.0, 0.3), 0.0

        b6 = LogisticRegression(penalty='elasticnet', solver='saga', C=params_b6[0], l1_ratio=params_b6[1], max_iter=5000, tol=1e-4, random_state=42)
        b6.fit(X_train_b6, y_train)
        p_b6 = b6.predict_proba(X_valid_b6)[:, 1]

        if nested:
            params_b7, score_b7 = tune_b7_nested(df_tr.loc[train], expanded)
        else:
            params_b7, score_b7 = {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 100}, 0.0

        b7 = xgb.XGBClassifier(**params_b7, subsample=0.8, colsample_bytree=0.8, min_child_weight=1, reg_alpha=0.1, reg_lambda=1.0, eval_metric="logloss", random_state=42, n_jobs=1)
        b7.fit(df_tr.loc[train, expanded].values, y_train)
        p_b7 = b7.predict_proba(df_tr.loc[valid, expanded].values)[:, 1]

        hyper_logs.append({
            "Outer_Fold": name, "Validation_Year": val_year,
            "B6_Selected_C": params_b6[0], "B6_Selected_L1_Ratio": params_b6[1],
            "B6_Inner_Val_PR_AUC": round(score_b6, 4),
            "B7_Selected_Max_Depth": params_b7["max_depth"],
            "B7_Selected_LR": params_b7["learning_rate"],
            "B7_Selected_N_Est": params_b7["n_estimators"],
            "B7_Inner_Val_PR_AUC": round(score_b7, 4)
        })

        result = df_tr.loc[valid, ['country', 'year', 'product_code']].copy()
        result['fold'] = name
        result['actual_entry'] = y_valid
        result['pred_prob_b2_macro'] = np.round(p_b2, 6)
        result['pred_prob_b4_firth'] = np.round(p_b4, 6)
        result['pred_prob_b6_elasticnet'] = np.round(p_b6, 6)
        result['pred_prob_b7_xgboost'] = np.round(p_b7, 6).astype(float)
        records.append(result)

    if not records:
        raise ValueError("No valid training chronological OOF folds available (expected years 2015-2018).")
    return pd.concat(records, ignore_index=True), pd.DataFrame(hyper_logs)

def _compute_untouched_test_bundle(df: pd.DataFrame, base: List[str], expanded: List[str]) -> Tuple[pd.DataFrame, Dict[str, Any], pd.DataFrame]:
    train = df[df['year'] <= 2018].copy().reset_index(drop=True)
    test = df[df['year'] >= 2019].copy().reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError("Untouched chronological test split requires both year <= 2018 (train) and year >= 2019 (test).")

    y_train = train['product_entry'].values.astype(int)
    y_test = test['product_entry'].values.astype(int)

    X_train = sm.add_constant(train[base].values, has_constant='add')
    X_test = sm.add_constant(test[base].values, has_constant='add')

    b2 = sm.GLM(y_train, X_train, family=sm.families.Binomial()).fit(disp=False)
    p_b2 = b2.predict(X_test)

    beta, _, _ = fit_firth_logit(X_train, y_train)
    p_b4 = 1.0 / (1.0 + np.exp(-np.clip(X_test @ beta, -30.0, 30.0)))

    params_b6, _ = tune_b6_nested(train, expanded)
    scaler = StandardScaler()
    X_train_b6 = scaler.fit_transform(train[expanded].values)
    X_test_b6 = scaler.transform(test[expanded].values)

    b6 = LogisticRegression(penalty='elasticnet', solver='saga', C=params_b6[0], l1_ratio=params_b6[1], max_iter=5000, tol=1e-4, random_state=42)
    b6.fit(X_train_b6, y_train)
    p_b6 = b6.predict_proba(X_test_b6)[:, 1]

    params_b7, _ = tune_b7_nested(train, expanded)
    b7 = xgb.XGBClassifier(**params_b7, subsample=0.8, colsample_bytree=0.8, min_child_weight=1, reg_alpha=0.1, reg_lambda=1.0, eval_metric="logloss", random_state=42, n_jobs=1)
    b7.fit(train[expanded].values, y_train)
    p_b7 = b7.predict_proba(test[expanded].values)[:, 1]

    result = test[['country', 'year', 'product_code']].copy()
    result['actual_entry'] = y_test
    result['pred_prob_b2_macro'] = np.round(p_b2, 6)
    result['pred_prob_b4_firth'] = np.round(p_b4, 6)
    result['pred_prob_b6_elasticnet'] = np.round(p_b6, 6)
    result['pred_prob_b7_xgboost'] = np.round(p_b7, 6).astype(float)

    importance_rows = (
        _rank_importance_rows("Model_B2_Macro", base, np.abs(b2.params[1:]), "abs_logit_coef")
        + _rank_importance_rows("Model_B4_Firth", base, np.abs(beta[1:]), "abs_firth_coef")
        + _rank_importance_rows("Model_B6_ElasticNet", expanded, np.abs(b6.coef_[0]), "abs_standardized_coef")
        + _rank_importance_rows("Model_B7_XGBoost", expanded, b7.feature_importances_, "xgb_gain_importance")
    )
    configs = {
        "Model_B2_Macro": {"features": base},
        "Model_B4_Firth": {"features": base},
        "Model_B6_ElasticNet": {"features": expanded, "C": params_b6[0], "l1_ratio": params_b6[1]},
        "Model_B7_XGBoost": {"features": expanded, **params_b7},
    }
    return result, configs, pd.DataFrame(importance_rows)

def generate_training_chronological_oof(nested: bool = True, repository: Optional[Any] = None, filepath: Path = LAYER_B_PANEL, write_output: bool = True) -> pd.DataFrame:
    df, base, expanded = load_layer_b_features(filepath=filepath, repository=repository)
    oof, df_hyper = _compute_oof_bundle(df, base, expanded, nested=nested)
    if write_output:
        df_hyper.to_csv(ML_DIR / "nested_cv_hyperparameter_log.csv", index=False)
        oof.to_csv(ML_DIR / "training_chronological_oof_predictions.csv", index=False)
    return oof

def generate_untouched_test_predictions(repository: Optional[Any] = None, filepath: Path = LAYER_B_PANEL, write_output: bool = True) -> pd.DataFrame:
    df, base, expanded = load_layer_b_features(filepath=filepath, repository=repository)
    result, _, _ = _compute_untouched_test_bundle(df, base, expanded)
    if write_output:
        result.to_csv(ML_DIR / "test_predictions_untouched.csv", index=False)
    return result

def run_chronological_ml_workflow(nested: bool = True, repository: Optional[Any] = None, filepath: Path = LAYER_B_PANEL, write_output: bool = False, persist_db: bool = False, run_id: Optional[str] = None) -> Dict[str, Any]:
    df, base, expanded = load_layer_b_features(filepath=filepath, repository=repository)
    oof, df_hyper = _compute_oof_bundle(df, base, expanded, nested=nested)
    test, configs, df_imp = _compute_untouched_test_bundle(df, base, expanded)

    oof_metrics = _compute_split_metrics(oof, "oof", "2015-2018 Expanding Chronological Folds", configs)
    test_metrics = _compute_split_metrics(test, "test", "2019-2024 Untouched Chronological Holdout", configs)
    df_metrics = pd.concat([oof_metrics, test_metrics], ignore_index=True)

    oof_rows = oof.copy()
    oof_rows["split_type"] = "oof"
    test_rows = test.copy()
    test_rows["split_type"] = "test"
    test_rows["fold"] = None
    pred_cols = ["split_type", "country", "year", "product_code", "fold", "actual_entry", "pred_prob_b2_macro", "pred_prob_b4_firth", "pred_prob_b6_elasticnet", "pred_prob_b7_xgboost"]
    df_preds = pd.concat([oof_rows[pred_cols], test_rows[pred_cols]], ignore_index=True)

    df_cv_db = pd.DataFrame({
        "outer_fold": df_hyper["Outer_Fold"],
        "validation_year": df_hyper["Validation_Year"],
        "b6_selected_c": df_hyper["B6_Selected_C"],
        "b6_selected_l1_ratio": df_hyper["B6_Selected_L1_Ratio"],
        "b6_inner_val_pr_auc": df_hyper["B6_Inner_Val_PR_AUC"],
        "b7_selected_max_depth": df_hyper["B7_Selected_Max_Depth"],
        "b7_selected_lr": df_hyper["B7_Selected_LR"],
        "b7_selected_n_est": df_hyper["B7_Selected_N_Est"],
        "b7_inner_val_pr_auc": df_hyper["B7_Inner_Val_PR_AUC"],
    })

    if write_output:
        df_hyper.to_csv(ML_DIR / "nested_cv_hyperparameter_log.csv", index=False)
        oof.to_csv(ML_DIR / "training_chronological_oof_predictions.csv", index=False)
        test.to_csv(ML_DIR / "test_predictions_untouched.csv", index=False)

    if persist_db and repository is not None:
        src_meta = repository.get_dataset_metadata("layer_b_target_panel") if hasattr(type(repository), "get_dataset_metadata") else None
        b7_row = test_metrics[test_metrics["model_name"] == "Model_B7_XGBoost"].iloc[0]
        repository.save_analytics_bundle(
            stage_name="ml_chronological_cv",
            model_family="entry_prediction_suite",
            tables={
                "ml_cv_folds": df_cv_db,
                "ml_predictions": df_preds,
                "ml_model_metrics": df_metrics,
                "ml_feature_importance": df_imp,
            },
            run_id=run_id,
            source_dataset_id="layer_b_target_panel",
            source_version_id=src_meta.get("version_id") if isinstance(src_meta, dict) else None,
            source_checksum=src_meta.get("output_checksum") if isinstance(src_meta, dict) else None,
            config={"nested_cv": nested, "models": configs},
            metrics={"oof_n": len(oof), "test_n": len(test), "b7_test_roc_auc": float(b7_row["roc_auc"]), "b7_test_pr_auc": float(b7_row["pr_auc"])},
        )

    return {"oof_df": oof, "test_df": test, "cv_folds_df": df_cv_db, "metrics_df": df_metrics, "importance_df": df_imp, "configs": configs}

if __name__ == "__main__":
    print("Generating Nested Chronological Out-of-Fold Predictions (2015-2018)...")
    oof = generate_training_chronological_oof(nested=True)
    print(f"OOF Predictions Generated: N={len(oof)}, Positive Events={int(oof['actual_entry'].sum())}")

    print("Generating Untouched Test Predictions (2019-2024)...")
    test = generate_untouched_test_predictions()
    print(f"Test Predictions Generated: N={len(test)}, Positive Events={int(test['actual_entry'].sum())}")
