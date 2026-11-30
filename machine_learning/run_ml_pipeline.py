import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
from pathlib import Path
import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
ROOT_DIR = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parent.parent))
RESULTS_DIR = Path(os.environ.get('RESULTS_DIR', ROOT_DIR / 'results'))
DATA_FILE = next((p for p in [RESULTS_DIR / 'models' / 'layer_b_at_risk_complete.csv', RESULTS_DIR / 'archive' / 'week5' / 'panels' / 'layer_b_at_risk_complete.csv', RESULTS_DIR / 'week5' / 'panels' / 'layer_b_at_risk_complete.csv'] if p.exists()), RESULTS_DIR / 'models' / 'layer_b_at_risk_complete.csv')
if not DATA_FILE.exists():
    DATA_FILE = ROOT_DIR / 'data' / 'processed' / 'layer_b' / 'layer_b_target_panel.csv'
OUT_DIR = RESULTS_DIR / 'machine_learning'

def run_ml_pipeline():
    if not DATA_FILE.exists():
        print(f'Missing required input file: {DATA_FILE}')
        print('Please run scripts/build_panel.py first.')
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print('--- [1/5] Loading Data for Improved ML Pipeline ---', flush=True)
    df = pd.read_csv(DATA_FILE)
    if 'capability_lag2' in df.columns:
        df = df[df['capability_lag2'] == 0.0].copy()
    df = df.dropna(subset=['product_entry', 'lagged_density', 'rd_expenditure_lag2']).copy()
    df = df[df['gdp_current_usd_lag2'] > 0].copy()
    df['log_gdp'] = np.log(df['gdp_current_usd_lag2'])
    df['rd'] = df['rd_expenditure_lag2']
    df['density'] = df['lagged_density']
    df['openness'] = df['trade_openness_lag2']
    df['inter'] = df['density'] * df['rd']
    features = ['density', 'rd', 'inter', 'log_gdp', 'openness']
    X = df[features].values.astype(float)
    y = df['product_entry'].values.astype(int)
    groups = df['country'].values
    unique_groups = np.unique(groups)
    base_prevalence = float(y.mean())
    print(f'Data ready. N={len(df):,}, Entry Events={int(y.sum()):,} (Base Rate={base_prevalence * 100:.3f}%), Groups={len(unique_groups)}', flush=True)
    models = {'Logistic_Regression_Standard': LogisticRegression(max_iter=1000, random_state=42), 'Logistic_Regression_Balanced': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42), 'Random_Forest': RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=1), 'XGBoost_Baseline': XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, eval_metric='logloss', random_state=42, n_jobs=1), 'XGBoost_Regularized': XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03, colsample_bytree=0.8, eval_metric='logloss', random_state=42, n_jobs=1)}
    print('\n--- [2/5] Running Grouped Leave-One-Country-Out (LOCO) CV ---', flush=True)
    oof_preds = {mname: np.zeros(len(y)) for mname in models}
    X_scaled_by_fold = {}
    for g in unique_groups:
        train_idx = groups != g
        test_idx = groups == g
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X[train_idx])
        X_te_sc = scaler.transform(X[test_idx])
        X_scaled_by_fold[g] = (X_tr_sc, X_te_sc)
    for mname, model in models.items():
        print(f'  Fitting {mname} across 18 folds...', flush=True)
        for g in unique_groups:
            train_idx = groups != g
            test_idx = groups == g
            if 'Logistic' in mname:
                X_tr, X_te = X_scaled_by_fold[g]
                model.fit(X_tr, y[train_idx])
                oof_preds[mname][test_idx] = model.predict_proba(X_te)[:, 1]
            else:
                model.fit(X[train_idx], y[train_idx])
                oof_preds[mname][test_idx] = model.predict_proba(X[test_idx])[:, 1]
    df_oof = df[['country', 'product_code', 'year']].copy()
    df_oof['observed_entry'] = y
    for mname, preds in oof_preds.items():
        df_oof[f'prob_{mname}'] = np.round(preds, 5)
    oof_csv = OUT_DIR / 'ml_oof_predictions.csv'
    df_oof.to_csv(oof_csv, index=False)
    print(f'\nSaved reproducible out-of-fold predictions to {oof_csv}', flush=True)
    print('\n--- [3/5] Computing Performance Metrics & Baselines ---', flush=True)
    metric_records = []
    for mname, preds in oof_preds.items():
        roc = roc_auc_score(y, preds)
        pr = average_precision_score(y, preds)
        brier = brier_score_loss(y, preds)
        pr_lift = pr / base_prevalence
        metric_records.append({'Model': mname, 'Validation_Design': '18-Fold Grouped Leave-One-Country-Out (LOCO)', 'Prevalence_Base_Rate': round(base_prevalence, 4), 'ROC_AUC': round(roc, 4), 'PR_AUC': round(pr, 4), 'PR_AUC_Lift_vs_Baseline': round(pr_lift, 2), 'Brier_Score': round(brier, 4), 'Calibration_Assessment': 'Well calibrated (Brier < 0.05)' if brier < 0.05 else 'Imbalanced probability spread', 'Discrimination_Assessment': 'Strong discrimination (ROC > 0.70)' if roc > 0.7 else 'Moderate discrimination' if roc > 0.6 else 'Weak/Overfit'})
    df_metrics = pd.DataFrame(metric_records)
    metrics_csv = OUT_DIR / 'ml_metrics.csv'
    df_metrics.to_csv(metrics_csv, index=False)
    print(f'Saved verified ML metrics to {metrics_csv}', flush=True)
    print('\n--- [4/5] Computing Out-of-Fold SHAP for XGBoost Baseline ---', flush=True)
    oof_shap_matrix = np.zeros_like(X)
    xgb_base = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, eval_metric='logloss', random_state=42, n_jobs=1)
    for g in unique_groups:
        train_idx = groups != g
        test_idx = groups == g
        xgb_base.fit(X[train_idx], y[train_idx])
        explainer = shap.TreeExplainer(xgb_base)
        oof_shap_matrix[test_idx] = explainer.shap_values(X[test_idx])
    mean_abs_oof_shap = np.mean(np.abs(oof_shap_matrix), axis=0)
    xgb_full = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, eval_metric='logloss', random_state=42, n_jobs=1)
    xgb_full.fit(X, y)
    full_expl = shap.TreeExplainer(xgb_full)
    full_shap = full_expl.shap_values(X)
    mean_abs_full_shap = np.mean(np.abs(full_shap), axis=0)
    country_shap_records = []
    for g in unique_groups:
        c_mask = groups == g
        c_shap = np.mean(np.abs(oof_shap_matrix[c_mask]), axis=0)
        row = {'Country': g, 'Observations': int(c_mask.sum()), 'Events': int(y[c_mask].sum())}
        for feat_idx, feat_name in enumerate(features):
            row[f'SHAP_{feat_name}'] = round(float(c_shap[feat_idx]), 4)
        country_shap_records.append(row)
    df_country_shap = pd.DataFrame(country_shap_records)
    country_shap_csv = OUT_DIR / 'ml_oof_shap_by_country.csv'
    df_country_shap.to_csv(country_shap_csv, index=False)
    df_shap_summary = pd.DataFrame({'Feature': features, 'Out_Of_Fold_Mean_Abs_SHAP': np.round(mean_abs_oof_shap, 4), 'Full_Sample_InSample_SHAP': np.round(mean_abs_full_shap, 4), 'Overfit_Discrepancy': np.round(mean_abs_full_shap - mean_abs_oof_shap, 4), 'Cross_Country_SHAP_Std': np.round(df_country_shap[[f'SHAP_{f}' for f in features]].std().values, 4)}).sort_values(by='Out_Of_Fold_Mean_Abs_SHAP', ascending=False).reset_index(drop=True)
    shap_summary_csv = OUT_DIR / 'ml_oof_shap_summary.csv'
    df_shap_summary.to_csv(shap_summary_csv, index=False)
    print(f'Saved verified SHAP summary to {shap_summary_csv}', flush=True)
    print('\n--- [5/5] ML Pipeline Complete! ---', flush=True)
    print('\n=== Verified Out-of-Fold Performance Metrics ===')
    print(df_metrics[['Model', 'ROC_AUC', 'PR_AUC', 'PR_AUC_Lift_vs_Baseline', 'Brier_Score']].to_string())
    print('\n=== Out-of-Fold SHAP vs In-Sample SHAP Comparison ===')
    print(df_shap_summary[['Feature', 'Out_Of_Fold_Mean_Abs_SHAP', 'Full_Sample_InSample_SHAP', 'Overfit_Discrepancy']].to_string())
if __name__ == '__main__':
    run_ml_pipeline()
