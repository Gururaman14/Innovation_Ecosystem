import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, fbeta_score, confusion_matrix, balanced_accuracy_score, roc_auc_score, average_precision_score, brier_score_loss
ROOT_DIR = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parent.parent))
RESULTS_DIR = Path(os.environ.get('RESULTS_DIR', ROOT_DIR / 'results'))
DATA_FILE = next((p for p in [RESULTS_DIR / 'models' / 'layer_b_at_risk_complete.csv', RESULTS_DIR / 'archive' / 'week5' / 'panels' / 'layer_b_at_risk_complete.csv', RESULTS_DIR / 'week5' / 'panels' / 'layer_b_at_risk_complete.csv'] if p.exists()), RESULTS_DIR / 'models' / 'layer_b_at_risk_complete.csv')
if not DATA_FILE.exists():
    DATA_FILE = ROOT_DIR / 'data' / 'processed' / 'layer_b' / 'layer_b_target_panel.csv'
OUT_DIR = RESULTS_DIR / 'machine_learning'

def run_nested_ml():
    if not DATA_FILE.exists():
        print(f'Missing required input file: {DATA_FILE}')
        print('Please run scripts/build_panel.py first.')
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print('=' * 80)
    print('  NESTED COUNTRY-GROUPED ML IMPROVEMENT PIPELINE')
    print('  LEAVE-ONE-COUNTRY-OUT (LOCO) CV WITH INNER OOF THRESHOLD & PARAMETER SELECTION')
    print('=' * 80)
    print('\n--- [1/5] Loading Panel Data and Verifying Observation Counts ---', flush=True)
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
    n_obs = len(y)
    n_pos = int(y.sum())
    n_neg = n_obs - n_pos
    prevalence = n_pos / n_obs
    print(f'Total Sample N: {n_obs:,}')
    print(f'Genuine Product-Entry Events: {n_pos:,} ({prevalence * 100:.3f}%)')
    print(f'Negative (Non-Entry) Events: {n_neg:,} ({(1 - prevalence) * 100:.3f}%)')
    print(f'Number of Held-Out Country Clusters: {len(unique_groups)}')
    print(f'Country List: {list(unique_groups)}')
    tau_grid = np.linspace(0.005, 0.9, 180)

    def evaluate_threshold_criteria(y_true, p_pred):
        preds_grid = (p_pred[None, :] >= tau_grid[:, None]).astype(int)
        tp = np.sum((preds_grid == 1) & (y_true[None, :] == 1), axis=1)
        fp = np.sum((preds_grid == 1) & (y_true[None, :] == 0), axis=1)
        fn = np.sum((preds_grid == 0) & (y_true[None, :] == 1), axis=1)
        tn = np.sum((preds_grid == 0) & (y_true[None, :] == 0), axis=1)
        prec = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=tp + fp > 0)
        rec = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=tp + fn > 0)
        spec = np.divide(tn, tn + fp, out=np.zeros_like(tn, dtype=float), where=tn + fp > 0)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec, dtype=float), where=prec + rec > 0)
        f2 = np.divide(5 * prec * rec, 4 * prec + rec, out=np.zeros_like(prec, dtype=float), where=4 * prec + rec > 0)
        youden = rec + spec - 1.0
        tau_f1 = tau_grid[np.argmax(f1)]
        tau_f2 = tau_grid[np.argmax(f2)]
        tau_youden = tau_grid[np.argmax(youden)]
        mask_50 = rec >= 0.5
        tau_rec50 = tau_grid[mask_50][-1] if np.any(mask_50) else tau_grid[np.argmax(rec)]
        mask_35 = rec >= 0.35
        tau_rec35 = tau_grid[mask_35][-1] if np.any(mask_35) else tau_grid[np.argmax(rec)]
        return {'tau_f1': float(tau_f1), 'tau_f2': float(tau_f2), 'tau_youden': float(tau_youden), 'tau_rec50': float(tau_rec50), 'tau_rec35': float(tau_rec35)}
    print('\n--- [2/5] Running Nested Grouped LOCO Cross-Validation across 18 Folds ---', flush=True)
    c_grid = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]
    oof_probs = {'Logistic_Standard_Baseline': np.zeros(n_obs), 'Logistic_Tuned_C': np.zeros(n_obs), 'Logistic_Balanced': np.zeros(n_obs), 'Random_Forest': np.zeros(n_obs), 'XGBoost_Regularized': np.zeros(n_obs)}
    fold_metadata = []
    preds_binary = {'Baseline_Always_Negative': np.zeros(n_obs, dtype=int), 'Logistic_Standard_Fixed050': np.zeros(n_obs, dtype=int), 'Logistic_Tuned_C_Fixed050': np.zeros(n_obs, dtype=int), 'Logistic_Balanced_Fixed050': np.zeros(n_obs, dtype=int), 'Random_Forest_Fixed050': np.zeros(n_obs, dtype=int), 'XGBoost_Regularized_Fixed050': np.zeros(n_obs, dtype=int), 'Logistic_Standard_Inner_F1': np.zeros(n_obs, dtype=int), 'Logistic_Standard_Inner_Rec50': np.zeros(n_obs, dtype=int), 'Logistic_Standard_Inner_Rec35': np.zeros(n_obs, dtype=int), 'Logistic_Standard_Inner_F2': np.zeros(n_obs, dtype=int), 'Logistic_Standard_Inner_Youden': np.zeros(n_obs, dtype=int), 'Logistic_Tuned_C_Inner_F1': np.zeros(n_obs, dtype=int), 'Logistic_Tuned_C_Inner_Rec50': np.zeros(n_obs, dtype=int), 'Logistic_Tuned_C_Inner_Rec35': np.zeros(n_obs, dtype=int), 'Logistic_Tuned_C_Inner_F2': np.zeros(n_obs, dtype=int), 'Logistic_Tuned_C_Inner_Youden': np.zeros(n_obs, dtype=int), 'Logistic_Balanced_Inner_F1': np.zeros(n_obs, dtype=int), 'Logistic_Balanced_Inner_Rec50': np.zeros(n_obs, dtype=int), 'Logistic_Balanced_Inner_Youden': np.zeros(n_obs, dtype=int), 'Random_Forest_Inner_F1': np.zeros(n_obs, dtype=int), 'Random_Forest_Inner_Rec50': np.zeros(n_obs, dtype=int), 'Random_Forest_Inner_Youden': np.zeros(n_obs, dtype=int), 'XGBoost_Regularized_Inner_F1': np.zeros(n_obs, dtype=int), 'XGBoost_Regularized_Inner_Rec50': np.zeros(n_obs, dtype=int), 'XGBoost_Regularized_Inner_Youden': np.zeros(n_obs, dtype=int)}
    for fold_idx, g_outer in enumerate(unique_groups, 1):
        outer_train_mask = groups != g_outer
        outer_test_mask = groups == g_outer
        X_tr_out = X[outer_train_mask]
        y_tr_out = y[outer_train_mask]
        groups_tr_out = groups[outer_train_mask]
        X_te_out = X[outer_test_mask]
        y_te_out = y[outer_test_mask]
        inner_groups = np.unique(groups_tr_out)
        print(f'  [Fold {fold_idx:2d}/18] Outer Held-Out Country: {g_outer:<3s} (N={len(y_te_out)}, Pos={int(y_te_out.sum())}) | Inner Training Countries: {len(inner_groups)}', flush=True)
        inner_p_std = np.zeros(len(y_tr_out))
        for g_in in inner_groups:
            in_tr = groups_tr_out != g_in
            in_val = groups_tr_out == g_in
            sc = StandardScaler()
            X_in_tr_sc = sc.fit_transform(X_tr_out[in_tr])
            X_in_val_sc = sc.transform(X_tr_out[in_val])
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
            clf.fit(X_in_tr_sc, y_tr_out[in_tr])
            inner_p_std[in_val] = clf.predict_proba(X_in_val_sc)[:, 1]
        taus_std = evaluate_threshold_criteria(y_tr_out, inner_p_std)
        best_c = 1.0
        best_c_prauc = -1.0
        best_c_inner_p = None
        for c_cand in c_grid:
            inner_p_cand = np.zeros(len(y_tr_out))
            for g_in in inner_groups:
                in_tr = groups_tr_out != g_in
                in_val = groups_tr_out == g_in
                sc = StandardScaler()
                X_in_tr_sc = sc.fit_transform(X_tr_out[in_tr])
                X_in_val_sc = sc.transform(X_tr_out[in_val])
                clf = LogisticRegression(C=c_cand, max_iter=1000, random_state=42)
                clf.fit(X_in_tr_sc, y_tr_out[in_tr])
                inner_p_cand[in_val] = clf.predict_proba(X_in_val_sc)[:, 1]
            cand_prauc = average_precision_score(y_tr_out, inner_p_cand)
            if cand_prauc > best_c_prauc:
                best_c_prauc = cand_prauc
                best_c = c_cand
                best_c_inner_p = inner_p_cand
        taus_tuned_c = evaluate_threshold_criteria(y_tr_out, best_c_inner_p)
        inner_p_bal = np.zeros(len(y_tr_out))
        for g_in in inner_groups:
            in_tr = groups_tr_out != g_in
            in_val = groups_tr_out == g_in
            sc = StandardScaler()
            X_in_tr_sc = sc.fit_transform(X_tr_out[in_tr])
            X_in_val_sc = sc.transform(X_tr_out[in_val])
            clf = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
            clf.fit(X_in_tr_sc, y_tr_out[in_tr])
            inner_p_bal[in_val] = clf.predict_proba(X_in_val_sc)[:, 1]
        taus_bal = evaluate_threshold_criteria(y_tr_out, inner_p_bal)
        inner_p_rf = np.zeros(len(y_tr_out))
        for g_in in inner_groups:
            in_tr = groups_tr_out != g_in
            in_val = groups_tr_out == g_in
            rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=1)
            rf.fit(X_tr_out[in_tr], y_tr_out[in_tr])
            inner_p_rf[in_val] = rf.predict_proba(X_tr_out[in_val])[:, 1]
        taus_rf = evaluate_threshold_criteria(y_tr_out, inner_p_rf)
        inner_p_xgb = np.zeros(len(y_tr_out))
        for g_in in inner_groups:
            in_tr = groups_tr_out != g_in
            in_val = groups_tr_out == g_in
            xgb = XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03, colsample_bytree=0.8, eval_metric='logloss', random_state=42, n_jobs=1)
            xgb.fit(X_tr_out[in_tr], y_tr_out[in_tr])
            inner_p_xgb[in_val] = xgb.predict_proba(X_tr_out[in_val])[:, 1]
        taus_xgb = evaluate_threshold_criteria(y_tr_out, inner_p_xgb)
        sc_outer = StandardScaler()
        X_tr_sc_out = sc_outer.fit_transform(X_tr_out)
        X_te_sc_out = sc_outer.transform(X_te_out)
        clf_std = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf_std.fit(X_tr_sc_out, y_tr_out)
        p_te_std = clf_std.predict_proba(X_te_sc_out)[:, 1]
        oof_probs['Logistic_Standard_Baseline'][outer_test_mask] = p_te_std
        preds_binary['Logistic_Standard_Fixed050'][outer_test_mask] = (p_te_std >= 0.5).astype(int)
        preds_binary['Logistic_Standard_Inner_F1'][outer_test_mask] = (p_te_std >= taus_std['tau_f1']).astype(int)
        preds_binary['Logistic_Standard_Inner_Rec50'][outer_test_mask] = (p_te_std >= taus_std['tau_rec50']).astype(int)
        preds_binary['Logistic_Standard_Inner_Rec35'][outer_test_mask] = (p_te_std >= taus_std['tau_rec35']).astype(int)
        preds_binary['Logistic_Standard_Inner_F2'][outer_test_mask] = (p_te_std >= taus_std['tau_f2']).astype(int)
        preds_binary['Logistic_Standard_Inner_Youden'][outer_test_mask] = (p_te_std >= taus_std['tau_youden']).astype(int)
        clf_tuned = LogisticRegression(C=best_c, max_iter=1000, random_state=42)
        clf_tuned.fit(X_tr_sc_out, y_tr_out)
        p_te_tuned = clf_tuned.predict_proba(X_te_sc_out)[:, 1]
        oof_probs['Logistic_Tuned_C'][outer_test_mask] = p_te_tuned
        preds_binary['Logistic_Tuned_C_Fixed050'][outer_test_mask] = (p_te_tuned >= 0.5).astype(int)
        preds_binary['Logistic_Tuned_C_Inner_F1'][outer_test_mask] = (p_te_tuned >= taus_tuned_c['tau_f1']).astype(int)
        preds_binary['Logistic_Tuned_C_Inner_Rec50'][outer_test_mask] = (p_te_tuned >= taus_tuned_c['tau_rec50']).astype(int)
        preds_binary['Logistic_Tuned_C_Inner_Rec35'][outer_test_mask] = (p_te_tuned >= taus_tuned_c['tau_rec35']).astype(int)
        preds_binary['Logistic_Tuned_C_Inner_F2'][outer_test_mask] = (p_te_tuned >= taus_tuned_c['tau_f2']).astype(int)
        preds_binary['Logistic_Tuned_C_Inner_Youden'][outer_test_mask] = (p_te_tuned >= taus_tuned_c['tau_youden']).astype(int)
        clf_bal = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
        clf_bal.fit(X_tr_sc_out, y_tr_out)
        p_te_bal = clf_bal.predict_proba(X_te_sc_out)[:, 1]
        oof_probs['Logistic_Balanced'][outer_test_mask] = p_te_bal
        preds_binary['Logistic_Balanced_Fixed050'][outer_test_mask] = (p_te_bal >= 0.5).astype(int)
        preds_binary['Logistic_Balanced_Inner_F1'][outer_test_mask] = (p_te_bal >= taus_bal['tau_f1']).astype(int)
        preds_binary['Logistic_Balanced_Inner_Rec50'][outer_test_mask] = (p_te_bal >= taus_bal['tau_rec50']).astype(int)
        preds_binary['Logistic_Balanced_Inner_Youden'][outer_test_mask] = (p_te_bal >= taus_bal['tau_youden']).astype(int)
        rf_out = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=1)
        rf_out.fit(X_tr_out, y_tr_out)
        p_te_rf = rf_out.predict_proba(X_te_out)[:, 1]
        oof_probs['Random_Forest'][outer_test_mask] = p_te_rf
        preds_binary['Random_Forest_Fixed050'][outer_test_mask] = (p_te_rf >= 0.5).astype(int)
        preds_binary['Random_Forest_Inner_F1'][outer_test_mask] = (p_te_rf >= taus_rf['tau_f1']).astype(int)
        preds_binary['Random_Forest_Inner_Rec50'][outer_test_mask] = (p_te_rf >= taus_rf['tau_rec50']).astype(int)
        preds_binary['Random_Forest_Inner_Youden'][outer_test_mask] = (p_te_rf >= taus_rf['tau_youden']).astype(int)
        xgb_out = XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.03, colsample_bytree=0.8, eval_metric='logloss', random_state=42, n_jobs=1)
        xgb_out.fit(X_tr_out, y_tr_out)
        p_te_xgb = xgb_out.predict_proba(X_te_out)[:, 1]
        oof_probs['XGBoost_Regularized'][outer_test_mask] = p_te_xgb
        preds_binary['XGBoost_Regularized_Fixed050'][outer_test_mask] = (p_te_xgb >= 0.5).astype(int)
        preds_binary['XGBoost_Regularized_Inner_F1'][outer_test_mask] = (p_te_xgb >= taus_xgb['tau_f1']).astype(int)
        preds_binary['XGBoost_Regularized_Inner_Rec50'][outer_test_mask] = (p_te_xgb >= taus_xgb['tau_rec50']).astype(int)
        preds_binary['XGBoost_Regularized_Inner_Youden'][outer_test_mask] = (p_te_xgb >= taus_xgb['tau_youden']).astype(int)
        fold_metadata.append({'country': g_outer, 'n_obs': len(y_te_out), 'actual_entries': int(y_te_out.sum()), 'selected_c': best_c, 'tau_std_f1': taus_std['tau_f1'], 'tau_std_rec50': taus_std['tau_rec50'], 'tau_std_rec35': taus_std['tau_rec35'], 'tau_std_f2': taus_std['tau_f2'], 'tau_std_youden': taus_std['tau_youden'], 'tau_tuned_f1': taus_tuned_c['tau_f1'], 'tau_tuned_rec50': taus_tuned_c['tau_rec50'], 'tau_tuned_rec35': taus_tuned_c['tau_rec35'], 'tau_tuned_f2': taus_tuned_c['tau_f2'], 'tau_tuned_youden': taus_tuned_c['tau_youden'], 'tau_bal_f1': taus_bal['tau_f1'], 'tau_bal_rec50': taus_bal['tau_rec50'], 'tau_bal_youden': taus_bal['tau_youden'], 'tau_rf_f1': taus_rf['tau_f1'], 'tau_rf_rec50': taus_rf['tau_rec50'], 'tau_xgb_rec50': taus_xgb['tau_rec50']})
    df_fold_meta = pd.DataFrame(fold_metadata)
    print('\nNested Cross-Validation Execution Complete across all 18 Folds!', flush=True)
    print('\n--- [3/5] Saving Comprehensive Out-of-Fold Predictions File ---', flush=True)
    df_oof_out = df[['country', 'product_code', 'year']].copy()
    df_oof_out['observed_entry'] = y
    df_oof_out = df_oof_out.merge(df_fold_meta, on='country', how='left')
    for mname, pvals in oof_probs.items():
        df_oof_out[f'prob_{mname}'] = np.round(pvals, 5)
    for pname, ypreds in preds_binary.items():
        df_oof_out[f'pred_{pname}'] = ypreds
    oof_csv_path = OUT_DIR / 'ml_improvement_oof_predictions.csv'
    df_oof_out.to_csv(oof_csv_path, index=False)
    print(f'Saved verified out-of-fold predictions to: {oof_csv_path}', flush=True)
    print('\n--- [4/5] Computing Performance Metrics and Confusion Matrices ---', flush=True)
    comparison_rows = []
    confusion_rows = []
    prob_map = {'Baseline_Always_Negative': np.zeros(n_obs), 'Logistic_Standard_Fixed050': oof_probs['Logistic_Standard_Baseline'], 'Logistic_Standard_Inner_F1': oof_probs['Logistic_Standard_Baseline'], 'Logistic_Standard_Inner_Rec50': oof_probs['Logistic_Standard_Baseline'], 'Logistic_Standard_Inner_Rec35': oof_probs['Logistic_Standard_Baseline'], 'Logistic_Standard_Inner_F2': oof_probs['Logistic_Standard_Baseline'], 'Logistic_Standard_Inner_Youden': oof_probs['Logistic_Standard_Baseline'], 'Logistic_Tuned_C_Fixed050': oof_probs['Logistic_Tuned_C'], 'Logistic_Tuned_C_Inner_F1': oof_probs['Logistic_Tuned_C'], 'Logistic_Tuned_C_Inner_Rec50': oof_probs['Logistic_Tuned_C'], 'Logistic_Tuned_C_Inner_Rec35': oof_probs['Logistic_Tuned_C'], 'Logistic_Tuned_C_Inner_F2': oof_probs['Logistic_Tuned_C'], 'Logistic_Tuned_C_Inner_Youden': oof_probs['Logistic_Tuned_C'], 'Logistic_Balanced_Fixed050': oof_probs['Logistic_Balanced'], 'Logistic_Balanced_Inner_F1': oof_probs['Logistic_Balanced'], 'Logistic_Balanced_Inner_Rec50': oof_probs['Logistic_Balanced'], 'Logistic_Balanced_Inner_Youden': oof_probs['Logistic_Balanced'], 'Random_Forest_Fixed050': oof_probs['Random_Forest'], 'Random_Forest_Inner_F1': oof_probs['Random_Forest'], 'Random_Forest_Inner_Rec50': oof_probs['Random_Forest'], 'Random_Forest_Inner_Youden': oof_probs['Random_Forest'], 'XGBoost_Regularized_Fixed050': oof_probs['XGBoost_Regularized'], 'XGBoost_Regularized_Inner_F1': oof_probs['XGBoost_Regularized'], 'XGBoost_Regularized_Inner_Rec50': oof_probs['XGBoost_Regularized'], 'XGBoost_Regularized_Inner_Youden': oof_probs['XGBoost_Regularized']}
    strategy_desc = {'Baseline_Always_Negative': ('Baseline Null Rule', 'tau = 1.0 (Always Negative Baseline)'), 'Logistic_Standard_Fixed050': ('Standard Fixed Threshold', 'tau = 0.50 (Conventional Cutoff)'), 'Logistic_Standard_Inner_F1': ('Inner OOF Max F1', f"Mean tau = {df_fold_meta['tau_std_f1'].mean():.3f} (Fold-Tuned on 17 Countries)"), 'Logistic_Standard_Inner_Rec50': ('Inner OOF Target Recall >= 50%', f"Mean tau = {df_fold_meta['tau_std_rec50'].mean():.3f} (Fold-Tuned on 17 Countries)"), 'Logistic_Standard_Inner_Rec35': ('Inner OOF Target Recall >= 35%', f"Mean tau = {df_fold_meta['tau_std_rec35'].mean():.3f} (Fold-Tuned on 17 Countries)"), 'Logistic_Standard_Inner_F2': ('Inner OOF Max F2 (Recall Prioritized)', f"Mean tau = {df_fold_meta['tau_std_f2'].mean():.3f} (Fold-Tuned on 17 Countries)"), 'Logistic_Standard_Inner_Youden': ('Inner OOF Youden J / Bal. Acc.', f"Mean tau = {df_fold_meta['tau_std_youden'].mean():.3f} (Fold-Tuned on 17 Countries)"), 'Logistic_Tuned_C_Fixed050': ('Standard Fixed Threshold', 'tau = 0.50 (C Tuned via Inner LOCO)'), 'Logistic_Tuned_C_Inner_F1': ('Inner OOF Max F1', f"Mean tau = {df_fold_meta['tau_tuned_f1'].mean():.3f} (C & tau Tuned on 17 Countries)"), 'Logistic_Tuned_C_Inner_Rec50': ('Inner OOF Target Recall >= 50%', f"Mean tau = {df_fold_meta['tau_tuned_rec50'].mean():.3f} (C & tau Tuned on 17 Countries)"), 'Logistic_Tuned_C_Inner_Rec35': ('Inner OOF Target Recall >= 35%', f"Mean tau = {df_fold_meta['tau_tuned_rec35'].mean():.3f} (C & tau Tuned on 17 Countries)"), 'Logistic_Tuned_C_Inner_F2': ('Inner OOF Max F2 (Recall Prioritized)', f"Mean tau = {df_fold_meta['tau_tuned_f2'].mean():.3f} (C & tau Tuned on 17 Countries)"), 'Logistic_Tuned_C_Inner_Youden': ('Inner OOF Youden J / Bal. Acc.', f"Mean tau = {df_fold_meta['tau_tuned_youden'].mean():.3f} (C & tau Tuned on 17 Countries)"), 'Logistic_Balanced_Fixed050': ('Standard Fixed Threshold', 'tau = 0.50 (Class Weighted Balanced)'), 'Logistic_Balanced_Inner_F1': ('Inner OOF Max F1', f"Mean tau = {df_fold_meta['tau_bal_f1'].mean():.3f} (Class Weighted Balanced)"), 'Logistic_Balanced_Inner_Rec50': ('Inner OOF Target Recall >= 50%', f"Mean tau = {df_fold_meta['tau_bal_rec50'].mean():.3f} (Class Weighted Balanced)"), 'Logistic_Balanced_Inner_Youden': ('Inner OOF Youden J / Bal. Acc.', f"Mean tau = {df_fold_meta['tau_bal_youden'].mean():.3f} (Class Weighted Balanced)"), 'Random_Forest_Fixed050': ('Standard Fixed Threshold', 'tau = 0.50 (Benchmark 100 Trees, Depth 5)'), 'Random_Forest_Inner_F1': ('Inner OOF Max F1', f"Mean tau = {df_fold_meta['tau_rf_f1'].mean():.3f} (Benchmark RF)"), 'Random_Forest_Inner_Rec50': ('Inner OOF Target Recall >= 50%', f"Mean tau = {df_fold_meta['tau_rf_rec50'].mean():.3f} (Benchmark RF)"), 'Random_Forest_Inner_Youden': ('Inner OOF Youden J / Bal. Acc.', 'Inner OOF Youden J (Benchmark RF)'), 'XGBoost_Regularized_Fixed050': ('Standard Fixed Threshold', 'tau = 0.50 (Benchmark 50 Trees, Depth 2)'), 'XGBoost_Regularized_Inner_F1': ('Inner OOF Max F1', 'Inner OOF Max F1 (Benchmark XGBoost)'), 'XGBoost_Regularized_Inner_Rec50': ('Inner OOF Target Recall >= 50%', f"Mean tau = {df_fold_meta['tau_xgb_rec50'].mean():.3f} (Benchmark XGBoost)"), 'XGBoost_Regularized_Inner_Youden': ('Inner OOF Youden J / Bal. Acc.', 'Inner OOF Youden J (Benchmark XGBoost)')}
    for m_key, y_p in preds_binary.items():
        p_vec = prob_map[m_key]
        strat_label, tau_desc = strategy_desc[m_key]
        cm = confusion_matrix(y, y_p)
        tn, fp, fn, tp = cm.ravel()
        acc = accuracy_score(y, y_p)
        prec = precision_score(y, y_p, zero_division=0)
        rec = recall_score(y, y_p, zero_division=0)
        f1 = f1_score(y, y_p, zero_division=0)
        f2 = fbeta_score(y, y_p, beta=2, zero_division=0)
        spec = tn / (tn + fp) if tn + fp > 0 else 0.0
        bal_acc = balanced_accuracy_score(y, y_p)
        auc = roc_auc_score(y, p_vec) if len(np.unique(p_vec)) > 1 else 0.5
        prauc = average_precision_score(y, p_vec) if len(np.unique(p_vec)) > 1 else prevalence
        brier = brier_score_loss(y, np.clip(p_vec, 0.0, 1.0))
        pr_lift = prauc / prevalence
        model_display_name = m_key.split('_Inner_')[0].split('_Fixed050')[0]
        comparison_rows.append({'Model': model_display_name, 'Decision_Rule_Key': m_key, 'Threshold_Strategy': strat_label, 'Decision_Threshold_Description': tau_desc, 'Evaluation_Sample_N': n_obs, 'Positive_Events': n_pos, 'Prevalence_Base_Rate': round(prevalence, 4), 'Accuracy': round(acc, 4), 'Accuracy_Pct': f'{acc * 100:.2f}%', 'Balanced_Accuracy': round(bal_acc, 4), 'Precision': round(prec, 4), 'Recall_Sensitivity': round(rec, 4), 'Specificity': round(spec, 4), 'F1_Score': round(f1, 4), 'F2_Score': round(f2, 4), 'ROC_AUC': round(auc, 4), 'PR_AUC': round(prauc, 4), 'PR_AUC_Lift': round(pr_lift, 2), 'Brier_Score': round(brier, 4), 'Entries_Detected_of_166': int(tp), 'Detection_Rate_Pct': f'{rec * 100:.2f}%', 'False_Positives_FP': int(fp), 'Reaches_90pct_Accuracy': 'YES' if acc >= 0.9 else 'NO', 'Is_Accuracy_Meaningful': 'NO (Trivial Null)' if acc >= 0.9 and rec == 0.0 else 'YES (Balanced Detection)' if bal_acc > 0.6 else 'NO'})
        confusion_rows.append({'Model': model_display_name, 'Decision_Rule_Key': m_key, 'Threshold_Strategy': strat_label, 'Decision_Threshold_Description': tau_desc, 'Total_N': n_obs, 'True_Positives_TP': int(tp), 'False_Positives_FP': int(fp), 'False_Negatives_FN': int(fn), 'True_Negatives_TN': int(tn), 'Genuine_Entries_Detected': f'{tp}/166 ({rec * 100:.1f}%)', 'Recall_Sensitivity': round(rec, 4), 'False_Positive_Rate': round(fp / (tn + fp), 4) if tn + fp > 0 else 0.0, 'Precision_PPV': round(prec, 4), 'Specificity_TNR': round(spec, 4), 'Negative_Predictive_Value': round(tn / (tn + fn), 4) if tn + fn > 0 else 0.0})
    df_comp = pd.DataFrame(comparison_rows)
    comp_csv_path = OUT_DIR / 'ml_improvement_comparison.csv'
    df_comp.to_csv(comp_csv_path, index=False)
    print(f'Saved model comparison table to: {comp_csv_path}', flush=True)
    df_conf = pd.DataFrame(confusion_rows)
    conf_csv_path = OUT_DIR / 'ml_improvement_confusion_matrices.csv'
    df_conf.to_csv(conf_csv_path, index=False)
    print(f'Saved confusion matrices table to: {conf_csv_path}', flush=True)
    print('\n--- [5/5] Computing Country-Level Breakdown for Defensible Model ---', flush=True)
    country_eval_rows = []
    for g in unique_groups:
        c_mask = df_oof_out['country'] == g
        y_c = df_oof_out.loc[c_mask, 'observed_entry'].values
        n_c = len(y_c)
        n_pos_c = int(y_c.sum())
        c_val = df_oof_out.loc[c_mask, 'selected_c'].iloc[0]
        tau_rec50 = df_oof_out.loc[c_mask, 'tau_tuned_rec50'].iloc[0]
        tau_f1 = df_oof_out.loc[c_mask, 'tau_tuned_f1'].iloc[0]
        p_c = df_oof_out.loc[c_mask, 'prob_Logistic_Tuned_C'].values
        pred_rec50_c = df_oof_out.loc[c_mask, 'pred_Logistic_Tuned_C_Inner_Rec50'].values
        pred_f1_c = df_oof_out.loc[c_mask, 'pred_Logistic_Tuned_C_Inner_F1'].values
        cm_rec50 = confusion_matrix(y_c, pred_rec50_c, labels=[0, 1])
        tn50, fp50, fn50, tp50 = cm_rec50.ravel()
        cm_f1 = confusion_matrix(y_c, pred_f1_c, labels=[0, 1])
        tn_f1, fp_f1, fn_f1, tp_f1 = cm_f1.ravel()
        auc_c = roc_auc_score(y_c, p_c) if n_pos_c > 0 and n_pos_c < n_c else np.nan
        prauc_c = average_precision_score(y_c, p_c) if n_pos_c > 0 else np.nan
        country_eval_rows.append({'Country': g, 'Total_N': n_c, 'Actual_Entries': n_pos_c, 'Selected_C': c_val, 'ROC_AUC': round(auc_c, 4) if not np.isnan(auc_c) else np.nan, 'PR_AUC': round(prauc_c, 4) if not np.isnan(prauc_c) else np.nan, 'Tau_Rec50': round(tau_rec50, 4), 'TP_Rec50': int(tp50), 'FP_Rec50': int(fp50), 'Recall_Rec50': round(tp50 / n_pos_c, 4) if n_pos_c > 0 else np.nan, 'Precision_Rec50': round(tp50 / (tp50 + fp50), 4) if tp50 + fp50 > 0 else 0.0, 'Tau_F1': round(tau_f1, 4), 'TP_F1': int(tp_f1), 'FP_F1': int(fp_f1), 'Recall_F1': round(tp_f1 / n_pos_c, 4) if n_pos_c > 0 else np.nan, 'Precision_F1': round(tp_f1 / (tp_f1 + fp_f1), 4) if tp_f1 + fp_f1 > 0 else 0.0})
    df_country_eval = pd.DataFrame(country_eval_rows)
    country_csv_path = OUT_DIR / 'ml_improvement_country_breakdown.csv'
    df_country_eval.to_csv(country_csv_path, index=False)
    print(f'Saved country-level breakdown to: {country_csv_path}', flush=True)
    print('\n' + '=' * 80)
    print('  EXECUTIVE SUMMARY OF VERIFIED MODEL IMPROVEMENT')
    print('=' * 80)
    print(df_comp[['Model', 'Threshold_Strategy', 'Accuracy', 'Balanced_Accuracy', 'Recall_Sensitivity', 'Precision', 'Entries_Detected_of_166', 'False_Positives_FP', 'F1_Score', 'ROC_AUC', 'Brier_Score']].to_string(index=False))
    print('\n' + '=' * 80)
    print('  COUNTRY-LEVEL VARIATION SUMMARY (Logistic Tuned C)')
    print('=' * 80)
    print(df_country_eval[['Country', 'Total_N', 'Actual_Entries', 'ROC_AUC', 'PR_AUC', 'Selected_C', 'TP_Rec50', 'FP_Rec50', 'Recall_Rec50', 'Precision_Rec50']].to_string(index=False))
    print('\nML Improvement Execution Successfully Completed!')
if __name__ == '__main__':
    run_nested_ml()
