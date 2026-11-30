import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from config import LAYER_B_PANEL, RESULTS_DIR
from src.econometrics.firth_logit import fit_firth_logit

warnings.filterwarnings('ignore', category=FutureWarning)

ML_DIR = RESULTS_DIR / "machine_learning"
ML_DIR.mkdir(parents=True, exist_ok=True)


def load_layer_b_features(filepath=LAYER_B_PANEL):
    df = pd.read_csv(filepath)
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


def generate_training_chronological_oof(nested=True):
    df, base, expanded = load_layer_b_features()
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
        result['pred_prob_b7_xgboost'] = np.round(p_b7, 6)
        records.append(result)

    pd.DataFrame(hyper_logs).to_csv(ML_DIR / "nested_cv_hyperparameter_log.csv", index=False)
    oof = pd.concat(records, ignore_index=True)
    oof.to_csv(ML_DIR / "training_chronological_oof_predictions.csv", index=False)
    return oof


def generate_untouched_test_predictions():
    df, base, expanded = load_layer_b_features()
    train = df[df['year'] <= 2018].copy().reset_index(drop=True)
    test = df[df['year'] >= 2019].copy().reset_index(drop=True)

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
    result['pred_prob_b7_xgboost'] = np.round(p_b7, 6)

    result.to_csv(ML_DIR / "test_predictions_untouched.csv", index=False)
    return result


if __name__ == "__main__":
    print("Generating Nested Chronological Out-of-Fold Predictions (2015-2018)...")
    oof = generate_training_chronological_oof(nested=True)
    print(f"OOF Predictions Generated: N={len(oof)}, Positive Events={int(oof['actual_entry'].sum())}")

    print("Generating Untouched Test Predictions (2019-2024)...")
    test = generate_untouched_test_predictions()
    print(f"Test Predictions Generated: N={len(test)}, Positive Events={int(test['actual_entry'].sum())}")