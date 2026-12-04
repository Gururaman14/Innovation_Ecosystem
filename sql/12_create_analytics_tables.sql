BEGIN;

CREATE SCHEMA IF NOT EXISTS research;

SET LOCAL search_path TO research, public;

CREATE TABLE IF NOT EXISTS research.model_runs (
    model_run_id VARCHAR(64) PRIMARY KEY CHECK (length(btrim(model_run_id)) > 0),
    run_id VARCHAR(64) NOT NULL REFERENCES research.pipeline_runs (run_id) ON UPDATE CASCADE,
    stage_name VARCHAR(64) NOT NULL CHECK (stage_name IN ('econometrics_ppml', 'econometrics_firth', 'ml_chronological_cv', 'threshold_optimization', 'dtw_trajectory')),
    model_family VARCHAR(64) NOT NULL CHECK (length(btrim(model_family)) > 0),
    source_dataset_id VARCHAR(100) NOT NULL,
    source_version_id VARCHAR(64),
    source_checksum CHAR(64),
    config_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    metrics_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    status VARCHAR(32) NOT NULL CHECK (status IN ('RUNNING', 'SUCCEEDED', 'FAILED', 'ROLLED_BACK')),
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    started_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_utc TIMESTAMPTZ,
    error_message TEXT
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_model_runs_active
    ON research.model_runs (stage_name, model_family)
    WHERE is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_model_runs_run_id
    ON research.model_runs (run_id);

CREATE TABLE IF NOT EXISTS research.ppml_estimation_results (
    model_id VARCHAR(64) PRIMARY KEY CHECK (length(btrim(model_id)) > 0),
    specification VARCHAR(120) NOT NULL,
    fixed_effects VARCHAR(120) NOT NULL,
    n_obs INTEGER NOT NULL CHECK (n_obs >= 0),
    separated_dyads_dropped INTEGER NOT NULL CHECK (separated_dyads_dropped >= 0),
    deviance DOUBLE PRECISION NOT NULL CHECK (deviance >= 0.0),
    deviance_reduction_pct DOUBLE PRECISION NOT NULL,
    density_coef DOUBLE PRECISION NOT NULL,
    density_se DOUBLE PRECISION NOT NULL CHECK (density_se >= 0.0),
    density_p DOUBLE PRECISION NOT NULL CHECK (density_p >= 0.0 AND density_p <= 1.0),
    rd_coef DOUBLE PRECISION NOT NULL,
    rd_se DOUBLE PRECISION NOT NULL CHECK (rd_se >= 0.0),
    rd_p DOUBLE PRECISION NOT NULL CHECK (rd_p >= 0.0 AND rd_p <= 1.0),
    inter_coef DOUBLE PRECISION NOT NULL,
    inter_se DOUBLE PRECISION NOT NULL CHECK (inter_se >= 0.0),
    inter_p DOUBLE PRECISION NOT NULL CHECK (inter_p >= 0.0 AND inter_p <= 1.0),
    inter_ci_95 VARCHAR(64) NOT NULL,
    log_gdp_coef DOUBLE PRECISION,
    log_gdp_se DOUBLE PRECISION CHECK (log_gdp_se IS NULL OR log_gdp_se >= 0.0),
    log_gdp_p DOUBLE PRECISION CHECK (log_gdp_p IS NULL OR (log_gdp_p >= 0.0 AND log_gdp_p <= 1.0)),
    openness_coef DOUBLE PRECISION NOT NULL,
    openness_se DOUBLE PRECISION NOT NULL CHECK (openness_se >= 0.0),
    openness_p DOUBLE PRECISION NOT NULL CHECK (openness_p >= 0.0 AND openness_p <= 1.0),
    sample_diagnostics JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_ppml_results_run
    ON research.ppml_estimation_results (model_run_id);

CREATE TABLE IF NOT EXISTS research.firth_hypothesis_results (
    test_id VARCHAR(32) PRIMARY KEY CHECK (length(btrim(test_id)) > 0),
    target_hypothesis VARCHAR(120) NOT NULL,
    specification VARCHAR(120) NOT NULL,
    metric VARCHAR(120) NOT NULL,
    point_estimate DOUBLE PRECISION NOT NULL,
    se DOUBLE PRECISION CHECK (se IS NULL OR se >= 0.0),
    p_value DOUBLE PRECISION NOT NULL CHECK (p_value >= 0.0 AND p_value <= 1.0),
    verdict VARCHAR(120) NOT NULL,
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_firth_hyp_run
    ON research.firth_hypothesis_results (model_run_id);

CREATE TABLE IF NOT EXISTS research.firth_parameter_estimates (
    model_name VARCHAR(64) NOT NULL CHECK (length(btrim(model_name)) > 0),
    term_name VARCHAR(64) NOT NULL CHECK (length(btrim(term_name)) > 0),
    estimate DOUBLE PRECISION NOT NULL,
    se DOUBLE PRECISION NOT NULL CHECK (se >= 0.0),
    p_value DOUBLE PRECISION CHECK (p_value IS NULL OR (p_value >= 0.0 AND p_value <= 1.0)),
    n_obs INTEGER NOT NULL CHECK (n_obs > 0),
    n_events INTEGER NOT NULL CHECK (n_events >= 0),
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (model_name, term_name)
);

CREATE INDEX IF NOT EXISTS idx_firth_params_run
    ON research.firth_parameter_estimates (model_run_id);

CREATE TABLE IF NOT EXISTS research.ml_cv_folds (
    outer_fold VARCHAR(32) PRIMARY KEY CHECK (length(btrim(outer_fold)) > 0),
    validation_year INTEGER NOT NULL CHECK (validation_year >= 2011 AND validation_year < 2019),
    b6_selected_c DOUBLE PRECISION NOT NULL CHECK (b6_selected_c > 0.0),
    b6_selected_l1_ratio DOUBLE PRECISION NOT NULL CHECK (b6_selected_l1_ratio >= 0.0 AND b6_selected_l1_ratio <= 1.0),
    b6_inner_val_pr_auc DOUBLE PRECISION NOT NULL CHECK (b6_inner_val_pr_auc >= 0.0 AND b6_inner_val_pr_auc <= 1.0),
    b7_selected_max_depth INTEGER NOT NULL CHECK (b7_selected_max_depth > 0),
    b7_selected_lr DOUBLE PRECISION NOT NULL CHECK (b7_selected_lr > 0.0),
    b7_selected_n_est INTEGER NOT NULL CHECK (b7_selected_n_est > 0),
    b7_inner_val_pr_auc DOUBLE PRECISION NOT NULL CHECK (b7_inner_val_pr_auc >= 0.0 AND b7_inner_val_pr_auc <= 1.0),
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_ml_cv_folds_run
    ON research.ml_cv_folds (model_run_id);

CREATE TABLE IF NOT EXISTS research.ml_predictions (
    split_type VARCHAR(16) NOT NULL CHECK (split_type IN ('oof', 'test')),
    country VARCHAR(3) NOT NULL CHECK (char_length(country) = 3),
    year INTEGER NOT NULL CHECK ((split_type = 'oof' AND year < 2019) OR (split_type = 'test' AND year >= 2019)),
    product_code VARCHAR(16) NOT NULL CHECK (length(btrim(product_code)) > 0),
    fold VARCHAR(32),
    actual_entry SMALLINT NOT NULL CHECK (actual_entry IN (0, 1)),
    pred_prob_b2_macro DOUBLE PRECISION NOT NULL CHECK (pred_prob_b2_macro >= 0.0 AND pred_prob_b2_macro <= 1.0),
    pred_prob_b4_firth DOUBLE PRECISION NOT NULL CHECK (pred_prob_b4_firth >= 0.0 AND pred_prob_b4_firth <= 1.0),
    pred_prob_b6_elasticnet DOUBLE PRECISION NOT NULL CHECK (pred_prob_b6_elasticnet >= 0.0 AND pred_prob_b6_elasticnet <= 1.0),
    pred_prob_b7_xgboost DOUBLE PRECISION NOT NULL CHECK (pred_prob_b7_xgboost >= 0.0 AND pred_prob_b7_xgboost <= 1.0),
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (split_type, country, year, product_code)
);

CREATE INDEX IF NOT EXISTS idx_ml_predictions_split_year_country
    ON research.ml_predictions (split_type, year, country);

CREATE INDEX IF NOT EXISTS idx_ml_predictions_run
    ON research.ml_predictions (model_run_id);

CREATE TABLE IF NOT EXISTS research.ml_model_metrics (
    split_type VARCHAR(16) NOT NULL CHECK (split_type IN ('oof', 'test')),
    model_name VARCHAR(64) NOT NULL CHECK (length(btrim(model_name)) > 0),
    validation_design VARCHAR(120) NOT NULL,
    n_obs INTEGER NOT NULL CHECK (n_obs > 0),
    n_events INTEGER NOT NULL CHECK (n_events >= 0),
    prevalence DOUBLE PRECISION NOT NULL CHECK (prevalence >= 0.0 AND prevalence <= 1.0),
    roc_auc DOUBLE PRECISION NOT NULL CHECK (roc_auc >= 0.0 AND roc_auc <= 1.0),
    pr_auc DOUBLE PRECISION NOT NULL CHECK (pr_auc >= 0.0 AND pr_auc <= 1.0),
    brier_score DOUBLE PRECISION NOT NULL CHECK (brier_score >= 0.0),
    log_loss DOUBLE PRECISION NOT NULL CHECK (log_loss >= 0.0),
    config_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (split_type, model_name)
);

CREATE INDEX IF NOT EXISTS idx_ml_model_metrics_run
    ON research.ml_model_metrics (model_run_id);

CREATE TABLE IF NOT EXISTS research.ml_feature_importance (
    model_name VARCHAR(64) NOT NULL CHECK (length(btrim(model_name)) > 0),
    feature_name VARCHAR(64) NOT NULL CHECK (length(btrim(feature_name)) > 0),
    importance_type VARCHAR(64) NOT NULL CHECK (length(btrim(importance_type)) > 0),
    importance_value DOUBLE PRECISION NOT NULL,
    rank_order INTEGER NOT NULL CHECK (rank_order > 0),
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (model_name, feature_name, importance_type)
);

CREATE INDEX IF NOT EXISTS idx_ml_feature_importance_run
    ON research.ml_feature_importance (model_run_id);

CREATE TABLE IF NOT EXISTS research.threshold_optimization_results (
    split_type VARCHAR(16) NOT NULL CHECK (split_type IN ('oof', 'test')),
    model_name VARCHAR(64) NOT NULL CHECK (length(btrim(model_name)) > 0),
    criterion VARCHAR(32) NOT NULL CHECK (criterion IN ('f1', 'f2', 'mcc', 'enterprise_cost', 'leaked_reference')),
    threshold_value DOUBLE PRECISION NOT NULL CHECK (threshold_value >= 0.0 AND threshold_value <= 1.0),
    precision_val DOUBLE PRECISION NOT NULL CHECK (precision_val >= 0.0 AND precision_val <= 1.0),
    recall_val DOUBLE PRECISION NOT NULL CHECK (recall_val >= 0.0 AND recall_val <= 1.0),
    f1_val DOUBLE PRECISION NOT NULL CHECK (f1_val >= 0.0 AND f1_val <= 1.0),
    f2_val DOUBLE PRECISION NOT NULL CHECK (f2_val >= 0.0 AND f2_val <= 1.0),
    mcc_val DOUBLE PRECISION NOT NULL,
    enterprise_cost DOUBLE PRECISION NOT NULL CHECK (enterprise_cost >= 0.0),
    validation_n INTEGER NOT NULL CHECK (validation_n > 0),
    validation_events INTEGER NOT NULL CHECK (validation_events >= 0),
    source_oof_sha256 CHAR(64) NOT NULL CHECK (char_length(source_oof_sha256) = 64),
    artifact_version VARCHAR(20) NOT NULL,
    is_frozen_verified BOOLEAN NOT NULL DEFAULT FALSE,
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (split_type, model_name, criterion)
);

CREATE INDEX IF NOT EXISTS idx_threshold_opt_run
    ON research.threshold_optimization_results (model_run_id);

CREATE TABLE IF NOT EXISTS research.threshold_fold_stability (
    model VARCHAR(64) NOT NULL CHECK (length(btrim(model)) > 0),
    fold_id VARCHAR(32) NOT NULL CHECK (length(btrim(fold_id)) > 0),
    validation_year INTEGER NOT NULL CHECK (validation_year >= 2011 AND validation_year < 2019),
    fold_observations_n INTEGER NOT NULL CHECK (fold_observations_n > 0),
    fold_entry_events_n INTEGER NOT NULL CHECK (fold_entry_events_n >= 0),
    fold_prevalence DOUBLE PRECISION NOT NULL CHECK (fold_prevalence >= 0.0 AND fold_prevalence <= 1.0),
    opt_f1_threshold DOUBLE PRECISION NOT NULL CHECK (opt_f1_threshold >= 0.0 AND opt_f1_threshold <= 1.0),
    opt_f1_score DOUBLE PRECISION NOT NULL CHECK (opt_f1_score >= 0.0 AND opt_f1_score <= 1.0),
    opt_f1_precision DOUBLE PRECISION NOT NULL CHECK (opt_f1_precision >= 0.0 AND opt_f1_precision <= 1.0),
    opt_f1_recall DOUBLE PRECISION NOT NULL CHECK (opt_f1_recall >= 0.0 AND opt_f1_recall <= 1.0),
    opt_f2_threshold DOUBLE PRECISION NOT NULL CHECK (opt_f2_threshold >= 0.0 AND opt_f2_threshold <= 1.0),
    opt_f2_score DOUBLE PRECISION NOT NULL CHECK (opt_f2_score >= 0.0 AND opt_f2_score <= 1.0),
    opt_f2_precision DOUBLE PRECISION NOT NULL CHECK (opt_f2_precision >= 0.0 AND opt_f2_precision <= 1.0),
    opt_f2_recall DOUBLE PRECISION NOT NULL CHECK (opt_f2_recall >= 0.0 AND opt_f2_recall <= 1.0),
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (model, fold_id)
);

CREATE INDEX IF NOT EXISTS idx_threshold_stab_run
    ON research.threshold_fold_stability (model_run_id);

CREATE TABLE IF NOT EXISTS research.dtw_trajectory_features (
    country VARCHAR(3) NOT NULL CHECK (char_length(country) = 3),
    year INTEGER NOT NULL CHECK (year >= 1960 AND year <= 2100),
    mean_density DOUBLE PRECISION NOT NULL,
    rd_intensity DOUBLE PRECISION NOT NULL,
    active_products INTEGER NOT NULL CHECK (active_products >= 0),
    mean_density_norm DOUBLE PRECISION NOT NULL,
    rd_intensity_norm DOUBLE PRECISION NOT NULL,
    active_products_norm DOUBLE PRECISION NOT NULL,
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country, year)
);

CREATE INDEX IF NOT EXISTS idx_dtw_features_country_year
    ON research.dtw_trajectory_features (country, year);

CREATE INDEX IF NOT EXISTS idx_dtw_features_run
    ON research.dtw_trajectory_features (model_run_id);

CREATE TABLE IF NOT EXISTS research.dtw_pairwise_distances (
    country_i VARCHAR(3) NOT NULL CHECK (char_length(country_i) = 3),
    country_j VARCHAR(3) NOT NULL CHECK (char_length(country_j) = 3),
    dtw_distance DOUBLE PRECISION NOT NULL CHECK (dtw_distance >= 0.0),
    window_size INTEGER NOT NULL CHECK (window_size > 0),
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_i, country_j)
);

CREATE INDEX IF NOT EXISTS idx_dtw_distances_run
    ON research.dtw_pairwise_distances (model_run_id);

CREATE TABLE IF NOT EXISTS research.dtw_run_clusters (
    country VARCHAR(3) PRIMARY KEY CHECK (char_length(country) = 3),
    cluster_id INTEGER NOT NULL CHECK (cluster_id >= 1),
    is_medoid SMALLINT NOT NULL CHECK (is_medoid IN (0, 1)),
    cophenetic_correlation DOUBLE PRECISION NOT NULL,
    pam_loss DOUBLE PRECISION NOT NULL CHECK (pam_loss >= 0.0),
    pam_medoids_json JSONB NOT NULL,
    model_run_id VARCHAR(64) NOT NULL REFERENCES research.model_runs (model_run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_dtw_run_clusters_run
    ON research.dtw_run_clusters (model_run_id);

COMMIT;
