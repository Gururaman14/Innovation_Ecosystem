BEGIN;

CREATE SCHEMA IF NOT EXISTS research;

SET LOCAL search_path TO research, public;

CREATE TABLE IF NOT EXISTS research.country_metadata (
    iso3 VARCHAR(3) PRIMARY KEY,
    country VARCHAR(100) NOT NULL UNIQUE,
    reporter_code INTEGER NOT NULL UNIQUE,
    region VARCHAR(100) NOT NULL,
    economic_group VARCHAR(100) NOT NULL,
    sample_status VARCHAR(50) NOT NULL,
    notes TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research.product_mapping (
    product_code INTEGER PRIMARY KEY,
    product_name VARCHAR(255) NOT NULL,
    category VARCHAR(100) NOT NULL,
    is_target SMALLINT NOT NULL CHECK (is_target IN (0, 1)),
    hs4_code INTEGER NOT NULL UNIQUE,
    hs4_description TEXT NOT NULL,
    sector VARCHAR(100) NOT NULL,
    is_target_product SMALLINT NOT NULL CHECK (is_target_product IN (0, 1))
);

CREATE INDEX IF NOT EXISTS idx_product_mapping_sector 
    ON research.product_mapping (sector);

CREATE TABLE IF NOT EXISTS research.sector_distribution (
    sector VARCHAR(100) PRIMARY KEY,
    total_obs INTEGER NOT NULL CHECK (total_obs >= 0),
    entry_events INTEGER NOT NULL CHECK (entry_events >= 0),
    entry_rate_pct DOUBLE PRECISION NOT NULL CHECK (entry_rate_pct >= 0.0),
    mean_density DOUBLE PRECISION NOT NULL CHECK (mean_density >= 0.0 AND mean_density <= 1.0)
);

CREATE TABLE IF NOT EXISTS research.dtw_cluster_assignments (
    country VARCHAR(3) PRIMARY KEY REFERENCES research.country_metadata (iso3) ON UPDATE CASCADE,
    cluster_id INTEGER NOT NULL CHECK (cluster_id >= 0),
    cluster_archetype VARCHAR(100) NOT NULL,
    mean_density_2024 DOUBLE PRECISION NOT NULL CHECK (mean_density_2024 >= 0.0),
    rd_expenditure_2024 DOUBLE PRECISION NOT NULL CHECK (rd_expenditure_2024 >= 0.0),
    active_hightech_products_2024 INTEGER NOT NULL CHECK (active_hightech_products_2024 >= 0),
    total_exports_billion_usd_2024 DOUBLE PRECISION NOT NULL CHECK (total_exports_billion_usd_2024 >= 0.0)
);

CREATE INDEX IF NOT EXISTS idx_dtw_cluster_id 
    ON research.dtw_cluster_assignments (cluster_id);

CREATE TABLE IF NOT EXISTS research.dtw_distance_matrix (
    country_iso3 VARCHAR(3) PRIMARY KEY REFERENCES research.country_metadata (iso3) ON UPDATE CASCADE,
    "BRA" DOUBLE PRECISION NOT NULL CHECK ("BRA" >= 0.0),
    "CHN" DOUBLE PRECISION NOT NULL CHECK ("CHN" >= 0.0),
    "CZE" DOUBLE PRECISION NOT NULL CHECK ("CZE" >= 0.0),
    "DEU" DOUBLE PRECISION NOT NULL CHECK ("DEU" >= 0.0),
    "FRA" DOUBLE PRECISION NOT NULL CHECK ("FRA" >= 0.0),
    "GBR" DOUBLE PRECISION NOT NULL CHECK ("GBR" >= 0.0),
    "IND" DOUBLE PRECISION NOT NULL CHECK ("IND" >= 0.0),
    "IRL" DOUBLE PRECISION NOT NULL CHECK ("IRL" >= 0.0),
    "ISR" DOUBLE PRECISION NOT NULL CHECK ("ISR" >= 0.0),
    "JPN" DOUBLE PRECISION NOT NULL CHECK ("JPN" >= 0.0),
    "KOR" DOUBLE PRECISION NOT NULL CHECK ("KOR" >= 0.0),
    "MEX" DOUBLE PRECISION NOT NULL CHECK ("MEX" >= 0.0),
    "MYS" DOUBLE PRECISION NOT NULL CHECK ("MYS" >= 0.0),
    "NLD" DOUBLE PRECISION NOT NULL CHECK ("NLD" >= 0.0),
    "POL" DOUBLE PRECISION NOT NULL CHECK ("POL" >= 0.0),
    "SGP" DOUBLE PRECISION NOT NULL CHECK ("SGP" >= 0.0),
    "TUR" DOUBLE PRECISION NOT NULL CHECK ("TUR" >= 0.0),
    "USA" DOUBLE PRECISION NOT NULL CHECK ("USA" >= 0.0)
);

CREATE TABLE IF NOT EXISTS research.test_evaluation_frozen_thresholds (
    model VARCHAR(50) PRIMARY KEY,
    test_observations_n INTEGER NOT NULL CHECK (test_observations_n > 0),
    test_entry_events_n INTEGER NOT NULL CHECK (test_entry_events_n >= 0),
    test_prevalence DOUBLE PRECISION NOT NULL CHECK (test_prevalence >= 0.0 AND test_prevalence <= 1.0),
    test_roc_auc DOUBLE PRECISION NOT NULL CHECK (test_roc_auc >= 0.0 AND test_roc_auc <= 1.0),
    test_pr_auc DOUBLE PRECISION NOT NULL CHECK (test_pr_auc >= 0.0 AND test_pr_auc <= 1.0),
    test_brier_score DOUBLE PRECISION NOT NULL CHECK (test_brier_score >= 0.0),
    frozen_f1_threshold DOUBLE PRECISION NOT NULL CHECK (frozen_f1_threshold >= 0.0 AND frozen_f1_threshold <= 1.0),
    test_precision_at_f1 DOUBLE PRECISION NOT NULL CHECK (test_precision_at_f1 >= 0.0 AND test_precision_at_f1 <= 1.0),
    test_recall_at_f1 DOUBLE PRECISION NOT NULL CHECK (test_recall_at_f1 >= 0.0 AND test_recall_at_f1 <= 1.0),
    test_f1_score DOUBLE PRECISION NOT NULL CHECK (test_f1_score >= 0.0 AND test_f1_score <= 1.0),
    test_tp_at_f1 INTEGER NOT NULL CHECK (test_tp_at_f1 >= 0),
    test_fp_at_f1 INTEGER NOT NULL CHECK (test_fp_at_f1 >= 0),
    frozen_f2_threshold DOUBLE PRECISION NOT NULL CHECK (frozen_f2_threshold >= 0.0 AND frozen_f2_threshold <= 1.0),
    test_precision_at_f2 DOUBLE PRECISION NOT NULL CHECK (test_precision_at_f2 >= 0.0 AND test_precision_at_f2 <= 1.0),
    test_recall_at_f2 DOUBLE PRECISION NOT NULL CHECK (test_recall_at_f2 >= 0.0 AND test_recall_at_f2 <= 1.0),
    test_f2_score DOUBLE PRECISION NOT NULL CHECK (test_f2_score >= 0.0 AND test_f2_score <= 1.0),
    test_tp_at_f2 INTEGER NOT NULL CHECK (test_tp_at_f2 >= 0),
    test_fp_at_f2 INTEGER NOT NULL CHECK (test_fp_at_f2 >= 0)
);

CREATE TABLE IF NOT EXISTS research.threshold_leakage_audit (
    model VARCHAR(50) NOT NULL REFERENCES research.test_evaluation_frozen_thresholds (model) ON UPDATE CASCADE,
    evaluation_type VARCHAR(50) NOT NULL,
    threshold_source VARCHAR(100) NOT NULL,
    applied_threshold DOUBLE PRECISION NOT NULL CHECK (applied_threshold >= 0.0 AND applied_threshold <= 1.0),
    test_precision DOUBLE PRECISION NOT NULL CHECK (test_precision >= 0.0 AND test_precision <= 1.0),
    test_recall DOUBLE PRECISION NOT NULL CHECK (test_recall >= 0.0 AND test_recall <= 1.0),
    test_f1_score DOUBLE PRECISION NOT NULL CHECK (test_f1_score >= 0.0 AND test_f1_score <= 1.0),
    test_f2_score DOUBLE PRECISION NOT NULL CHECK (test_f2_score >= 0.0 AND test_f2_score <= 1.0),
    true_positives INTEGER NOT NULL CHECK (true_positives >= 0),
    false_positives INTEGER NOT NULL CHECK (false_positives >= 0),
    methodological_validity VARCHAR(100) NOT NULL,
    PRIMARY KEY (model, evaluation_type)
);

CREATE TABLE IF NOT EXISTS research.test_predictions (
    country VARCHAR(3) NOT NULL REFERENCES research.country_metadata (iso3) ON UPDATE CASCADE,
    year INTEGER NOT NULL CHECK (year >= 2019 AND year <= 2024),
    product_code INTEGER NOT NULL REFERENCES research.product_mapping (product_code) ON UPDATE CASCADE,
    actual_entry SMALLINT NOT NULL CHECK (actual_entry IN (0, 1)),
    pred_prob_b2_macro DOUBLE PRECISION NOT NULL CHECK (pred_prob_b2_macro >= 0.0 AND pred_prob_b2_macro <= 1.0),
    pred_prob_b4_firth DOUBLE PRECISION NOT NULL CHECK (pred_prob_b4_firth >= 0.0 AND pred_prob_b4_firth <= 1.0),
    pred_prob_b6_elasticnet DOUBLE PRECISION NOT NULL CHECK (pred_prob_b6_elasticnet >= 0.0 AND pred_prob_b6_elasticnet <= 1.0),
    pred_prob_b7_xgboost DOUBLE PRECISION NOT NULL CHECK (pred_prob_b7_xgboost >= 0.0 AND pred_prob_b7_xgboost <= 1.0),
    PRIMARY KEY (country, year, product_code)
);

CREATE INDEX IF NOT EXISTS idx_test_predictions_country_year 
    ON research.test_predictions (country, year);

CREATE INDEX IF NOT EXISTS idx_test_predictions_product 
    ON research.test_predictions (product_code);

CREATE TABLE IF NOT EXISTS research.frozen_threshold_artifacts (
    artifact_id VARCHAR(100) PRIMARY KEY,
    version VARCHAR(20) NOT NULL,
    validation_data_sha256 CHAR(64) NOT NULL,
    created_timestamp_utc TIMESTAMPTZ NOT NULL,
    artifact_data JSONB NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_frozen_artifacts_jsonb 
    ON research.frozen_threshold_artifacts USING GIN (artifact_data);

COMMIT;

