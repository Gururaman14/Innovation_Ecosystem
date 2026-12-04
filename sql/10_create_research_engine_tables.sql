BEGIN;

CREATE SCHEMA IF NOT EXISTS research;

SET LOCAL search_path TO research, public;

CREATE TABLE IF NOT EXISTS research.pipeline_runs (
    run_id VARCHAR(64) PRIMARY KEY CHECK (length(btrim(run_id)) > 0),
    pipeline_name VARCHAR(100) NOT NULL CHECK (length(btrim(pipeline_name)) > 0),
    backend VARCHAR(32) NOT NULL CHECK (backend IN ('filesystem', 'postgresql', 'memory')),
    status VARCHAR(32) NOT NULL CHECK (status IN ('RUNNING', 'SUCCEEDED', 'FAILED', 'ROLLED_BACK')),
    stage_summary JSONB NOT NULL DEFAULT '{}'::jsonb,
    source_checksums JSONB NOT NULL DEFAULT '{}'::jsonb,
    started_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    completed_utc TIMESTAMPTZ,
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_status_started
    ON research.pipeline_runs (status, started_utc);

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_name_started
    ON research.pipeline_runs (pipeline_name, started_utc);

CREATE TABLE IF NOT EXISTS research.dataset_registry (
    registry_id BIGSERIAL PRIMARY KEY,
    dataset_id VARCHAR(100) NOT NULL CHECK (length(btrim(dataset_id)) > 0),
    version_id VARCHAR(64) NOT NULL CHECK (length(btrim(version_id)) > 0),
    table_name VARCHAR(128) NOT NULL CHECK (length(btrim(table_name)) > 0),
    run_id VARCHAR(64) NOT NULL REFERENCES research.pipeline_runs (run_id) ON UPDATE CASCADE,
    row_count BIGINT NOT NULL CHECK (row_count >= 0),
    column_count INTEGER NOT NULL CHECK (column_count > 0),
    schema_signature TEXT NOT NULL CHECK (length(btrim(schema_signature)) > 0),
    source_checksums JSONB NOT NULL DEFAULT '{}'::jsonb,
    output_checksum CHAR(64) NOT NULL CHECK (char_length(output_checksum) = 64),
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    status VARCHAR(32) NOT NULL CHECK (status IN ('STAGED', 'PUBLISHED', 'SUPERSEDED', 'FAILED')),
    created_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    published_utc TIMESTAMPTZ,
    notes TEXT,
    UNIQUE (dataset_id, version_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_dataset_registry_active
    ON research.dataset_registry (dataset_id)
    WHERE is_active = TRUE;

CREATE INDEX IF NOT EXISTS idx_dataset_registry_dataset_created
    ON research.dataset_registry (dataset_id, created_utc);

CREATE INDEX IF NOT EXISTS idx_dataset_registry_run_id
    ON research.dataset_registry (run_id);

CREATE TABLE IF NOT EXISTS research.layer_a_capability_panel (
    country VARCHAR(3) NOT NULL CHECK (char_length(country) = 3),
    year INTEGER NOT NULL CHECK (year >= 1960 AND year <= 2100),
    product_code VARCHAR(16) NOT NULL CHECK (length(btrim(product_code)) > 0),
    export_value_usd DOUBLE PRECISION NOT NULL CHECK (export_value_usd >= 0.0),
    trade_status VARCHAR(32) NOT NULL CHECK (length(btrim(trade_status)) > 0),
    total_merchandise_exports_usd DOUBLE PRECISION NOT NULL CHECK (total_merchandise_exports_usd >= 0.0),
    product_name VARCHAR(255) NOT NULL,
    category VARCHAR(100) NOT NULL,
    is_target SMALLINT NOT NULL CHECK (is_target IN (0, 1)),
    rca DOUBLE PRECISION CHECK (rca IS NULL OR rca >= 0.0),
    capability DOUBLE PRECISION CHECK (capability IS NULL OR capability IN (0.0, 1.0)),
    run_id VARCHAR(64) NOT NULL REFERENCES research.pipeline_runs (run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country, year, product_code)
);

CREATE INDEX IF NOT EXISTS idx_layer_a_cap_year
    ON research.layer_a_capability_panel (year);

CREATE INDEX IF NOT EXISTS idx_layer_a_cap_country_year
    ON research.layer_a_capability_panel (country, year);

CREATE INDEX IF NOT EXISTS idx_layer_a_cap_is_target_year
    ON research.layer_a_capability_panel (is_target, year);

CREATE INDEX IF NOT EXISTS idx_layer_a_cap_run_id
    ON research.layer_a_capability_panel (run_id);

CREATE TABLE IF NOT EXISTS research.layer_a_gravity_panel (
    country VARCHAR(3) NOT NULL CHECK (char_length(country) = 3),
    year INTEGER NOT NULL CHECK (year >= 1960 AND year <= 2100),
    product_code VARCHAR(16) NOT NULL CHECK (length(btrim(product_code)) > 0),
    export_value_usd DOUBLE PRECISION NOT NULL CHECK (export_value_usd >= 0.0),
    trade_status VARCHAR(32) NOT NULL CHECK (length(btrim(trade_status)) > 0),
    total_merchandise_exports_usd DOUBLE PRECISION NOT NULL CHECK (total_merchandise_exports_usd >= 0.0),
    product_name VARCHAR(255) NOT NULL,
    category VARCHAR(100) NOT NULL,
    is_target SMALLINT NOT NULL CHECK (is_target IN (0, 1)),
    rca DOUBLE PRECISION CHECK (rca IS NULL OR rca >= 0.0),
    capability DOUBLE PRECISION CHECK (capability IS NULL OR capability IN (0.0, 1.0)),
    density_lag2 DOUBLE PRECISION CHECK (density_lag2 IS NULL OR (density_lag2 >= 0.0 AND density_lag2 <= 1.0)),
    lagged_density DOUBLE PRECISION CHECK (lagged_density IS NULL OR (lagged_density >= 0.0 AND lagged_density <= 1.0)),
    fdi_lag2 DOUBLE PRECISION,
    fixed_broadband_lag2 DOUBLE PRECISION,
    gdp_current_usd_lag2 DOUBLE PRECISION,
    government_education_lag2 DOUBLE PRECISION,
    hightech_exports_lag2 DOUBLE PRECISION,
    internet_users_lag2 DOUBLE PRECISION,
    manufacturing_value_added_lag2 DOUBLE PRECISION,
    merchandise_exports_total_lag2 DOUBLE PRECISION,
    patent_nonresident_lag2 DOUBLE PRECISION,
    patent_resident_lag2 DOUBLE PRECISION,
    population_total_lag2 DOUBLE PRECISION,
    rd_expenditure_lag2 DOUBLE PRECISION,
    researchers_rd_lag2 DOUBLE PRECISION,
    scientific_publications_lag2 DOUBLE PRECISION,
    tertiary_enrolment_lag2 DOUBLE PRECISION,
    trade_openness_lag2 DOUBLE PRECISION,
    log_export_value DOUBLE PRECISION NOT NULL CHECK (log_export_value >= 0.0),
    run_id VARCHAR(64) NOT NULL REFERENCES research.pipeline_runs (run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country, year, product_code)
);

CREATE INDEX IF NOT EXISTS idx_layer_a_grav_year_country
    ON research.layer_a_gravity_panel (year, country);

CREATE INDEX IF NOT EXISTS idx_layer_a_grav_year_target
    ON research.layer_a_gravity_panel (year, is_target);

CREATE INDEX IF NOT EXISTS idx_layer_a_grav_product_year
    ON research.layer_a_gravity_panel (product_code, year);

CREATE INDEX IF NOT EXISTS idx_layer_a_grav_run_id
    ON research.layer_a_gravity_panel (run_id);

CREATE TABLE IF NOT EXISTS research.loco_density_all_years (
    country VARCHAR(3) NOT NULL CHECK (char_length(country) = 3),
    year INTEGER NOT NULL CHECK (year >= 1960 AND year <= 2100),
    product_code VARCHAR(16) NOT NULL CHECK (length(btrim(product_code)) > 0),
    density DOUBLE PRECISION NOT NULL CHECK (density >= 0.0 AND density <= 1.0),
    run_id VARCHAR(64) NOT NULL REFERENCES research.pipeline_runs (run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country, year, product_code)
);

CREATE INDEX IF NOT EXISTS idx_loco_density_year
    ON research.loco_density_all_years (year);

CREATE INDEX IF NOT EXISTS idx_loco_density_country_year
    ON research.loco_density_all_years (country, year);

CREATE INDEX IF NOT EXISTS idx_loco_density_run_id
    ON research.loco_density_all_years (run_id);

CREATE TABLE IF NOT EXISTS research.layer_b_target_panel (
    country VARCHAR(3) NOT NULL CHECK (char_length(country) = 3),
    year INTEGER NOT NULL CHECK (year >= 1960 AND year <= 2100),
    product_code VARCHAR(16) NOT NULL CHECK (length(btrim(product_code)) > 0),
    export_value_usd DOUBLE PRECISION NOT NULL CHECK (export_value_usd >= 0.0),
    trade_status VARCHAR(32) NOT NULL CHECK (length(btrim(trade_status)) > 0),
    total_merchandise_exports_usd DOUBLE PRECISION NOT NULL CHECK (total_merchandise_exports_usd >= 0.0),
    product_name VARCHAR(255) NOT NULL,
    sector VARCHAR(100) NOT NULL,
    is_target SMALLINT NOT NULL CHECK (is_target IN (0, 1)),
    rca DOUBLE PRECISION CHECK (rca IS NULL OR rca >= 0.0),
    capability DOUBLE PRECISION CHECK (capability IS NULL OR capability IN (0.0, 1.0)),
    density_lag2 DOUBLE PRECISION CHECK (density_lag2 IS NULL OR (density_lag2 >= 0.0 AND density_lag2 <= 1.0)),
    lagged_density DOUBLE PRECISION CHECK (lagged_density IS NULL OR (lagged_density >= 0.0 AND lagged_density <= 1.0)),
    capability_lag2 DOUBLE PRECISION CHECK (capability_lag2 IS NULL OR capability_lag2 IN (0.0, 1.0)),
    product_entry DOUBLE PRECISION CHECK (product_entry IS NULL OR product_entry IN (0.0, 1.0)),
    fdi_lag2 DOUBLE PRECISION,
    fixed_broadband_lag2 DOUBLE PRECISION,
    gdp_current_usd_lag2 DOUBLE PRECISION,
    government_education_lag2 DOUBLE PRECISION,
    hightech_exports_lag2 DOUBLE PRECISION,
    internet_users_lag2 DOUBLE PRECISION,
    manufacturing_value_added_lag2 DOUBLE PRECISION,
    merchandise_exports_total_lag2 DOUBLE PRECISION,
    patent_nonresident_lag2 DOUBLE PRECISION,
    patent_resident_lag2 DOUBLE PRECISION,
    population_total_lag2 DOUBLE PRECISION,
    rd_expenditure_lag2 DOUBLE PRECISION,
    researchers_rd_lag2 DOUBLE PRECISION,
    scientific_publications_lag2 DOUBLE PRECISION,
    tertiary_enrolment_lag2 DOUBLE PRECISION,
    trade_openness_lag2 DOUBLE PRECISION,
    run_id VARCHAR(64) NOT NULL REFERENCES research.pipeline_runs (run_id) ON UPDATE CASCADE,
    published_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country, year, product_code)
);

CREATE INDEX IF NOT EXISTS idx_layer_b_target_year_country
    ON research.layer_b_target_panel (year, country);

CREATE INDEX IF NOT EXISTS idx_layer_b_target_year_cap_lag2
    ON research.layer_b_target_panel (year, capability_lag2);

CREATE INDEX IF NOT EXISTS idx_layer_b_target_sector
    ON research.layer_b_target_panel (sector);

CREATE INDEX IF NOT EXISTS idx_layer_b_target_run_id
    ON research.layer_b_target_panel (run_id);

CREATE OR REPLACE VIEW research.v_layer_b_at_risk_complete AS
SELECT
    country,
    year,
    product_code,
    export_value_usd,
    trade_status,
    total_merchandise_exports_usd,
    product_name,
    sector,
    is_target,
    rca,
    capability,
    density_lag2,
    lagged_density,
    capability_lag2,
    product_entry,
    fdi_lag2,
    fixed_broadband_lag2,
    gdp_current_usd_lag2,
    government_education_lag2,
    hightech_exports_lag2,
    internet_users_lag2,
    manufacturing_value_added_lag2,
    merchandise_exports_total_lag2,
    patent_nonresident_lag2,
    patent_resident_lag2,
    population_total_lag2,
    rd_expenditure_lag2,
    researchers_rd_lag2,
    scientific_publications_lag2,
    tertiary_enrolment_lag2,
    trade_openness_lag2
FROM research.layer_b_target_panel
WHERE capability_lag2 = 0.0
  AND product_entry IS NOT NULL
  AND lagged_density IS NOT NULL
  AND rd_expenditure_lag2 IS NOT NULL;

COMMIT;
