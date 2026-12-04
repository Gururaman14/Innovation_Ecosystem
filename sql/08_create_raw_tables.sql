BEGIN;

CREATE SCHEMA IF NOT EXISTS raw;

SET LOCAL search_path TO raw, public;

CREATE TABLE IF NOT EXISTS raw.comtrade_annual_exports (
    reporter_code INTEGER NOT NULL CHECK (reporter_code > 0),
    period VARCHAR(16) NOT NULL CHECK (length(btrim(period)) > 0),
    cmd_code VARCHAR(20) NOT NULL CHECK (length(btrim(cmd_code)) > 0),
    flow_code VARCHAR(8) NOT NULL CHECK (length(btrim(flow_code)) > 0),
    partner_code INTEGER NOT NULL,
    partner2_code INTEGER NOT NULL,
    customs_code VARCHAR(16) NOT NULL CHECK (length(btrim(customs_code)) > 0),
    mot_code INTEGER NOT NULL,
    is_total BOOLEAN NOT NULL CHECK (is_total = (cmd_code = 'TOTAL')),
    type_code VARCHAR(8),
    freq_code VARCHAR(8),
    ref_period_id INTEGER,
    ref_year INTEGER,
    ref_month INTEGER,
    classification_code VARCHAR(16),
    classification_search_code VARCHAR(16),
    is_original_classification BOOLEAN,
    mos_code VARCHAR(16),
    qty_unit_code INTEGER,
    qty DOUBLE PRECISION,
    is_qty_estimated BOOLEAN,
    alt_qty_unit_code INTEGER,
    alt_qty DOUBLE PRECISION,
    is_alt_qty_estimated BOOLEAN,
    net_wgt DOUBLE PRECISION,
    is_net_wgt_estimated BOOLEAN,
    gross_wgt DOUBLE PRECISION,
    is_gross_wgt_estimated BOOLEAN,
    cif_value DOUBLE PRECISION,
    fob_value DOUBLE PRECISION,
    primary_value DOUBLE PRECISION,
    legacy_estimation_flag INTEGER,
    is_reported BOOLEAN,
    is_aggregate BOOLEAN,
    raw_payload JSONB NOT NULL,
    source_filename VARCHAR(255) NOT NULL CHECK (length(btrim(source_filename)) > 0),
    source_file_sha256 CHAR(64) NOT NULL CHECK (char_length(source_file_sha256) = 64),
    batch_reporter_code INTEGER,
    batch_period INTEGER,
    batch_record_count INTEGER CHECK (batch_record_count IS NULL OR batch_record_count >= 0),
    retrieved_utc TIMESTAMPTZ,
    ingested_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (
        reporter_code,
        period,
        cmd_code,
        flow_code,
        partner_code,
        partner2_code,
        customs_code,
        mot_code
    )
);

CREATE INDEX IF NOT EXISTS idx_raw_comtrade_reporter_period
    ON raw.comtrade_annual_exports (reporter_code, period);

CREATE INDEX IF NOT EXISTS idx_raw_comtrade_cmd_code
    ON raw.comtrade_annual_exports (cmd_code);

CREATE INDEX IF NOT EXISTS idx_raw_comtrade_is_total_ref_year
    ON raw.comtrade_annual_exports (is_total, ref_year);

CREATE INDEX IF NOT EXISTS idx_raw_comtrade_source_filename
    ON raw.comtrade_annual_exports (source_filename);

CREATE TABLE IF NOT EXISTS raw.wdi_indicators_long (
    country_code VARCHAR(10) NOT NULL CHECK (length(btrim(country_code)) > 0),
    country VARCHAR(100) NOT NULL CHECK (length(btrim(country)) > 0),
    year INTEGER NOT NULL CHECK (year >= 1960 AND year <= 2100),
    variable VARCHAR(100) NOT NULL CHECK (length(btrim(variable)) > 0),
    indicator VARCHAR(50) NOT NULL CHECK (length(btrim(indicator)) > 0),
    value DOUBLE PRECISION,
    source_filename VARCHAR(255) NOT NULL CHECK (length(btrim(source_filename)) > 0),
    source_file_sha256 CHAR(64) NOT NULL CHECK (char_length(source_file_sha256) = 64),
    ingested_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_code, year, variable)
);

CREATE INDEX IF NOT EXISTS idx_raw_wdi_year
    ON raw.wdi_indicators_long (year);

CREATE INDEX IF NOT EXISTS idx_raw_wdi_variable
    ON raw.wdi_indicators_long (variable);

CREATE INDEX IF NOT EXISTS idx_raw_wdi_indicator
    ON raw.wdi_indicators_long (indicator);

CREATE TABLE IF NOT EXISTS raw.raw_import_audit (
    audit_id BIGSERIAL PRIMARY KEY,
    import_run_id VARCHAR(64) NOT NULL CHECK (length(btrim(import_run_id)) > 0),
    source_name VARCHAR(50) NOT NULL CHECK (
        source_name IN (
            'comtrade',
            'wdi',
            'indicator_dictionary',
            'country_reference',
            'product_reference'
        )
    ),
    target_table VARCHAR(100) NOT NULL CHECK (length(btrim(target_table)) > 0),
    source_path TEXT NOT NULL,
    file_count INTEGER NOT NULL CHECK (file_count >= 0),
    record_count INTEGER NOT NULL CHECK (record_count >= 0),
    duplicates_resolved INTEGER NOT NULL DEFAULT 0 CHECK (duplicates_resolved >= 0),
    checksum_sha256 CHAR(64) NOT NULL CHECK (char_length(checksum_sha256) = 64),
    status VARCHAR(32) NOT NULL CHECK (
        status IN ('SUCCEEDED', 'DRY_RUN_ROLLED_BACK', 'FAILED')
    ),
    dry_run BOOLEAN NOT NULL DEFAULT FALSE,
    imported_at_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    notes TEXT
);

CREATE INDEX IF NOT EXISTS idx_raw_import_audit_run
    ON raw.raw_import_audit (import_run_id);

CREATE INDEX IF NOT EXISTS idx_raw_import_audit_source_time
    ON raw.raw_import_audit (source_name, imported_at_utc DESC);

COMMIT;
