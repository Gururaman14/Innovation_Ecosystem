BEGIN;

CREATE SCHEMA IF NOT EXISTS raw;

SET LOCAL search_path TO raw, public;

CREATE TABLE IF NOT EXISTS raw.indicator_dictionary (
    variable VARCHAR(100) PRIMARY KEY CHECK (length(btrim(variable)) > 0),
    indicator_code VARCHAR(100) NOT NULL CHECK (length(btrim(indicator_code)) > 0),
    source VARCHAR(100) NOT NULL,
    unit VARCHAR(100) NOT NULL,
    domain VARCHAR(100) NOT NULL,
    alignment VARCHAR(100) NOT NULL,
    description TEXT NOT NULL,
    unresolved_notes TEXT NOT NULL,
    source_filename VARCHAR(255) NOT NULL CHECK (length(btrim(source_filename)) > 0),
    source_file_sha256 CHAR(64) NOT NULL CHECK (char_length(source_file_sha256) = 64),
    ingested_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_raw_indicator_dictionary_source
    ON raw.indicator_dictionary (source);

CREATE INDEX IF NOT EXISTS idx_raw_indicator_dictionary_domain
    ON raw.indicator_dictionary (domain);

CREATE TABLE IF NOT EXISTS raw.country_reference (
    iso3 VARCHAR(3) PRIMARY KEY CHECK (char_length(iso3) = 3),
    country VARCHAR(100) NOT NULL UNIQUE,
    reporter_code INTEGER NOT NULL UNIQUE CHECK (reporter_code > 0),
    region VARCHAR(100) NOT NULL,
    economic_group VARCHAR(100) NOT NULL,
    sample_status VARCHAR(50) NOT NULL,
    notes TEXT NOT NULL,
    source_filename VARCHAR(255) NOT NULL CHECK (length(btrim(source_filename)) > 0),
    source_file_sha256 CHAR(64) NOT NULL CHECK (char_length(source_file_sha256) = 64),
    ingested_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raw.product_reference (
    product_code VARCHAR(16) PRIMARY KEY CHECK (length(btrim(product_code)) > 0),
    product_code_int INTEGER NOT NULL UNIQUE,
    hs4_code VARCHAR(16) NOT NULL UNIQUE CHECK (length(btrim(hs4_code)) > 0),
    product_name VARCHAR(255) NOT NULL,
    category VARCHAR(100) NOT NULL,
    is_target SMALLINT NOT NULL CHECK (is_target IN (0, 1)),
    hs4_description TEXT NOT NULL,
    sector VARCHAR(100) NOT NULL,
    is_target_product SMALLINT NOT NULL CHECK (is_target_product IN (0, 1)),
    source_filename VARCHAR(255) NOT NULL CHECK (length(btrim(source_filename)) > 0),
    source_file_sha256 CHAR(64) NOT NULL CHECK (char_length(source_file_sha256) = 64),
    ingested_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_utc TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_raw_product_reference_sector
    ON raw.product_reference (sector);

CREATE INDEX IF NOT EXISTS idx_raw_product_reference_is_target
    ON raw.product_reference (is_target);

COMMIT;
