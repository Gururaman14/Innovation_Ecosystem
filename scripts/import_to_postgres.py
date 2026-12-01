"""
Controlled PostgreSQL Data Importer for the Innovation Ecosystem Analytics project.

This script implements safe, parameterized, transaction-isolated ingestion of the
nine audited research datasets into the local PostgreSQL database 'innovation_ecosystem'
within the dedicated 'research' schema.

Key Safeguards:
1. Pre-ingestion SHA-256 cryptographic hash and record-count verification of all source files.
2. Strict database and schema validation (rejects any target other than 'innovation_ecosystem.research').
3. Empty-table precondition check: aborts if any destination table contains existing records.
4. Topological dependency order (Level 0 anchors -> Level 1 children -> Level 2 document store).
5. Single atomic transaction: all 2,115 records commit together or roll back completely on any failure.
6. Parameterized SQL insertions via psycopg2 (zero string interpolation of data).
7. Credential sanitization in all log and exception outputs.
8. No automatic execution on import (isolated entry point).
"""

import os
import sys
import json
import hashlib
import logging
from typing import Dict, Any, List, Tuple, Optional, Callable, Union
from pathlib import Path
import pandas as pd

try:
    import psycopg2
    from psycopg2.extras import execute_values
except ImportError:
    psycopg2 = None
    execute_values = None


logger = logging.getLogger("importer.postgresql")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


DEFAULT_DATABASE = "innovation_ecosystem"
DEFAULT_SCHEMA = "research"
DEFAULT_HOST = "localhost"
DEFAULT_PORT = 5432
DEFAULT_USER = "postgres"
DEFAULT_CONNECT_TIMEOUT = 5

# Approved cryptographic hash registry (SHA-256) established in Phase 7.3D.3A
APPROVED_HASH_REGISTRY: Dict[str, str] = {
    "data/metadata/country_list.csv": "bec0b92fa8fead070fa7bd2f2f3c6ae51dde84249fc01f32a65e2a2d85d56af2",
    "data/metadata/hs4_product_mapping.csv": "6c3282ed311204edaa0ee77d4349be22b89af31c07135e87f25a7d900dd756ed",
    "results/robustness/sector_entry_distribution.csv": "ac88e3705a6d3c3d32838330a4963faa07b7d43e869436e65b496387c62a0738",
    "results/trajectories/dtw_cluster_assignments.csv": "6bf1af7365fdbe19f21e35411c0f845fe407efc4c6342335b740689bce21ff85",
    "results/trajectories/dtw_distance_matrix.csv": "449f2274e3c2f6cafb0978f0b36c2a23eae7fef3f4a045bd19614245f3148124",
    "results/decision_analytics/test_evaluation_frozen_thresholds.csv": "7a3321a6ecfeccbcda1eb1da959d183a3ec0b8913bb81b35bb4677fc765af110",
    "results/decision_analytics/threshold_leakage_audit_comparison.csv": "aa65c4b2b1026c4dd4a47af3dd47eb2edd1f90dd99fb5fec28d5e2c817adc6e4",
    "results/machine_learning/test_predictions_untouched.csv": "8d9f09fad15c4d2e65eb8c520764c09fa0e69b00cbb26a020c889694e12437e4",
    "artifacts/threshold_selection.json": "375a37f5ff03d6429689b2053e0eb55b30865961e71c85e9ea9b122042dee998",
}

# Approved record count expectations
EXPECTED_COUNTS: Dict[str, int] = {
    "country_metadata": 18,
    "product_mapping": 324,
    "sector_distribution": 7,
    "test_evaluation_frozen_thresholds": 4,
    "dtw_cluster_assignments": 18,
    "dtw_distance_matrix": 18,
    "threshold_leakage_audit": 12,
    "test_predictions": 1713,
    "frozen_threshold_artifacts": 1,
}

# Topological dependency order for controlled insertion
TOPOLOGICAL_IMPORT_ORDER: List[Tuple[str, str, str]] = [
    # (dataset_key, source_rel_path, target_table_name)
    ("country_metadata", "data/metadata/country_list.csv", "country_metadata"),
    ("product_mapping", "data/metadata/hs4_product_mapping.csv", "product_mapping"),
    ("sector_distribution", "results/robustness/sector_entry_distribution.csv", "sector_distribution"),
    ("test_evaluation_frozen_thresholds", "results/decision_analytics/test_evaluation_frozen_thresholds.csv", "test_evaluation_frozen_thresholds"),
    ("dtw_cluster_assignments", "results/trajectories/dtw_cluster_assignments.csv", "dtw_cluster_assignments"),
    ("dtw_distance_matrix", "results/trajectories/dtw_distance_matrix.csv", "dtw_distance_matrix"),
    ("threshold_leakage_audit", "results/decision_analytics/threshold_leakage_audit_comparison.csv", "threshold_leakage_audit"),
    ("test_predictions", "results/machine_learning/test_predictions_untouched.csv", "test_predictions"),
    ("frozen_threshold_artifacts", "artifacts/threshold_selection.json", "frozen_threshold_artifacts"),
]

# Exact 18 uppercase ISO3 columns for DTW distance matrix
DTW_ISO3_COLUMNS: List[str] = [
    "BRA", "CHN", "CZE", "DEU", "FRA", "GBR", "IND", "IRL", "ISR",
    "JPN", "KOR", "MEX", "MYS", "NLD", "POL", "SGP", "TUR", "USA",
]


class SourceIntegrityError(Exception):
    """Raised when source files are missing, hashes mismatch, or counts differ."""
    pass


class DatabasePreconditionError(Exception):
    """Raised when destination database, schema, or empty-table preconditions fail."""
    pass


class ImportExecutionError(Exception):
    """Raised when data transformation, insertion, or verification fails."""
    pass


def compute_sha256(filepath: Union[str, Path]) -> str:
    """Calculate the SHA-256 hash of a file reading in binary chunks."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def sanitize_error_message(message: str, password: Optional[str] = None) -> str:
    """Strip password and sensitive connection details from error strings."""
    sanitized = message
    if password:
        sanitized = sanitized.replace(password, "********")
    return sanitized


def verify_source_integrity(base_dir: Union[str, Path] = ".") -> Dict[str, Any]:
    """
    Verify existence, cryptographic SHA-256 hash, and record counts for all 9 sources.
    Returns a dictionary of validated source data objects.
    Raises SourceIntegrityError if any check fails.
    """
    base_path = Path(base_dir)
    loaded_sources: Dict[str, Any] = {}

    logger.info("Initiating pre-ingestion source integrity validation across 9 datasets")

    for rel_path, expected_hash in APPROVED_HASH_REGISTRY.items():
        full_path = base_path / rel_path
        if not full_path.exists():
            msg = f"Approved source file missing: {full_path}"
            logger.error(msg)
            raise SourceIntegrityError(msg)

        actual_hash = compute_sha256(full_path)
        if actual_hash != expected_hash:
            msg = (
                f"SHA-256 mismatch for source '{rel_path}': "
                f"expected {expected_hash}, got {actual_hash}"
            )
            logger.error(msg)
            raise SourceIntegrityError(msg)

    # Load and validate record counts
    for dataset_key, rel_path, _ in TOPOLOGICAL_IMPORT_ORDER:
        full_path = base_path / rel_path
        expected_n = EXPECTED_COUNTS[dataset_key]

        if rel_path.endswith(".csv"):
            df = pd.read_csv(full_path)
            actual_n = len(df)
            if actual_n != expected_n:
                msg = f"Record count mismatch for '{dataset_key}': expected {expected_n}, got {actual_n}"
                logger.error(msg)
                raise SourceIntegrityError(msg)
            loaded_sources[dataset_key] = df
        elif rel_path.endswith(".json"):
            with open(full_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                msg = f"JSON root for '{dataset_key}' must be a dictionary, got {type(data).__name__}"
                logger.error(msg)
                raise SourceIntegrityError(msg)
            loaded_sources[dataset_key] = data

    logger.info("All 9 source datasets cryptographically verified (Total records: %d)", sum(EXPECTED_COUNTS.values()))
    return loaded_sources


def verify_empty_precondition(cursor: Any, schema: str = DEFAULT_SCHEMA) -> None:
    """
    Assert that all nine destination tables in the target schema are completely empty.
    Raises DatabasePreconditionError if any table contains existing rows.
    """
    logger.info("Verifying empty-table precondition across '%s' schema tables", schema)
    non_empty_tables = []

    for _, _, table_name in TOPOLOGICAL_IMPORT_ORDER:
        cursor.execute(f"SELECT count(*) FROM {schema}.{table_name};")
        row = cursor.fetchone()
        count = row[0] if row else 0
        if count > 0:
            non_empty_tables.append((table_name, count))

    if non_empty_tables:
        details = ", ".join(f"{tbl}: {cnt} rows" for tbl, cnt in non_empty_tables)
        msg = (
            f"Empty-table precondition failed in schema '{schema}'. "
            f"Existing data detected: [{details}]. Aborting import to protect database state."
        )
        logger.error(msg)
        raise DatabasePreconditionError(msg)

    logger.info("Precondition verified: all 9 destination tables are clean and empty.")


def prepare_dataset_payload(dataset_key: str, data: Any) -> Tuple[List[str], List[Tuple[Any, ...]]]:
    """
    Prepare strongly-typed column lists and row tuples for parameterized insertion.
    Strictly preserves precision, casing, and relational contracts.
    """
    if dataset_key == "country_metadata":
        cols = ["iso3", "country", "reporter_code", "region", "economic_group", "sample_status", "notes"]
        rows = [
            (
                str(row["iso3"]).strip(),
                str(row["country"]).strip(),
                int(row["reporter_code"]),
                str(row["region"]).strip(),
                str(row["economic_group"]).strip(),
                str(row["sample_status"]).strip(),
                str(row["notes"]).strip(),
            )
            for _, row in data.iterrows()
        ]
        return cols, rows

    elif dataset_key == "product_mapping":
        cols = ["product_code", "product_name", "category", "is_target", "hs4_code", "hs4_description", "sector", "is_target_product"]
        rows = [
            (
                int(row["product_code"]),
                str(row["product_name"]).strip(),
                str(row["category"]).strip(),
                int(row["is_target"]),
                int(row["hs4_code"]),
                str(row["hs4_description"]).strip(),
                str(row["sector"]).strip(),
                int(row["is_target_product"]),
            )
            for _, row in data.iterrows()
        ]
        return cols, rows

    elif dataset_key == "sector_distribution":
        cols = ["sector", "total_obs", "entry_events", "entry_rate_pct", "mean_density"]
        rows = [
            (
                str(row["sector"]).strip(),
                int(row["Total_Obs"]),
                int(row["Entry_Events"]),
                float(row["Entry_Rate_Pct"]),
                float(row["Mean_Density"]),
            )
            for _, row in data.iterrows()
        ]
        return cols, rows

    elif dataset_key == "test_evaluation_frozen_thresholds":
        cols = [
            "model", "test_observations_n", "test_entry_events_n", "test_prevalence",
            "test_roc_auc", "test_pr_auc", "test_brier_score", "frozen_f1_threshold",
            "test_precision_at_f1", "test_recall_at_f1", "test_f1_score",
            "test_tp_at_f1", "test_fp_at_f1", "frozen_f2_threshold",
            "test_precision_at_f2", "test_recall_at_f2", "test_f2_score",
            "test_tp_at_f2", "test_fp_at_f2"
        ]
        rows = [
            (
                str(row["Model"]).strip(),
                int(row["Test_Observations_N"]),
                int(row["Test_Entry_Events_N"]),
                float(row["Test_Prevalence"]),
                float(row["Test_ROC_AUC"]),
                float(row["Test_PR_AUC"]),
                float(row["Test_Brier_Score"]),
                float(row["Frozen_F1_Threshold"]),
                float(row["Test_Precision_at_F1"]),
                float(row["Test_Recall_at_F1"]),
                float(row["Test_F1_Score"]),
                int(row["Test_TP_at_F1"]),
                int(row["Test_FP_at_F1"]),
                float(row["Frozen_F2_Threshold"]),
                float(row["Test_Precision_at_F2"]),
                float(row["Test_Recall_at_F2"]),
                float(row["Test_F2_Score"]),
                int(row["Test_TP_at_F2"]),
                int(row["Test_FP_at_F2"]),
            )
            for _, row in data.iterrows()
        ]
        return cols, rows

    elif dataset_key == "dtw_cluster_assignments":
        cols = ["country", "cluster_id", "cluster_archetype", "mean_density_2024", "rd_expenditure_2024", "active_hightech_products_2024", "total_exports_billion_usd_2024"]
        rows = [
            (
                str(row["Country"]).strip(),
                int(row["Cluster_ID"]),
                str(row["Cluster_Archetype"]).strip(),
                float(row["Mean_Density_2024"]),
                float(row["RD_Expenditure_2024"]),
                int(row["Active_HighTech_Products_2024"]),
                float(row["Total_Exports_Billion_USD_2024"]),
            )
            for _, row in data.iterrows()
        ]
        return cols, rows

    elif dataset_key == "dtw_distance_matrix":
        # First column is country_iso3, followed by 18 double-quoted uppercase ISO3 columns
        cols = ["country_iso3"] + [f'"{iso3}"' for iso3 in DTW_ISO3_COLUMNS]
        rows = []
        for _, row in data.iterrows():
            iso3_id = str(row["Unnamed: 0"]).strip()
            distances = tuple(float(row[iso3]) for iso3 in DTW_ISO3_COLUMNS)
            rows.append((iso3_id, *distances))
        return cols, rows

    elif dataset_key == "threshold_leakage_audit":
        cols = [
            "model", "evaluation_type", "threshold_source", "applied_threshold",
            "test_precision", "test_recall", "test_f1_score", "test_f2_score",
            "true_positives", "false_positives", "methodological_validity"
        ]
        rows = [
            (
                str(row["Model"]).strip(),
                str(row["Evaluation_Type"]).strip(),
                str(row["Threshold_Source"]).strip(),
                float(row["Applied_Threshold"]),
                float(row["Test_Precision"]),
                float(row["Test_Recall"]),
                float(row["Test_F1_Score"]),
                float(row["Test_F2_Score"]),
                int(row["True_Positives"]),
                int(row["False_Positives"]),
                str(row["Methodological_Validity"]).strip(),
            )
            for _, row in data.iterrows()
        ]
        return cols, rows

    elif dataset_key == "test_predictions":
        cols = ["country", "year", "product_code", "actual_entry", "pred_prob_b2_macro", "pred_prob_b4_firth", "pred_prob_b6_elasticnet", "pred_prob_b7_xgboost"]
        rows = [
            (
                str(row["country"]).strip(),
                int(row["year"]),
                int(row["product_code"]),
                int(row["actual_entry"]),
                float(row["pred_prob_b2_macro"]),
                float(row["pred_prob_b4_firth"]),
                float(row["pred_prob_b6_elasticnet"]),
                float(row["pred_prob_b7_xgboost"]),
            )
            for _, row in data.iterrows()
        ]
        return cols, rows

    elif dataset_key == "frozen_threshold_artifacts":
        meta = data.get("artifact_metadata", {})
        cols = ["artifact_id", "version", "validation_data_sha256", "created_timestamp_utc", "artifact_data"]
        payload_json = json.dumps(data)
        rows = [
            (
                str(meta.get("artifact_name", "frozen_threshold_selection")).strip(),
                str(meta.get("version", "2.0.0")).strip(),
                str(meta.get("validation_data_sha256", "")).strip(),
                str(meta.get("created_timestamp_utc", "")).strip(),
                payload_json,
            )
        ]
        return cols, rows

    else:
        raise ValueError(f"Unrecognized dataset key: {dataset_key}")


def insert_dataset(cursor: Any, schema: str, table_name: str, cols: List[str], rows: List[Tuple[Any, ...]]) -> int:
    """
    Perform parameterized insertion into the specified schema.table using execute_values or executemany.
    Returns the count of inserted rows.
    """
    col_str = ", ".join(cols)
    placeholders = ", ".join(["%s"] * len(cols))
    insert_sql = f"INSERT INTO {schema}.{table_name} ({col_str}) VALUES ({placeholders});"

    if execute_values is not None and hasattr(cursor, "mogrify") and len(rows) > 1:
        # Use execute_values for efficient batch insertion
        query = f"INSERT INTO {schema}.{table_name} ({col_str}) VALUES %s;"
        execute_values(cursor, query, rows)
    else:
        cursor.executemany(insert_sql, rows)

    return len(rows)


def run_import(
    connect_fn: Optional[Callable[[], Any]] = None,
    base_dir: Union[str, Path] = ".",
    schema: str = DEFAULT_SCHEMA,
    database: str = DEFAULT_DATABASE,
    host: Optional[str] = None,
    port: Optional[int] = None,
    user: Optional[str] = None,
    password: Optional[str] = None,
    dry_run: bool = False,
) -> Dict[str, int]:
    """Execute one-time atomic ingestion of all 9 datasets into innovation_ecosystem.research."""
    if schema != DEFAULT_SCHEMA:
        raise DatabasePreconditionError(
            f"Unauthorized target schema '{schema}'. Ingestion is strictly restricted to '{DEFAULT_SCHEMA}'."
        )

    db_target = database or os.environ.get("INNOVATION_DB_NAME") or DEFAULT_DATABASE
    if db_target != DEFAULT_DATABASE:
        raise DatabasePreconditionError(
            f"Unauthorized target database '{db_target}'. Ingestion is strictly restricted to '{DEFAULT_DATABASE}'."
        )

    sources = verify_source_integrity(base_dir=base_dir)

    db_host = host or os.environ.get("INNOVATION_DB_HOST") or DEFAULT_HOST
    db_port = int(port or os.environ.get("INNOVATION_DB_PORT") or DEFAULT_PORT)
    db_user = user or os.environ.get("INNOVATION_DB_USER") or DEFAULT_USER
    db_password = password or os.environ.get("INNOVATION_DB_PASSWORD") or os.environ.get("PGPASSWORD")

    if connect_fn is not None:
        try:
            conn = connect_fn()
        except Exception as exc:
            sanitized = sanitize_error_message(str(exc), db_password)
            logger.error("Connection factory failed: %s", sanitized)
            raise ImportExecutionError(f"Failed to acquire database connection: {sanitized}") from exc
    else:
        if psycopg2 is None:
            raise ImportExecutionError("psycopg2 driver is not installed. Please install psycopg2-binary.")
        conn_params = {
            "host": db_host,
            "port": db_port,
            "dbname": db_target,
            "user": db_user,
            "connect_timeout": DEFAULT_CONNECT_TIMEOUT,
        }
        if db_password:
            conn_params["password"] = db_password

        try:
            conn = psycopg2.connect(**conn_params)
        except Exception as exc:
            sanitized = sanitize_error_message(str(exc), db_password)
            logger.error("Failed to connect to PostgreSQL: %s", sanitized)
            raise ImportExecutionError(f"Database connection failed: {sanitized}") from exc

    results: Dict[str, int] = {}

    try:
        conn.autocommit = False
        cursor = conn.cursor()
        try:
            # Set search path explicitly for transaction isolation
            cursor.execute(f"SET LOCAL search_path TO {schema}, public;")

            verify_empty_precondition(cursor, schema=schema)

            total_inserted = 0
            for dataset_key, _, table_name in TOPOLOGICAL_IMPORT_ORDER:
                data = sources[dataset_key]
                cols, rows = prepare_dataset_payload(dataset_key, data)
                n_inserted = insert_dataset(cursor, schema, table_name, cols, rows)
                results[table_name] = n_inserted
                total_inserted += n_inserted
                logger.info("Inserted %d rows into %s.%s", n_inserted, schema, table_name)

            for _, _, table_name in TOPOLOGICAL_IMPORT_ORDER:
                cursor.execute(f"SELECT count(*) FROM {schema}.{table_name};")
                cnt_row = cursor.fetchone()
                cnt = cnt_row[0] if cnt_row else 0
                expected_n = EXPECTED_COUNTS[table_name]
                if cnt != expected_n:
                    raise ImportExecutionError(
                        f"Post-insert verification failed for '{schema}.{table_name}': "
                        f"expected {expected_n} rows, found {cnt} rows"
                    )

            if dry_run:
                logger.info("DRY-RUN MODE: Rolling back transaction. Total verified: %d records.", total_inserted)
                conn.rollback()
            else:
                conn.commit()
                logger.info("TRANSACTION COMMITTED: Successfully mirrored %d records into '%s'.", total_inserted, schema)

            return results
        except Exception as exc:
            conn.rollback()
            sanitized = sanitize_error_message(str(exc), db_password)
            logger.error("Transaction failed and rolled back: %s", sanitized)
            raise ImportExecutionError(f"Import transaction rolled back due to error: {sanitized}") from exc
        finally:
            cursor.close()
    finally:
        if hasattr(conn, "close"):
            conn.close()


def main():
    """Command-line entry point for controlled execution."""
    import argparse

    parser = argparse.ArgumentParser(description="Controlled PostgreSQL Data Importer for Innovation Ecosystem Analytics")
    parser.add_argument("--dry-run", action="store_true", help="Execute validations and insertions then roll back transaction")
    parser.add_argument("--verify-sources-only", action="store_true", help="Only verify cryptographic hashes and record counts")
    parser.add_argument("--schema", default=DEFAULT_SCHEMA, help="Target schema (default: research)")
    parser.add_argument("--database", default=DEFAULT_DATABASE, help="Target database (default: innovation_ecosystem)")

    args = parser.parse_args()

    if args.verify_sources_only:
        try:
            verify_source_integrity()
            print("SOURCE VERIFICATION PASSED: All 9 files cryptographically valid.")
            sys.exit(0)
        except Exception as exc:
            print(f"SOURCE VERIFICATION FAILED: {exc}", file=sys.stderr)
            sys.exit(1)

    print("=" * 80)
    print("INNOVATION ECOSYSTEM CONTROLLED POSTGRESQL IMPORTER")
    print(f"Target Database: {args.database}")
    print(f"Target Schema:   {args.schema}")
    print(f"Dry Run Mode:    {args.dry_run}")
    print("=" * 80)

    try:
        results = run_import(dry_run=args.dry_run, schema=args.schema, database=args.database)
        print("\nIMPORT COMPLETED SUCCESSFULLY:")
        for tbl, count in results.items():
            print(f"  {tbl:35s}: {count:5d} records")
        print(f"Total Records: {sum(results.values())}")
        sys.exit(0)
    except Exception as exc:
        print(f"\nIMPORT FAILED (ROLLED BACK): {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
