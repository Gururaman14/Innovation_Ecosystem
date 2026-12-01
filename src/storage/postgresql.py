import os
import json
import copy
from urllib.parse import urlparse
import pandas as pd

try:
    import psycopg2
    from psycopg2 import OperationalError as PsycopgOperationalError
    from psycopg2 import DatabaseError as PsycopgDatabaseError
    from psycopg2 import ProgrammingError as PsycopgProgrammingError
except ImportError:
    psycopg2 = None
    PsycopgOperationalError = Exception
    PsycopgDatabaseError = Exception
    PsycopgProgrammingError = Exception

from src.utils.logger import get_logger


class DataRepositoryError(Exception):
    pass


class DataRepositoryConnectionError(DataRepositoryError):
    pass


class DataRepositoryQueryError(DataRepositoryError):
    pass


class PostgreSQLDataRepository:

    DEFAULT_HOST = "localhost"
    DEFAULT_PORT = 5432
    DEFAULT_DATABASE = "innovation_ecosystem"
    DEFAULT_SCHEMA = "research"
    DEFAULT_USER = "postgres"
    DEFAULT_CONNECT_TIMEOUT = 5

    def __init__(
        self,
        connection_url=None,
        host=None,
        port=None,
        database=None,
        user=None,
        password=None,
        schema=None,
        connect_timeout=None,
        sslmode=None,
        connect_fn=None,
        has_gravity_panel=False,
    ):
        self.logger = get_logger("storage.postgresql")
        self._connect_fn = connect_fn
        self.has_gravity_panel = has_gravity_panel

        raw_url = connection_url or os.environ.get("INNOVATION_DATABASE_URL") or os.environ.get("DATABASE_URL")
        parsed_url = urlparse(raw_url) if raw_url else None

        self.host = (
            host
            or (parsed_url.hostname if parsed_url else None)
            or os.environ.get("INNOVATION_DB_HOST")
            or self.DEFAULT_HOST
        )

        env_port = os.environ.get("INNOVATION_DB_PORT")
        self.port = int(
            port
            or (parsed_url.port if parsed_url else None)
            or (int(env_port) if env_port and env_port.isdigit() else None)
            or self.DEFAULT_PORT
        )

        self.database = (
            database
            or (parsed_url.path.lstrip("/") if parsed_url and parsed_url.path else None)
            or os.environ.get("INNOVATION_DB_NAME")
            or self.DEFAULT_DATABASE
        )

        self.user = (
            user
            or (parsed_url.username if parsed_url else None)
            or os.environ.get("INNOVATION_DB_USER")
            or self.DEFAULT_USER
        )

        self.password = (
            password
            or (parsed_url.password if parsed_url else None)
            or os.environ.get("INNOVATION_DB_PASSWORD")
            or ""
        )

        self.schema = (
            schema
            or os.environ.get("INNOVATION_DB_SCHEMA")
            or self.DEFAULT_SCHEMA
        )

        env_timeout = os.environ.get("INNOVATION_DB_CONNECT_TIMEOUT")
        self.connect_timeout = int(
            connect_timeout
            or (int(env_timeout) if env_timeout and env_timeout.isdigit() else None)
            or self.DEFAULT_CONNECT_TIMEOUT
        )

        self.sslmode = (
            sslmode
            or os.environ.get("INNOVATION_DB_SSLMODE")
            or ("prefer" if self.host in ("localhost", "127.0.0.1") else "require")
        )

    def _get_connection_params(self):
        params = {
            "host": self.host,
            "port": self.port,
            "dbname": self.database,
            "user": self.user,
            "connect_timeout": self.connect_timeout,
            "sslmode": self.sslmode,
        }
        if self.password:
            params["password"] = self.password
        return params

    def _sanitize_error_message(self, message):
        return message.replace(self.password, "********") if self.password else message

    def _get_connection(self):
        if self._connect_fn is not None:
            try:
                return self._connect_fn()
            except Exception as exc:
                sanitized = self._sanitize_error_message(str(exc))
                self.logger.error("Connection factory failed: %s", sanitized)
                raise DataRepositoryConnectionError(f"Failed to connect to PostgreSQL: {sanitized}") from exc

        if psycopg2 is None:
            self.logger.error("psycopg2 driver is not installed")
            raise DataRepositoryConnectionError(
                "PostgreSQL driver 'psycopg2' is not installed. Please install psycopg2-binary."
            )

        params = self._get_connection_params()
        try:
            conn = psycopg2.connect(**params)
            return conn
        except PsycopgOperationalError as exc:
            sanitized = self._sanitize_error_message(str(exc))
            self.logger.error("Database connection failed for %s@%s:%s/%s: %s", self.user, self.host, self.port, self.database, sanitized)
            raise DataRepositoryConnectionError(
                f"Failed to connect to PostgreSQL database '{self.database}' at {self.host}:{self.port} as user '{self.user}': {sanitized}"
            ) from exc
        except Exception as exc:
            sanitized = self._sanitize_error_message(str(exc))
            self.logger.error("Unexpected error connecting to PostgreSQL: %s", sanitized)
            raise DataRepositoryConnectionError(f"Unexpected connection error: {sanitized}") from exc

    def _execute_query(self, query, params=None, table_name=None):
        conn = self._get_connection()
        try:
            cursor = conn.cursor()
            try:
                cursor.execute(f"SET search_path TO {self.schema}, public;")
                cursor.execute(query, params)
                records = cursor.fetchall()
                col_names = [desc[0] for desc in cursor.description] if cursor.description else []
                return pd.DataFrame(records, columns=col_names)
            except Exception as exc:
                err_str = str(exc)
                sanitized = self._sanitize_error_message(err_str)
                if "does not exist" in err_str.lower() or "undefinedtable" in type(exc).__name__.lower():
                    target = table_name or "requested table"
                    self.logger.error("Table '%s' does not exist in schema '%s': %s", target, self.schema, sanitized)
                    raise FileNotFoundError(f"Required table '{target}' does not exist in schema '{self.schema}'.") from exc
                label = "Query execution failed" if isinstance(exc, (PsycopgProgrammingError, PsycopgDatabaseError)) else "Unexpected query error"
                self.logger.error("%s: %s", label, sanitized)
                raise DataRepositoryQueryError(f"{label}: {sanitized}") from exc
            finally:
                cursor.close()
        finally:
            if hasattr(conn, "close"):
                conn.close()

    def get_gravity_panel(self, year=None):
        if year is not None and not isinstance(year, int):
            try:
                year = int(year)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Year filter must be an integer, got: {year!r}") from exc

        if not self.has_gravity_panel:
            self.logger.info("Layer A gravity panel intentionally excluded from initial PostgreSQL mirror")
            raise FileNotFoundError(
                f"Required dataset 'gravity_panel' (table '{self.schema}.layer_a_gravity_panel') "
                "is not provisioned in the initial PostgreSQL mirror."
            )

        table = f"{self.schema}.layer_a_gravity_panel"
        if year is not None:
            query = f"SELECT * FROM {table} WHERE year = %s ORDER BY country, year, product_code;"
            df = self._execute_query(query, (year,), table_name=table)
        else:
            query = f"SELECT * FROM {table} ORDER BY country, year, product_code;"
            df = self._execute_query(query, table_name=table)

        if "year" not in df.columns:
            raise ValueError(f"Gravity panel returned from '{table}' missing required 'year' column.")

        return df.copy(deep=True)

    def get_sector_distribution(self) -> pd.DataFrame:
        table = f"{self.schema}.sector_distribution"
        query = f"""
            SELECT
                sector,
                total_obs AS "Total_Obs",
                entry_events AS "Entry_Events",
                entry_rate_pct AS "Entry_Rate_Pct",
                mean_density AS "Mean_Density"
            FROM {table}
            ORDER BY sector;
        """
        df = self._execute_query(query, table_name=table)
        return df.copy(deep=True)

    def get_dtw_distance_matrix(self) -> pd.DataFrame:
        table = f"{self.schema}.dtw_distance_matrix"
        query = f"SELECT * FROM {table} ORDER BY country_iso3;"
        df = self._execute_query(query, table_name=table)

        idx_col = "country_iso3" if "country_iso3" in df.columns else df.columns[0]
        df = df.set_index(idx_col)
        df.index.name = None
        return df.copy(deep=True)

    def get_dtw_assignments(self) -> pd.DataFrame:
        table = f"{self.schema}.dtw_cluster_assignments"
        query = f"""
            SELECT
                country AS "Country",
                cluster_id AS "Cluster_ID",
                cluster_archetype AS "Cluster_Archetype",
                mean_density_2024 AS "Mean_Density_2024",
                rd_expenditure_2024 AS "RD_Expenditure_2024",
                active_hightech_products_2024 AS "Active_HighTech_Products_2024",
                total_exports_billion_usd_2024 AS "Total_Exports_Billion_USD_2024"
            FROM {table}
            ORDER BY country;
        """
        df = self._execute_query(query, table_name=table)
        return df.copy(deep=True)

    def get_product_mapping(self) -> pd.DataFrame:
        table = f"{self.schema}.product_mapping"
        query = f"""
            SELECT
                product_code,
                product_name,
                category,
                is_target,
                hs4_code,
                hs4_description,
                sector,
                is_target_product
            FROM {table}
            ORDER BY hs4_code;
        """
        df = self._execute_query(query, table_name=table)
        return df.copy(deep=True)

    def get_country_metadata(self) -> pd.DataFrame:
        table = f"{self.schema}.country_metadata"
        query = f"""
            SELECT
                country,
                iso3,
                reporter_code,
                region,
                economic_group,
                sample_status,
                notes
            FROM {table}
            ORDER BY iso3;
        """
        df = self._execute_query(query, table_name=table)
        return df.copy(deep=True)

    def get_test_predictions(self) -> pd.DataFrame:
        table = f"{self.schema}.test_predictions"
        query = f"""
            SELECT
                country,
                year,
                product_code,
                actual_entry,
                pred_prob_b2_macro,
                pred_prob_b4_firth,
                pred_prob_b6_elasticnet,
                pred_prob_b7_xgboost
            FROM {table}
            ORDER BY country, year, product_code;
        """
        df = self._execute_query(query, table_name=table)
        return df.copy(deep=True)

    def get_frozen_evaluations(self) -> pd.DataFrame:
        table = f"{self.schema}.test_evaluation_frozen_thresholds"
        query = f"""
            SELECT
                model AS "Model",
                test_observations_n AS "Test_Observations_N",
                test_entry_events_n AS "Test_Entry_Events_N",
                test_prevalence AS "Test_Prevalence",
                test_roc_auc AS "Test_ROC_AUC",
                test_pr_auc AS "Test_PR_AUC",
                test_brier_score AS "Test_Brier_Score",
                frozen_f1_threshold AS "Frozen_F1_Threshold",
                test_precision_at_f1 AS "Test_Precision_at_F1",
                test_recall_at_f1 AS "Test_Recall_at_F1",
                test_f1_score AS "Test_F1_Score",
                test_tp_at_f1 AS "Test_TP_at_F1",
                test_fp_at_f1 AS "Test_FP_at_F1",
                frozen_f2_threshold AS "Frozen_F2_Threshold",
                test_precision_at_f2 AS "Test_Precision_at_F2",
                test_recall_at_f2 AS "Test_Recall_at_F2",
                test_f2_score AS "Test_F2_Score",
                test_tp_at_f2 AS "Test_TP_at_F2",
                test_fp_at_f2 AS "Test_FP_at_F2"
            FROM {table}
            ORDER BY model;
        """
        df = self._execute_query(query, table_name=table)
        return df.copy(deep=True)

    def get_threshold_leakage_audit(self) -> pd.DataFrame:
        table = f"{self.schema}.threshold_leakage_audit"
        query = f"""
            SELECT
                model AS "Model",
                evaluation_type AS "Evaluation_Type",
                threshold_source AS "Threshold_Source",
                applied_threshold AS "Applied_Threshold",
                test_precision AS "Test_Precision",
                test_recall AS "Test_Recall",
                test_f1_score AS "Test_F1_Score",
                test_f2_score AS "Test_F2_Score",
                true_positives AS "True_Positives",
                false_positives AS "False_Positives",
                methodological_validity AS "Methodological_Validity"
            FROM {table}
            ORDER BY model, evaluation_type;
        """
        df = self._execute_query(query, table_name=table)
        return df.copy(deep=True)

    def get_frozen_thresholds(self):
        table = f"{self.schema}.frozen_threshold_artifacts"
        query = f"""
            SELECT artifact_data
            FROM {table}
            WHERE artifact_id = %s;
        """
        df = self._execute_query(query, ("frozen_threshold_selection",), table_name=table)
        if df.empty:
            self.logger.error("Frozen threshold artifact not found in table '%s'", table)
            raise FileNotFoundError(
                f"Frozen threshold artifact 'frozen_threshold_selection' not found in table '{table}'."
            )

        val = df.iloc[0, 0]
        if isinstance(val, str):
            try:
                data = json.loads(val)
            except Exception as exc:
                self.logger.error("Failed to parse JSON string from table '%s': %s", table, exc)
                raise ValueError(f"Failed to parse frozen threshold selection JSON from '{table}': {exc}") from exc
        elif isinstance(val, dict):
            data = val
        else:
            self.logger.error("Frozen threshold artifact must be a dict or JSON string, got %s", type(val).__name__)
            raise ValueError(f"Frozen threshold artifact root must be a dict, got {type(val).__name__}")

        if not isinstance(data, dict):
            raise ValueError(f"Frozen threshold artifact root must be a dict, got {type(data).__name__}")

        return copy.deepcopy(data)

    def __repr__(self) -> str:
        return (
            f"<PostgreSQLDataRepository "
            f"user={self.user!r} host={self.host!r}:{self.port} "
            f"database={self.database!r} schema={self.schema!r}>"
        )
