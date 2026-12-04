from __future__ import annotations

import json
import math
import os
import re
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

from .analytics_store import PostgreSQLAnalyticsMixin
from .postgresql import DataRepositoryConnectionError, DataRepositoryError, DataRepositoryQueryError, PostgreSQLDataRepository
from .research_interface import (
    COMTRADE_ALLOWED_COLUMNS,
    COMTRADE_DEFAULT_COLUMNS,
    COUNTRY_REFERENCE_COLUMNS,
    INDICATOR_DICTIONARY_COLUMNS,
    PRODUCT_REFERENCE_COLUMNS,
    WDI_LONG_COLUMNS,
    ResearchTableSpec,
    filter_layer_b_at_risk_complete,
    get_table_spec,
    normalize_product_code_series,
    normalize_research_dataframe,
    pivot_wdi_long_to_wide,
    validate_requested_columns,
    validate_research_dataframe,
    validate_sql_identifier,
)

DEFAULT_HOST = PostgreSQLDataRepository.DEFAULT_HOST
DEFAULT_PORT = PostgreSQLDataRepository.DEFAULT_PORT
DEFAULT_DATABASE = PostgreSQLDataRepository.DEFAULT_DATABASE
DEFAULT_SCHEMA = PostgreSQLDataRepository.DEFAULT_SCHEMA
DEFAULT_USER = PostgreSQLDataRepository.DEFAULT_USER
DEFAULT_CONNECT_TIMEOUT = PostgreSQLDataRepository.DEFAULT_CONNECT_TIMEOUT
DEFAULT_RAW_SCHEMA = "raw"

_COPY_ESCAPE_MAP = str.maketrans(
    {
        "\\": "\\\\",
        "\t": "\\t",
        "\n": "\\n",
        "\r": "\\r",
    }
)


def _format_copy_cell(value: Any) -> str:
    if value is None:
        return r"\N"
    if isinstance(value, bool):
        return "t" if value else "f"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        val = float(value)
        if math.isnan(val) or math.isinf(val):
            return r"\N"
        return repr(val)
    if pd.isna(value):
        return r"\N"
    return str(value).translate(_COPY_ESCAPE_MAP)

def _format_copy_row(values: Sequence[Any]) -> str:
    return "\t".join(_format_copy_cell(v) for v in values)

class _CopyTextBuffer:
    def __init__(self, rows: Sequence[Sequence[Any]]) -> None:
        self._lines = [_format_copy_row(row) + "\n" for row in rows]
        self._idx = 0
        self._pos = 0

    def read(self, size: int = -1) -> str:
        if self._idx >= len(self._lines):
            return ""
        if size is None or size < 0:
            chunks = [self._lines[self._idx][self._pos :]]
            chunks.extend(self._lines[self._idx + 1 :])
            self._idx = len(self._lines)
            self._pos = 0
            return "".join(chunks)

        collected: List[str] = []
        remaining = size
        while self._idx < len(self._lines) and remaining > 0:
            line = self._lines[self._idx]
            avail = len(line) - self._pos
            if avail <= remaining:
                collected.append(line[self._pos :])
                remaining -= avail
                self._idx += 1
                self._pos = 0
            else:
                collected.append(line[self._pos : self._pos + remaining])
                self._pos += remaining
                remaining = 0
        return "".join(collected)

class PostgreSQLResearchRepository(PostgreSQLAnalyticsMixin):
    backend_name: str = "postgresql"

    def __init__(self, *, host: Optional[str] = None, port: Optional[int] = None, dbname: Optional[str] = None, database: Optional[str] = None, user: Optional[str] = None, password: Optional[str] = None, schema: Optional[str] = None, research_schema: Optional[str] = None, raw_schema: Optional[str] = None, connection_url: Optional[str] = None, connect_timeout: Optional[int] = None, sslmode: Optional[str] = None, connect_fn: Optional[Callable[[], Any]] = None, pre_publish_hook: Optional[Callable[[Any, str, str], None]] = None) -> None:
        self.logger = get_logger("storage.research_postgresql")
        self._connect_fn = connect_fn
        self._pre_publish_hook = pre_publish_hook

        raw_url = connection_url or os.environ.get("INNOVATION_DATABASE_URL") or os.environ.get("DATABASE_URL")
        parsed = urlparse(raw_url) if raw_url else None
        self._raw_url = raw_url

        self.host = (
            host
            or (parsed.hostname if parsed and parsed.hostname else None)
            or os.environ.get("INNOVATION_DB_HOST")
            or DEFAULT_HOST
        )
        env_port = os.environ.get("INNOVATION_DB_PORT")
        self.port = int(
            port
            if port is not None
            else (parsed.port if parsed and parsed.port is not None else (env_port if env_port else DEFAULT_PORT))
        )
        parsed_db = parsed.path.lstrip("/") if parsed and parsed.path else None
        self.dbname = (
            dbname
            or database
            or parsed_db
            or os.environ.get("INNOVATION_DB_NAME")
            or DEFAULT_DATABASE
        )
        self.database = self.dbname
        self.user = (
            user
            or (unquote(parsed.username) if parsed and parsed.username else None)
            or os.environ.get("INNOVATION_DB_USER")
            or DEFAULT_USER
        )
        self.password = (
            password
            if password is not None
            else (
                unquote(parsed.password)
                if parsed and parsed.password is not None
                else (os.environ.get("INNOVATION_DB_PASSWORD") or os.environ.get("PGPASSWORD"))
            )
        )
        resolved_research_schema = (
            research_schema
            or schema
            or os.environ.get("INNOVATION_DB_SCHEMA")
            or DEFAULT_SCHEMA
        )
        resolved_raw_schema = (
            raw_schema
            or os.environ.get("INNOVATION_RAW_DB_SCHEMA")
            or DEFAULT_RAW_SCHEMA
        )
        self.research_schema = validate_sql_identifier(resolved_research_schema, "research schema")
        self.raw_schema = validate_sql_identifier(resolved_raw_schema, "raw schema")
        self.schema = self.research_schema

        env_timeout = os.environ.get("INNOVATION_DB_CONNECT_TIMEOUT")
        self.connect_timeout = int(
            connect_timeout
            if connect_timeout is not None
            else (env_timeout if env_timeout else DEFAULT_CONNECT_TIMEOUT)
        )
        self.sslmode = sslmode or os.environ.get("INNOVATION_DB_SSLMODE")

    def _sanitize_error(self, message: Any) -> str:
        text = str(message)
        for secret in sorted(
            {s for s in (self.password, self._raw_url) if s},
            key=len,
            reverse=True,
        ):
            text = text.replace(secret, "********")
        if self._raw_url:
            text = re.sub(r"(postgres(?:ql)?://[^:\s/]+:)[^@\s]+(@)", r"\1********\2", text)
        return text

    def _wrap_query_error(self, prefix: str, exc: Exception) -> Exception:
        if isinstance(exc, DataRepositoryError):
            return exc
        return DataRepositoryQueryError(f"{prefix}: {self._sanitize_error(exc)}")

    @staticmethod
    def _is_missing_relation_error(exc: Exception) -> bool:
        pgcode = getattr(exc, "pgcode", None)
        if pgcode in {"42P01", "3F000"}:
            return True
        msg = str(exc).lower()
        return (
            "does not exist" in msg
            or "undefinedtable" in msg
            or "undefined table" in msg
            or "no such table" in msg
        )

    @staticmethod
    def _is_integrity_error(exc: Exception) -> bool:
        pgcode = getattr(exc, "pgcode", None)
        if pgcode in {"23505", "23502", "23503", "23514"}:
            return True
        cls_name = type(exc).__name__.lower()
        msg = str(exc).lower()
        return (
            "integrity" in cls_name
            or "unique" in msg
            or "duplicate key" in msg
            or "primary key" in msg
            or "not-null" in msg
            or "check constraint" in msg
        )

    def _open_connection(self):
        if self._connect_fn is not None:
            try:
                return self._connect_fn()
            except DataRepositoryError:
                raise
            except Exception as exc:
                raise DataRepositoryConnectionError(
                    f"Failed to acquire PostgreSQL connection: {self._sanitize_error(exc)}"
                ) from exc

        try:
            import psycopg2
        except ImportError as exc:
            raise DataRepositoryConnectionError(
                "PostgreSQL research backend requires 'psycopg2' (or 'psycopg2-binary')."
            ) from exc

        conn_kwargs: Dict[str, Any] = {
            "host": self.host,
            "port": self.port,
            "dbname": self.dbname,
            "user": self.user,
            "connect_timeout": self.connect_timeout,
        }
        if self.password:
            conn_kwargs["password"] = self.password
        if self.sslmode:
            conn_kwargs["sslmode"] = self.sslmode

        try:
            return psycopg2.connect(**conn_kwargs)
        except Exception as exc:
            raise DataRepositoryConnectionError(
                f"Unable to connect to PostgreSQL ({self.host}:{self.port}/{self.dbname}): "
                f"{self._sanitize_error(exc)}"
            ) from exc

    @contextmanager
    def _connection_scope(self):
        conn = self._open_connection()
        try:
            yield conn
        finally:
            try:
                conn.close()
            except Exception:
                pass

    @staticmethod
    def _create_stream_cursor(conn: Any, chunk_size: int):
        cursor_name = f"research_stream_{uuid.uuid4().hex[:10]}"
        try:
            cur = conn.cursor(name=cursor_name)
        except TypeError:
            cur = conn.cursor()
        if hasattr(cur, "itersize"):
            try:
                cur.itersize = chunk_size
            except Exception:
                pass
        return cur

    @staticmethod
    def _cursor_columns(cursor: Any) -> List[str]:
        desc = getattr(cursor, "description", None)
        if not desc:
            return []
        return [col[0] for col in desc]

    def _execute_query(self, query: str, params: Optional[Sequence[Any]] = None, *, table_name: str, postprocess: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None) -> pd.DataFrame:
        with self._connection_scope() as conn:
            cur = conn.cursor()
            try:
                if params:
                    cur.execute(query, tuple(params))
                else:
                    cur.execute(query)
                rows = cur.fetchall()
                cols = self._cursor_columns(cur)
            except Exception as exc:
                if self._is_missing_relation_error(exc):
                    raise FileNotFoundError(
                        f"Required PostgreSQL relation '{table_name}' does not exist."
                    ) from exc
                raise DataRepositoryQueryError(
                    f"PostgreSQL query failed on '{table_name}': {self._sanitize_error(exc)}"
                ) from exc
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

        df = pd.DataFrame.from_records(rows, columns=cols)
        if postprocess is not None:
            df = postprocess(df)
        return df.copy(deep=True)

    def _stream_query(self, query: str, params: Optional[Sequence[Any]], *, table_name: str, chunk_size: int, postprocess: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None) -> Iterator[pd.DataFrame]:
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")

        conn = self._open_connection()
        cur = None
        try:
            cur = self._create_stream_cursor(conn, chunk_size)
            try:
                if params:
                    cur.execute(query, tuple(params))
                else:
                    cur.execute(query)
            except Exception as exc:
                if self._is_missing_relation_error(exc):
                    raise FileNotFoundError(
                        f"Required PostgreSQL relation '{table_name}' does not exist."
                    ) from exc
                raise DataRepositoryQueryError(
                    f"PostgreSQL chunked query failed on '{table_name}': {self._sanitize_error(exc)}"
                ) from exc

            cols = self._cursor_columns(cur)
            while True:
                batch = cur.fetchmany(chunk_size)
                if not batch:
                    break
                if not cols:
                    cols = self._cursor_columns(cur)
                df_chunk = pd.DataFrame.from_records(batch, columns=cols)
                if postprocess is not None:
                    df_chunk = postprocess(df_chunk)
                yield df_chunk.copy(deep=True)
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:
                    pass
            try:
                conn.close()
            except Exception:
                pass

    @staticmethod
    def _build_in_clause(column_expr: str, values: Sequence[Any]) -> Tuple[str, List[Any]]:
        vals = list(values)
        placeholders = ", ".join(["%s"] * len(vals))
        return f"{column_expr} IN ({placeholders})", vals

    def _read_research_panel(self, dataset_id: str, *, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        if year is not None and years is not None:
            raise ValueError("Specify either 'year' or 'years', not both.")
        if chunk_size is not None and (
            not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0
        ):
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")

        spec = get_table_spec(dataset_id)
        table = f"{self.research_schema}.{spec.table_name}"
        selected_df_cols = validate_requested_columns(columns, spec.columns, dataset_id) or list(spec.columns)

        select_exprs: List[str] = []
        for col in selected_df_cols:
            sql_col = spec.df_to_sql_names.get(col, col)
            validate_sql_identifier(sql_col, "column")
            if sql_col != col:
                select_exprs.append(f'{sql_col} AS "{col}"')
            else:
                select_exprs.append(sql_col)

        where_parts: List[str] = []
        params: List[Any] = []
        if year is not None:
            where_parts.append("year = %s")
            params.append(int(year))
        elif years is not None:
            year_vals = sorted({int(y) for y in years})
            if not year_vals:
                empty = pd.DataFrame(columns=selected_df_cols)
                return iter(()) if chunk_size is not None else empty
            clause, clause_params = self._build_in_clause("year", year_vals)
            where_parts.append(clause)
            params.extend(clause_params)

        if countries is not None:
            country_vals = sorted({str(c).strip().upper() for c in countries if str(c).strip()})
            if not country_vals:
                empty = pd.DataFrame(columns=selected_df_cols)
                return iter(()) if chunk_size is not None else empty
            clause, clause_params = self._build_in_clause("country", country_vals)
            where_parts.append(clause)
            params.extend(clause_params)

        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        order_sql = ", ".join(spec.default_order_by)
        query = f"SELECT {', '.join(select_exprs)} FROM {table}{where_sql} ORDER BY {order_sql};"

        def _postprocess(df: pd.DataFrame) -> pd.DataFrame:
            if "trade_status" in df.columns and "Trade_Status" not in df.columns:
                df = df.rename(columns={"trade_status": "Trade_Status"})
            for col in selected_df_cols:
                if col not in df.columns:
                    continue
                if col == "product_code":
                    df[col] = normalize_product_code_series(df[col])
                elif col in spec.int_columns and not df.empty:
                    df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")
                elif col in spec.float_columns and not df.empty:
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            return df[selected_df_cols] if all(c in df.columns for c in selected_df_cols) else df

        is_unfiltered = year is None and years is None and countries is None
        if chunk_size is not None:
            return self._stream_query(
                query,
                params,
                table_name=table,
                chunk_size=chunk_size,
                postprocess=_postprocess,
            )

        df = self._execute_query(query, params, table_name=table, postprocess=_postprocess)
        if df.empty and is_unfiltered:
            raise FileNotFoundError(
                f"Required PostgreSQL research dataset '{dataset_id}' (table '{table}') contains 0 rows."
            )
        return df

    def get_raw_comtrade(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, reporter_codes: Optional[Sequence[int]] = None, flow_codes: Optional[Sequence[str]] = None, partner_codes: Optional[Sequence[int]] = None, include_total: bool = True, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        if year is not None and years is not None:
            raise ValueError("Specify either 'year' or 'years', not both.")
        if chunk_size is not None and (
            not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0
        ):
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")

        table = f"{self.raw_schema}.comtrade_annual_exports"
        selected_cols = validate_requested_columns(
            columns, COMTRADE_ALLOWED_COLUMNS, "comtrade_annual_exports"
        ) or list(COMTRADE_DEFAULT_COLUMNS)
        for col in selected_cols:
            validate_sql_identifier(col, "comtrade column")

        where_parts: List[str] = []
        params: List[Any] = []
        if year is not None:
            where_parts.append("period = %s")
            params.append(str(int(year)))
        elif years is not None:
            year_strs = sorted({str(int(y)) for y in years})
            if not year_strs:
                empty = pd.DataFrame(columns=selected_cols)
                return iter(()) if chunk_size is not None else empty
            clause, clause_params = self._build_in_clause("period", year_strs)
            where_parts.append(clause)
            params.extend(clause_params)

        if reporter_codes is not None:
            reps = sorted({int(r) for r in reporter_codes})
            if not reps:
                empty = pd.DataFrame(columns=selected_cols)
                return iter(()) if chunk_size is not None else empty
            clause, clause_params = self._build_in_clause("reporter_code", reps)
            where_parts.append(clause)
            params.extend(clause_params)

        if flow_codes is not None:
            flows = sorted({str(f).strip() for f in flow_codes if str(f).strip()})
            if not flows:
                empty = pd.DataFrame(columns=selected_cols)
                return iter(()) if chunk_size is not None else empty
            clause, clause_params = self._build_in_clause("flow_code", flows)
            where_parts.append(clause)
            params.extend(clause_params)

        if partner_codes is not None:
            partners = sorted({int(p) for p in partner_codes})
            if not partners:
                empty = pd.DataFrame(columns=selected_cols)
                return iter(()) if chunk_size is not None else empty
            clause, clause_params = self._build_in_clause("partner_code", partners)
            where_parts.append(clause)
            params.extend(clause_params)

        if not include_total:
            where_parts.append("is_total = FALSE")

        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        query = (
            f"SELECT {', '.join(selected_cols)} FROM {table}{where_sql} "
            "ORDER BY reporter_code, period, cmd_code, flow_code, partner_code, partner2_code, customs_code, mot_code;"
        )

        def _postprocess(df: pd.DataFrame) -> pd.DataFrame:
            if not df.empty:
                for int_col in ("reporter_code", "ref_year", "partner_code", "partner2_code", "mot_code"):
                    if int_col in df.columns and not df[int_col].isna().all():
                        df[int_col] = pd.to_numeric(df[int_col], errors="coerce")
                for float_col in ("primary_value", "fob_value", "cif_value", "qty", "net_wgt", "gross_wgt"):
                    if float_col in df.columns:
                        df[float_col] = pd.to_numeric(df[float_col], errors="coerce").astype("float64")
                if "is_total" in df.columns:
                    df["is_total"] = df["is_total"].astype(bool)
            return df[selected_cols] if all(c in df.columns for c in selected_cols) else df

        is_unfiltered = (
            year is None
            and years is None
            and reporter_codes is None
            and flow_codes is None
            and partner_codes is None
            and include_total
        )
        if chunk_size is not None:
            return self._stream_query(
                query,
                params,
                table_name=table,
                chunk_size=chunk_size,
                postprocess=_postprocess,
            )

        df = self._execute_query(query, params, table_name=table, postprocess=_postprocess)
        if df.empty and is_unfiltered:
            raise FileNotFoundError(
                f"Required PostgreSQL raw dataset 'comtrade_annual_exports' (table '{table}') contains 0 rows."
            )
        return df

    def get_raw_wdi_long(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, country_codes: Optional[Sequence[str]] = None, variables: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        if year is not None and years is not None:
            raise ValueError("Specify either 'year' or 'years', not both.")
        if chunk_size is not None and (
            not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0
        ):
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}")

        table = f"{self.raw_schema}.wdi_indicators_long"
        selected_cols = validate_requested_columns(columns, WDI_LONG_COLUMNS, "wdi_indicators_long") or list(WDI_LONG_COLUMNS)
        for col in selected_cols:
            validate_sql_identifier(col, "wdi column")

        where_parts: List[str] = []
        params: List[Any] = []
        if year is not None:
            where_parts.append("year = %s")
            params.append(int(year))
        elif years is not None:
            yr_vals = sorted({int(y) for y in years})
            if not yr_vals:
                empty = pd.DataFrame(columns=selected_cols)
                return iter(()) if chunk_size is not None else empty
            clause, clause_params = self._build_in_clause("year", yr_vals)
            where_parts.append(clause)
            params.extend(clause_params)

        if country_codes is not None:
            c_vals = sorted({str(c).strip().upper() for c in country_codes if str(c).strip()})
            if not c_vals:
                empty = pd.DataFrame(columns=selected_cols)
                return iter(()) if chunk_size is not None else empty
            clause, clause_params = self._build_in_clause("country_code", c_vals)
            where_parts.append(clause)
            params.extend(clause_params)

        if variables is not None:
            v_vals = sorted({str(v).strip() for v in variables if str(v).strip()})
            if not v_vals:
                empty = pd.DataFrame(columns=selected_cols)
                return iter(()) if chunk_size is not None else empty
            clause, clause_params = self._build_in_clause("variable", v_vals)
            where_parts.append(clause)
            params.extend(clause_params)

        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        query = f"SELECT {', '.join(selected_cols)} FROM {table}{where_sql} ORDER BY country_code, year, variable;"

        def _postprocess(df: pd.DataFrame) -> pd.DataFrame:
            if not df.empty:
                if "year" in df.columns:
                    df["year"] = pd.to_numeric(df["year"], errors="raise").astype("int64")
                if "value" in df.columns:
                    df["value"] = pd.to_numeric(df["value"], errors="coerce").astype("float64")
            return df[selected_cols] if all(c in df.columns for c in selected_cols) else df

        is_unfiltered = year is None and years is None and country_codes is None and variables is None
        if chunk_size is not None:
            return self._stream_query(
                query,
                params,
                table_name=table,
                chunk_size=chunk_size,
                postprocess=_postprocess,
            )

        df = self._execute_query(query, params, table_name=table, postprocess=_postprocess)
        if df.empty and is_unfiltered:
            raise FileNotFoundError(
                f"Required PostgreSQL raw dataset 'wdi_indicators_long' (table '{table}') contains 0 rows."
            )
        return df

    def get_raw_wdi_wide(self, years: Optional[Sequence[int]] = None, country_codes: Optional[Sequence[str]] = None, variables: Optional[Sequence[str]] = None) -> pd.DataFrame:
        df_long = self.get_raw_wdi_long(
            years=years,
            country_codes=country_codes,
            variables=variables,
            columns=("country_code", "country", "year", "variable", "value"),
        )
        return pivot_wdi_long_to_wide(df_long, variables=variables)

    def get_country_reference(self) -> pd.DataFrame:
        table = f"{self.raw_schema}.country_reference"
        query = (
            f"SELECT {', '.join(COUNTRY_REFERENCE_COLUMNS)} FROM {table} "
            "ORDER BY iso3;"
        )
        df = self._execute_query(query, table_name=table)
        if df.empty:
            raise FileNotFoundError(f"Required PostgreSQL reference table '{table}' contains 0 rows.")
        return df

    def get_product_reference(self) -> pd.DataFrame:
        table = f"{self.raw_schema}.product_reference"
        query = (
            f"SELECT {', '.join(PRODUCT_REFERENCE_COLUMNS)} FROM {table} "
            "ORDER BY product_code;"
        )

        def _post(df: pd.DataFrame) -> pd.DataFrame:
            for col in ("product_code", "hs4_code"):
                if col in df.columns:
                    df[col] = normalize_product_code_series(df[col])
            return df

        df = self._execute_query(query, table_name=table, postprocess=_post)
        if df.empty:
            raise FileNotFoundError(f"Required PostgreSQL reference table '{table}' contains 0 rows.")
        return df

    def get_indicator_dictionary(self) -> pd.DataFrame:
        table = f"{self.raw_schema}.indicator_dictionary"
        query = (
            f"SELECT {', '.join(INDICATOR_DICTIONARY_COLUMNS)} FROM {table} "
            "ORDER BY variable;"
        )
        df = self._execute_query(query, table_name=table)
        if df.empty:
            raise FileNotFoundError(f"Required PostgreSQL reference table '{table}' contains 0 rows.")
        return df

    def get_layer_a_capability_panel(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        return self._read_research_panel(
            "layer_a_capability_panel",
            year=year,
            years=years,
            countries=countries,
            columns=columns,
            chunk_size=chunk_size,
        )

    def get_layer_a_gravity_panel(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        return self._read_research_panel(
            "layer_a_gravity_panel",
            year=year,
            years=years,
            countries=countries,
            columns=columns,
            chunk_size=chunk_size,
        )

    def get_loco_density(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        return self._read_research_panel(
            "loco_density_all_years",
            year=year,
            years=years,
            countries=countries,
            columns=columns,
            chunk_size=chunk_size,
        )

    def get_layer_b_target_panel(self, year: Optional[int] = None, years: Optional[Sequence[int]] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None, chunk_size: Optional[int] = None) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
        return self._read_research_panel(
            "layer_b_target_panel",
            year=year,
            years=years,
            countries=countries,
            columns=columns,
            chunk_size=chunk_size,
        )

    def get_layer_b_at_risk_complete(self, year: Optional[int] = None, countries: Optional[Sequence[str]] = None, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
        spec = get_table_spec("layer_b_target_panel")
        selected_df_cols = validate_requested_columns(
            columns, spec.columns, "layer_b_at_risk_complete"
        ) or list(spec.columns)
        table = f"{self.research_schema}.{spec.table_name}"
        select_exprs = [
            f'{spec.df_to_sql_names[c]} AS "{c}"' if c in spec.df_to_sql_names else validate_sql_identifier(c, "column")
            for c in selected_df_cols
        ]
        where_parts = [
            "capability_lag2 = 0.0",
            "product_entry IS NOT NULL",
            "lagged_density IS NOT NULL",
            "rd_expenditure_lag2 IS NOT NULL",
        ]
        params: List[Any] = []
        if year is not None:
            where_parts.append("year = %s")
            params.append(int(year))
        if countries is not None:
            country_vals = sorted({str(c).strip().upper() for c in countries if str(c).strip()})
            if not country_vals:
                return pd.DataFrame(columns=selected_df_cols)
            clause, clause_params = self._build_in_clause("country", country_vals)
            where_parts.append(clause)
            params.extend(clause_params)

        query = (
            f"SELECT {', '.join(select_exprs)} FROM {table} "
            f"WHERE {' AND '.join(where_parts)} "
            f"ORDER BY {', '.join(spec.default_order_by)};"
        )
        df = self._execute_query(query, params, table_name=table)
        if "product_code" in df.columns:
            df["product_code"] = normalize_product_code_series(df["product_code"])
        if df.empty and year is None and countries is None:
            df_parent = self.get_layer_b_target_panel()
            return filter_layer_b_at_risk_complete(df_parent, year=year, countries=countries, columns=columns)
        return df

    def start_pipeline_run(self, pipeline_name: str, *, run_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None) -> str:
        resolved = run_id or uuid.uuid4().hex[:16]
        runs_table = f"{self.research_schema}.pipeline_runs"
        checksums_json = json.dumps(source_checksums or {}, sort_keys=True)
        with self._connection_scope() as conn:
            cur = conn.cursor()
            try:
                cur.execute(f"SELECT 1 FROM {runs_table} WHERE run_id = %s;", (resolved,))
                if cur.fetchone() is None:
                    cur.execute(
                        f"INSERT INTO {runs_table} "
                        "(run_id, pipeline_name, backend, status, stage_summary, source_checksums) "
                        "VALUES (%s, %s, %s, %s, %s, %s);",
                        (resolved, pipeline_name, self.backend_name, "RUNNING", "{}", checksums_json),
                    )
                conn.commit()
            except Exception as exc:
                try:
                    conn.rollback()
                except Exception:
                    pass
                if self._is_missing_relation_error(exc):
                    raise FileNotFoundError(
                        f"Required PostgreSQL pipeline run table '{runs_table}' does not exist."
                    ) from exc
                raise DataRepositoryQueryError(
                    f"Failed to record pipeline run start in '{runs_table}': {self._sanitize_error(exc)}"
                ) from exc
            finally:
                try:
                    cur.close()
                except Exception:
                    pass
        return resolved

    def finish_pipeline_run(self, run_id: str, status: str, *, stage_summary: Optional[Dict[str, Any]] = None, error_message: Optional[str] = None) -> None:
        if status not in {"RUNNING", "SUCCEEDED", "FAILED", "ROLLED_BACK"}:
            raise ValueError(f"Unsupported pipeline run status: {status!r}")
        runs_table = f"{self.research_schema}.pipeline_runs"
        summary_json = json.dumps(stage_summary or {}, sort_keys=True)
        sanitized_err = self._sanitize_error(error_message) if error_message else None
        with self._connection_scope() as conn:
            cur = conn.cursor()
            try:
                cur.execute(
                    f"UPDATE {runs_table} "
                    "SET status = %s, stage_summary = %s, completed_utc = CURRENT_TIMESTAMP, error_message = %s "
                    "WHERE run_id = %s;",
                    (status, summary_json, sanitized_err, run_id),
                )
                conn.commit()
            except Exception as exc:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise DataRepositoryQueryError(
                    f"Failed to update pipeline run '{run_id}' in '{runs_table}': {self._sanitize_error(exc)}"
                ) from exc
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

    def _record_run_failure_best_effort(self, run_id: str, error_message: str) -> None:
        try:
            self.finish_pipeline_run(run_id, "ROLLED_BACK", error_message=error_message)
        except Exception as exc:
            self.logger.warning(
                "Could not persist failure status for run '%s': %s",
                run_id,
                self._sanitize_error(exc),
            )

    def _bulk_stage_rows(self, cur: Any, stg_table: str, sql_cols: Sequence[str], rows: Sequence[Tuple[Any, ...]]) -> None:
        cols_sql = ", ".join(sql_cols)
        if hasattr(cur, "copy_expert"):
            buf = _CopyTextBuffer(rows)
            copy_sql = f"COPY {stg_table} ({cols_sql}) FROM STDIN WITH (FORMAT TEXT, NULL '\\N')"
            cur.copy_expert(copy_sql, buf)
            return

        if hasattr(cur, "copy"):
            copy_sql = f"COPY {stg_table} ({cols_sql}) FROM STDIN"
            with cur.copy(copy_sql) as copy:
                for row in rows:
                    copy.write_row(row)
            return

        placeholders = ", ".join(["%s"] * len(sql_cols))
        insert_sql = f"INSERT INTO {stg_table} ({cols_sql}) VALUES ({placeholders})"
        batch_size = 2000
        for start in range(0, len(rows), batch_size):
            cur.executemany(insert_sql, rows[start : start + batch_size])

    def _save_research_table(self, dataset_id: str, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        validated_df, stats = validate_research_dataframe(dataset_id, df)
        spec = get_table_spec(dataset_id)

        auto_managed_run = run_id is None
        active_run_id = run_id or uuid.uuid4().hex[:16]
        resolved_version = version_id or f"pg-{active_run_id[:10]}-{stats['output_checksum'][:8]}"

        target_table = f"{self.research_schema}.{spec.table_name}"
        runs_table = f"{self.research_schema}.pipeline_runs"
        registry_table = f"{self.research_schema}.dataset_registry"
        stg_table = validate_sql_identifier(f"stg_{dataset_id}_{uuid.uuid4().hex[:8]}", "staging table")

        sql_data_cols = [spec.df_to_sql_names.get(c, c) for c in spec.columns]
        all_stg_cols = sql_data_cols + ["run_id"]
        stg_col_defs = [f"{col} {spec.sql_types[col]}" for col in sql_data_cols] + [
            "run_id VARCHAR(64) NOT NULL",
            f"PRIMARY KEY ({', '.join(spec.pk_columns)})",
        ]

        raw_columns: List[List[Any]] = []
        for df_col in spec.columns:
            col_series = validated_df[df_col]
            if df_col in spec.float_columns:
                raw_columns.append([None if pd.isna(v) else float(v) for v in col_series.tolist()])
            elif df_col in spec.int_columns:
                raw_columns.append([int(v) for v in col_series.tolist()])
            else:
                raw_columns.append([None if pd.isna(v) else str(v) for v in col_series.tolist()])
        rows: List[Tuple[Any, ...]] = [
            tuple(col_vals[i] for col_vals in raw_columns) + (active_run_id,)
            for i in range(len(validated_df))
        ]

        checksums_json = json.dumps(source_checksums or {}, sort_keys=True)
        expected_rows = len(validated_df)

        with self._connection_scope() as conn:
            cur = conn.cursor()
            try:
                cur.execute(f"SELECT 1 FROM {runs_table} WHERE run_id = %s;", (active_run_id,))
                if cur.fetchone() is None:
                    cur.execute(
                        f"INSERT INTO {runs_table} "
                        "(run_id, pipeline_name, backend, status, stage_summary, source_checksums) "
                        "VALUES (%s, %s, %s, %s, %s, %s);",
                        (active_run_id, f"save_{dataset_id}", self.backend_name, "RUNNING", "{}", checksums_json),
                    )

                cur.execute(f"CREATE TEMP TABLE {stg_table} ({', '.join(stg_col_defs)});")
                self._bulk_stage_rows(cur, stg_table, all_stg_cols, rows)

                cur.execute(f"SELECT COUNT(*) FROM {stg_table};")
                staged_count = int(cur.fetchone()[0])
                if staged_count != expected_rows:
                    raise DataRepositoryQueryError(
                        f"Staging row count mismatch for '{target_table}': staged={staged_count}, expected={expected_rows}"
                    )

                cur.execute(
                    f"SELECT COUNT(*) FROM ("
                    f"SELECT country, year, product_code FROM {stg_table} "
                    f"GROUP BY country, year, product_code HAVING COUNT(*) > 1"
                    f") AS dup_stg;"
                )
                dup_count = int(cur.fetchone()[0])
                if dup_count != 0:
                    raise DataRepositoryQueryError(
                        f"Staging duplicate composite PKs detected for '{target_table}': groups={dup_count}"
                    )

                if self._pre_publish_hook is not None:
                    self._pre_publish_hook(conn, dataset_id, stg_table)

                cur.execute(
                    f"UPDATE {registry_table} SET is_active = FALSE, status = %s "
                    "WHERE dataset_id = %s AND is_active = TRUE;",
                    ("SUPERSEDED", dataset_id),
                )
                cur.execute(f"DELETE FROM {target_table};")
                cols_csv = ", ".join(all_stg_cols)
                cur.execute(f"INSERT INTO {target_table} ({cols_csv}) " f"SELECT {cols_csv} FROM {stg_table};")

                cur.execute(f"SELECT COUNT(*) FROM {target_table};")
                published_count = int(cur.fetchone()[0])
                if published_count != expected_rows:
                    raise DataRepositoryQueryError(
                        f"Post-publish row count mismatch for '{target_table}': "
                        f"target={published_count}, expected={expected_rows}"
                    )

                cur.execute(
                    f"SELECT COUNT(*) FROM {stg_table} AS s "
                    f"LEFT JOIN {target_table} AS t "
                    f"ON s.country = t.country AND s.year = t.year AND s.product_code = t.product_code "
                    f"WHERE t.country IS NULL;"
                )
                missing_joined = int(cur.fetchone()[0])
                if missing_joined != 0:
                    raise DataRepositoryQueryError(
                        f"Staging-to-target join verification failed for '{target_table}': missing_rows={missing_joined}"
                    )

                cur.execute(
                    f"INSERT INTO {registry_table} "
                    "(dataset_id, version_id, table_name, run_id, row_count, column_count, "
                    "schema_signature, source_checksums, output_checksum, is_active, status, published_utc, notes) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP, %s);",
                    (
                        dataset_id,
                        resolved_version,
                        target_table,
                        active_run_id,
                        expected_rows,
                        stats["column_count"],
                        stats["schema_signature"],
                        checksums_json,
                        stats["output_checksum"],
                        True,
                        "PUBLISHED",
                        notes,
                    ),
                )

                if auto_managed_run:
                    cur.execute(
                        f"UPDATE {runs_table} "
                        "SET status = %s, completed_utc = CURRENT_TIMESTAMP, stage_summary = %s "
                        "WHERE run_id = %s;",
                        (
                            "SUCCEEDED",
                            json.dumps({dataset_id: {"row_count": expected_rows, "version_id": resolved_version}}),
                            active_run_id,
                        ),
                    )

                cur.execute(f"DROP TABLE IF EXISTS {stg_table};")
                conn.commit()
            except Exception as exc:
                try:
                    conn.rollback()
                except Exception:
                    pass
                if auto_managed_run:
                    self._record_run_failure_best_effort(active_run_id, str(exc))
                if self._is_missing_relation_error(exc):
                    raise FileNotFoundError(
                        f"Required PostgreSQL research table missing while saving '{dataset_id}': {self._sanitize_error(exc)}"
                    ) from exc
                if self._is_integrity_error(exc):
                    raise ValueError(
                        f"Constraint/integrity failure saving '{dataset_id}' to '{target_table}': {self._sanitize_error(exc)}"
                    ) from exc
                if isinstance(exc, DataRepositoryError):
                    raise
                raise DataRepositoryQueryError(
                    f"Atomic publication failed for '{target_table}': {self._sanitize_error(exc)}"
                ) from exc
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

        return {
            "dataset_id": dataset_id,
            "version_id": resolved_version,
            "table_name": target_table,
            "run_id": active_run_id,
            "row_count": expected_rows,
            "column_count": stats["column_count"],
            "schema_signature": stats["schema_signature"],
            "source_checksums": dict(source_checksums or {}),
            "output_checksum": stats["output_checksum"],
            "is_active": True,
            "status": "PUBLISHED",
            "notes": notes,
        }

    def save_layer_a_capability_panel(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        return self._save_research_table(
            "layer_a_capability_panel",
            df,
            run_id=run_id,
            version_id=version_id,
            source_checksums=source_checksums,
            notes=notes,
        )

    def save_layer_a_gravity_panel(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        return self._save_research_table(
            "layer_a_gravity_panel",
            df,
            run_id=run_id,
            version_id=version_id,
            source_checksums=source_checksums,
            notes=notes,
        )

    def save_loco_density(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        return self._save_research_table(
            "loco_density_all_years",
            df,
            run_id=run_id,
            version_id=version_id,
            source_checksums=source_checksums,
            notes=notes,
        )

    def save_layer_b_target_panel(self, df: pd.DataFrame, *, run_id: Optional[str] = None, version_id: Optional[str] = None, source_checksums: Optional[Dict[str, str]] = None, notes: Optional[str] = None) -> Dict[str, Any]:
        return self._save_research_table(
            "layer_b_target_panel",
            df,
            run_id=run_id,
            version_id=version_id,
            source_checksums=source_checksums,
            notes=notes,
        )

    def _resolve_table_for_dataset_id(self, dataset_id: str) -> Tuple[str, str]:
        if dataset_id in {
            "comtrade_annual_exports",
            "wdi_indicators_long",
            "indicator_dictionary",
            "country_reference",
            "product_reference",
        }:
            return self.raw_schema, dataset_id
        if dataset_id == "wdi_raw_wide":
            return self.raw_schema, "wdi_indicators_long"
        if dataset_id == "layer_b_at_risk_complete":
            return self.research_schema, "layer_b_target_panel"
        spec = get_table_spec(dataset_id)
        return self.research_schema, spec.table_name

    def dataset_exists(self, dataset_id: str) -> bool:
        schema, table_name = self._resolve_table_for_dataset_id(dataset_id)
        full_table = f"{schema}.{table_name}"
        try:
            with self._connection_scope() as conn:
                cur = conn.cursor()
                try:
                    if dataset_id == "layer_b_at_risk_complete":
                        cur.execute(
                            f"SELECT 1 FROM {full_table} "
                            "WHERE capability_lag2 = 0.0 AND product_entry IS NOT NULL "
                            "AND lagged_density IS NOT NULL AND rd_expenditure_lag2 IS NOT NULL LIMIT 1;"
                        )
                    else:
                        cur.execute(f"SELECT 1 FROM {full_table} LIMIT 1;")
                    return cur.fetchone() is not None
                finally:
                    cur.close()
        except FileNotFoundError:
            return False
        except Exception as exc:
            if self._is_missing_relation_error(exc):
                return False
            raise DataRepositoryQueryError(
                f"Failed to check dataset existence for '{full_table}': {self._sanitize_error(exc)}"
            ) from exc

    def get_dataset_metadata(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        registry_table = f"{self.research_schema}.dataset_registry"
        query = (
            f"SELECT dataset_id, version_id, table_name, run_id, row_count, column_count, "
            "schema_signature, source_checksums, output_checksum, is_active, status, published_utc, notes "
            f"FROM {registry_table} WHERE dataset_id = %s AND is_active = TRUE LIMIT 1;"
        )
        try:
            df = self._execute_query(query, (dataset_id,), table_name=registry_table)
        except FileNotFoundError:
            return None
        if df.empty:
            return None
        rec = df.iloc[0].to_dict()
        if isinstance(rec.get("source_checksums"), str):
            try:
                rec["source_checksums"] = json.loads(rec["source_checksums"])
            except Exception:
                pass
        return rec
