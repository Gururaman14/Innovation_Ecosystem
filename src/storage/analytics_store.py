import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from .analytics_interface import filter_analytics_dataframe, get_analytics_spec, validate_analytics_dataframe
from .research_interface import validate_requested_columns, validate_sql_identifier


def _utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def _analytics_atomic_csv_write(df: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.stem}_", suffix=".tmp", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        df.to_csv(tmp_path, index=False)
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

class LocalAnalyticsStorageMixin:
    def _ensure_analytics_state(self) -> None:
        if not hasattr(self, "_model_runs"):
            self._model_runs: Dict[str, Dict[str, Any]] = {}
        if not hasattr(self, "_analytics_tables"):
            self._analytics_tables: Dict[str, pd.DataFrame] = {}

    def _analytics_csv_path(self, table_id: str) -> Optional[Path]:
        if getattr(self, "backend_name", "") != "filesystem":
            return None
        paths = getattr(self, "_paths", {})
        if table_id in paths:
            return Path(paths[table_id])
        sample_processed = paths.get("layer_b_at_risk_complete")
        if sample_processed is not None:
            results_root = Path(sample_processed).parent.parent
        else:
            results_root = Path("results")
        return results_root / "analytics_store" / f"{table_id}.csv"

    def _frozen_artifact_fs_path(self) -> Optional[Path]:
        if getattr(self, "backend_name", "") != "filesystem":
            return None
        paths = getattr(self, "_paths", {})
        if "frozen_threshold_selection" in paths:
            return Path(paths["frozen_threshold_selection"])
        wdi_path = paths.get("wdi_indicators_long")
        if wdi_path is not None:
            candidate = Path(wdi_path).parent.parent.parent.parent / "artifacts" / "threshold_selection.json"
            return candidate
        return Path("artifacts") / "threshold_selection.json"

    def start_model_run(self, stage_name: str, model_family: str, *, run_id: Optional[str] = None, model_run_id: Optional[str] = None, source_dataset_id: str = "", source_version_id: Optional[str] = None, source_checksum: Optional[str] = None, config: Optional[Dict[str, Any]] = None) -> str:
        self._ensure_analytics_state()
        parent_run_id = run_id or self.start_pipeline_run(stage_name)
        resolved = model_run_id or f"mr_{uuid.uuid4().hex[:14]}"
        self._model_runs[resolved] = {
            "model_run_id": resolved,
            "run_id": parent_run_id,
            "stage_name": stage_name,
            "model_family": model_family,
            "source_dataset_id": source_dataset_id,
            "source_version_id": source_version_id,
            "source_checksum": source_checksum,
            "config_json": dict(config or {}),
            "metrics_json": {},
            "status": "RUNNING",
            "is_active": False,
            "started_utc": _utc_iso(),
            "completed_utc": None,
            "error_message": None,
        }
        return resolved

    def finish_model_run(self, model_run_id: str, status: str, *, metrics: Optional[Dict[str, Any]] = None, error_message: Optional[str] = None, activate: bool = True) -> None:
        self._ensure_analytics_state()
        if status not in {"RUNNING", "SUCCEEDED", "FAILED", "ROLLED_BACK"}:
            raise ValueError(f"Unsupported model_run status: {status!r}")
        entry = self._model_runs.get(model_run_id)
        if entry is None:
            raise KeyError(f"Unknown model_run_id '{model_run_id}'")
        if status == "SUCCEEDED" and activate:
            for other in self._model_runs.values():
                if other["stage_name"] == entry["stage_name"] and other["model_family"] == entry["model_family"] and other["is_active"]:
                    other["is_active"] = False
            entry["is_active"] = True
        else:
            entry["is_active"] = False
        entry["status"] = status
        entry["metrics_json"] = dict(metrics or {})
        entry["completed_utc"] = _utc_iso()
        entry["error_message"] = error_message

    def get_model_run(self, model_run_id: str) -> Optional[Dict[str, Any]]:
        self._ensure_analytics_state()
        entry = self._model_runs.get(model_run_id)
        return dict(entry) if entry is not None else None

    def save_analytics_table(self, table_id: str, df: pd.DataFrame, *, model_run_id: Optional[str] = None, run_id: Optional[str] = None, stage_name: str = "econometrics_firth", model_family: str = "default", source_dataset_id: str = "", source_version_id: Optional[str] = None, source_checksum: Optional[str] = None, config: Optional[Dict[str, Any]] = None, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.save_analytics_bundle(
            stage_name=stage_name,
            model_family=model_family,
            tables={table_id: df},
            run_id=run_id,
            model_run_id=model_run_id,
            source_dataset_id=source_dataset_id,
            source_version_id=source_version_id,
            source_checksum=source_checksum,
            config=config,
            metrics=metrics,
        )[table_id]

    def save_analytics_bundle(self, *, stage_name: str, model_family: str, tables: Mapping[str, pd.DataFrame], run_id: Optional[str] = None, model_run_id: Optional[str] = None, source_dataset_id: str = "", source_version_id: Optional[str] = None, source_checksum: Optional[str] = None, config: Optional[Dict[str, Any]] = None, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
        self._ensure_analytics_state()
        if not tables:
            raise ValueError("Cannot persist empty analytics bundle.")
        validated: Dict[str, Tuple[pd.DataFrame, Dict[str, Any]]] = {
            tid: validate_analytics_dataframe(tid, frame) for tid, frame in tables.items()
        }
        auto_model_run = model_run_id is None
        active_mr_id = model_run_id or self.start_model_run(
            stage_name,
            model_family,
            run_id=run_id,
            source_dataset_id=source_dataset_id,
            source_version_id=source_version_id,
            source_checksum=source_checksum,
            config=config,
        )
        prev_tables = {tid: self._analytics_tables[tid].copy(deep=True) for tid in validated if tid in self._analytics_tables}
        prev_files: Dict[str, Optional[bytes]] = {}
        results: Dict[str, Dict[str, Any]] = {}
        try:
            if hasattr(self, "_pre_publish_hook") and self._pre_publish_hook is not None:
                self._pre_publish_hook(self, stage_name, active_mr_id)
            for tid, (norm_df, stats) in validated.items():
                csv_path = self._analytics_csv_path(tid)
                if csv_path is not None:
                    prev_files[tid] = csv_path.read_bytes() if csv_path.exists() else None
                    _analytics_atomic_csv_write(norm_df, csv_path)
                self._analytics_tables[tid] = norm_df.copy(deep=True)
                results[tid] = {**stats, "model_run_id": active_mr_id, "status": "PUBLISHED", "is_active": True}
            if auto_model_run:
                self.finish_model_run(active_mr_id, "SUCCEEDED", metrics=metrics or {k: v["row_count"] for k, v in results.items()})
        except Exception as exc:
            for tid in validated:
                if tid in prev_tables:
                    self._analytics_tables[tid] = prev_tables[tid]
                else:
                    self._analytics_tables.pop(tid, None)
                if tid in prev_files:
                    csv_path = self._analytics_csv_path(tid)
                    if csv_path is not None:
                        if prev_files[tid] is None:
                            csv_path.unlink(missing_ok=True)
                        else:
                            csv_path.write_bytes(prev_files[tid])
            self.finish_model_run(active_mr_id, "ROLLED_BACK", error_message=str(exc), activate=False)
            raise
        return results

    def analytics_table_exists(self, table_id: str) -> bool:
        self._ensure_analytics_state()
        get_analytics_spec(table_id)
        if table_id in self._analytics_tables and not self._analytics_tables[table_id].empty:
            return True
        csv_path = self._analytics_csv_path(table_id)
        return csv_path is not None and csv_path.exists()

    def get_analytics_table(self, table_id: str, *, filters: Optional[Mapping[str, Any]] = None, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
        self._ensure_analytics_state()
        spec = get_analytics_spec(table_id)
        if table_id in self._analytics_tables:
            df = self._analytics_tables[table_id].copy(deep=True)
        else:
            csv_path = self._analytics_csv_path(table_id)
            if csv_path is None or not csv_path.exists():
                raise FileNotFoundError(f"Required analytics dataset '{table_id}' is not available in backend '{self.backend_name}'.")
            read_kwargs: Dict[str, Any] = {}
            if "product_code" in spec.columns:
                read_kwargs["dtype"] = {"product_code": str}
            df = pd.read_csv(csv_path, **read_kwargs)
        return filter_analytics_dataframe(table_id, df, filters=filters, columns=columns)

    def get_frozen_threshold_artifact(self, artifact_id: str = "frozen_threshold_selection") -> Dict[str, Any]:
        self._ensure_analytics_state()
        frozen_store = getattr(self, "_frozen_artifacts", {})
        if artifact_id in frozen_store:
            return json.loads(json.dumps(frozen_store[artifact_id]))
        path = self._frozen_artifact_fs_path()
        if path is not None and path.exists():
            with open(path, "r", encoding="utf-8") as fp:
                return json.load(fp)
        raise FileNotFoundError(f"Frozen threshold artifact '{artifact_id}' not found in backend '{self.backend_name}'.")

class PostgreSQLAnalyticsMixin:
    def _ensure_pg_runs(self, cur: Any, run_id: str, pipeline_name: str, source_checksums: Optional[Dict[str, str]] = None) -> None:
        runs_table = f"{self.research_schema}.pipeline_runs"
        cur.execute(f"SELECT 1 FROM {runs_table} WHERE run_id = %s;", (run_id,))
        if cur.fetchone() is None:
            cur.execute(
                f"INSERT INTO {runs_table} (run_id, pipeline_name, backend, status, stage_summary, source_checksums) VALUES (%s, %s, %s, %s, %s, %s);",
                (run_id, pipeline_name, self.backend_name, "RUNNING", "{}", json.dumps(source_checksums or {}, sort_keys=True)),
            )

    def start_model_run(self, stage_name: str, model_family: str, *, run_id: Optional[str] = None, model_run_id: Optional[str] = None, source_dataset_id: str = "", source_version_id: Optional[str] = None, source_checksum: Optional[str] = None, config: Optional[Dict[str, Any]] = None) -> str:
        resolved_run_id = run_id or self.start_pipeline_run(stage_name)
        resolved = model_run_id or f"mr_{uuid.uuid4().hex[:14]}"
        mr_table = f"{self.research_schema}.model_runs"
        cfg_json = json.dumps(config or {}, sort_keys=True)
        with self._connection_scope() as conn:
            cur = conn.cursor()
            try:
                self._ensure_pg_runs(cur, resolved_run_id, stage_name)
                cur.execute(f"SELECT 1 FROM {mr_table} WHERE model_run_id = %s;", (resolved,))
                if cur.fetchone() is None:
                    cur.execute(
                        f"INSERT INTO {mr_table} (model_run_id, run_id, stage_name, model_family, source_dataset_id, source_version_id, source_checksum, config_json, metrics_json, status, is_active) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);",
                        (resolved, resolved_run_id, stage_name, model_family, source_dataset_id, source_version_id, source_checksum, cfg_json, "{}", "RUNNING", False),
                    )
                conn.commit()
            except Exception as exc:
                try:
                    conn.rollback()
                except Exception:
                    pass
                if self._is_missing_relation_error(exc):
                    raise FileNotFoundError(f"Required PostgreSQL table '{mr_table}' does not exist.") from exc
                raise self._wrap_query_error(f"Failed to record model run in '{mr_table}'", exc) from exc
            finally:
                try:
                    cur.close()
                except Exception:
                    pass
        return resolved

    def finish_model_run(self, model_run_id: str, status: str, *, metrics: Optional[Dict[str, Any]] = None, error_message: Optional[str] = None, activate: bool = True) -> None:
        if status not in {"RUNNING", "SUCCEEDED", "FAILED", "ROLLED_BACK"}:
            raise ValueError(f"Unsupported model_run status: {status!r}")
        mr_table = f"{self.research_schema}.model_runs"
        metrics_json = json.dumps(metrics or {}, sort_keys=True)
        sanitized_err = self._sanitize_error(error_message) if error_message else None
        with self._connection_scope() as conn:
            cur = conn.cursor()
            try:
                if status == "SUCCEEDED" and activate:
                    cur.execute(f"SELECT stage_name, model_family FROM {mr_table} WHERE model_run_id = %s;", (model_run_id,))
                    row = cur.fetchone()
                    if row is not None:
                        cur.execute(f"UPDATE {mr_table} SET is_active = FALSE WHERE stage_name = %s AND model_family = %s AND is_active = TRUE;", (row[0], row[1]))
                is_act = bool(status == "SUCCEEDED" and activate)
                cur.execute(
                    f"UPDATE {mr_table} SET status = %s, metrics_json = %s, completed_utc = CURRENT_TIMESTAMP, error_message = %s, is_active = %s WHERE model_run_id = %s;",
                    (status, metrics_json, sanitized_err, is_act, model_run_id),
                )
                conn.commit()
            except Exception as exc:
                try:
                    conn.rollback()
                except Exception:
                    pass
                raise self._wrap_query_error(f"Failed to finalize model run '{model_run_id}'", exc) from exc
            finally:
                try:
                    cur.close()
                except Exception:
                    pass

    def get_model_run(self, model_run_id: str) -> Optional[Dict[str, Any]]:
        mr_table = f"{self.research_schema}.model_runs"
        query = (
            f"SELECT model_run_id, run_id, stage_name, model_family, source_dataset_id, source_version_id, source_checksum, config_json, metrics_json, status, is_active, started_utc, completed_utc, error_message "
            f"FROM {mr_table} WHERE model_run_id = %s LIMIT 1;"
        )
        try:
            df = self._execute_query(query, (model_run_id,), table_name=mr_table)
        except FileNotFoundError:
            return None
        if df.empty:
            return None
        rec = df.iloc[0].to_dict()
        for jcol in ("config_json", "metrics_json"):
            if isinstance(rec.get(jcol), str):
                try:
                    rec[jcol] = json.loads(rec[jcol])
                except Exception:
                    pass
        rec["is_active"] = bool(rec.get("is_active", False))
        return rec

    def _record_model_run_failure_best_effort(self, model_run_id: str, error_message: str) -> None:
        try:
            self.finish_model_run(model_run_id, "ROLLED_BACK", error_message=error_message, activate=False)
        except Exception as exc:
            self.logger.warning("Could not persist failed model_run '%s': %s", model_run_id, self._sanitize_error(exc))

    def save_analytics_table(self, table_id: str, df: pd.DataFrame, *, model_run_id: Optional[str] = None, run_id: Optional[str] = None, stage_name: str = "econometrics_firth", model_family: str = "default", source_dataset_id: str = "", source_version_id: Optional[str] = None, source_checksum: Optional[str] = None, config: Optional[Dict[str, Any]] = None, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return self.save_analytics_bundle(
            stage_name=stage_name,
            model_family=model_family,
            tables={table_id: df},
            run_id=run_id,
            model_run_id=model_run_id,
            source_dataset_id=source_dataset_id,
            source_version_id=source_version_id,
            source_checksum=source_checksum,
            config=config,
            metrics=metrics,
        )[table_id]

    def save_analytics_bundle(self, *, stage_name: str, model_family: str, tables: Mapping[str, pd.DataFrame], run_id: Optional[str] = None, model_run_id: Optional[str] = None, source_dataset_id: str = "", source_version_id: Optional[str] = None, source_checksum: Optional[str] = None, config: Optional[Dict[str, Any]] = None, metrics: Optional[Dict[str, Any]] = None) -> Dict[str, Dict[str, Any]]:
        if not tables:
            raise ValueError("Cannot persist empty analytics bundle.")
        validated: Dict[str, Tuple[pd.DataFrame, Dict[str, Any]]] = {
            tid: validate_analytics_dataframe(tid, frame) for tid, frame in tables.items()
        }
        auto_model_run = model_run_id is None
        active_run_id = run_id or uuid.uuid4().hex[:16]
        active_mr_id = model_run_id or f"mr_{uuid.uuid4().hex[:14]}"
        mr_table = f"{self.research_schema}.model_runs"
        cfg_json = json.dumps(config or {}, sort_keys=True)
        published_meta: Dict[str, Dict[str, Any]] = {}
        staged_names: List[str] = []

        with self._connection_scope() as conn:
            cur = conn.cursor()
            try:
                self._ensure_pg_runs(cur, active_run_id, stage_name)
                cur.execute(f"SELECT 1 FROM {mr_table} WHERE model_run_id = %s;", (active_mr_id,))
                if cur.fetchone() is None:
                    cur.execute(
                        f"INSERT INTO {mr_table} (model_run_id, run_id, stage_name, model_family, source_dataset_id, source_version_id, source_checksum, config_json, metrics_json, status, is_active) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s);",
                        (active_mr_id, active_run_id, stage_name, model_family, source_dataset_id, source_version_id, source_checksum, cfg_json, "{}", "RUNNING", False),
                    )
                for tid, (norm_df, stats) in validated.items():
                    spec = get_analytics_spec(tid)
                    target_table = f"{self.research_schema}.{spec.table_name}"
                    stg_table = validate_sql_identifier(f"stg_{tid}_{uuid.uuid4().hex[:8]}", "staging table")
                    staged_names.append(stg_table)
                    all_cols = list(spec.columns) + ["model_run_id"]
                    col_defs = [f"{c} {spec.sql_types[c]}" for c in spec.columns] + [
                        "model_run_id VARCHAR(64) NOT NULL",
                        f"PRIMARY KEY ({', '.join(spec.pk_columns)})",
                    ]
                    raw_columns: List[List[Any]] = []
                    for col in spec.columns:
                        vals = norm_df[col].tolist()
                        if col in spec.float_columns:
                            raw_columns.append([None if pd.isna(v) else float(v) for v in vals])
                        elif col in spec.int_columns:
                            raw_columns.append([int(v) for v in vals])
                        elif col in spec.bool_columns:
                            raw_columns.append([bool(v) for v in vals])
                        else:
                            raw_columns.append([None if pd.isna(v) else str(v) for v in vals])
                    rows = [tuple(col_vals[i] for col_vals in raw_columns) + (active_mr_id,) for i in range(len(norm_df))]
                    cur.execute(f"CREATE TEMP TABLE {stg_table} ({', '.join(col_defs)});")
                    self._bulk_stage_rows(cur, stg_table, all_cols, rows)
                    cur.execute(f"SELECT COUNT(*) FROM {stg_table};")
                    if int(cur.fetchone()[0]) != stats["row_count"]:
                        raise self._wrap_query_error(f"Staging count mismatch for '{target_table}'", ValueError("staged count mismatch"))
                    if self._pre_publish_hook is not None:
                        self._pre_publish_hook(conn, tid, stg_table)
                    cur.execute(f"DELETE FROM {target_table};")
                    cols_csv = ", ".join(all_cols)
                    cur.execute(f"INSERT INTO {target_table} ({cols_csv}) SELECT {cols_csv} FROM {stg_table};")
                    cur.execute(f"SELECT COUNT(*) FROM {target_table};")
                    if int(cur.fetchone()[0]) != stats["row_count"]:
                        raise self._wrap_query_error(f"Post-publish count mismatch for '{target_table}'", ValueError("published count mismatch"))
                    cur.execute(f"DROP TABLE IF EXISTS {stg_table};")
                    published_meta[tid] = {**stats, "table_name": target_table, "model_run_id": active_mr_id, "status": "PUBLISHED", "is_active": True}

                if auto_model_run:
                    cur.execute(f"UPDATE {mr_table} SET is_active = FALSE WHERE stage_name = %s AND model_family = %s AND is_active = TRUE;", (stage_name, model_family))
                    cur.execute(
                        f"UPDATE {mr_table} SET status = %s, metrics_json = %s, completed_utc = CURRENT_TIMESTAMP, is_active = TRUE WHERE model_run_id = %s;",
                        ("SUCCEEDED", json.dumps(metrics or {k: v["row_count"] for k, v in published_meta.items()}, sort_keys=True), active_mr_id),
                    )
                    if run_id is None:
                        runs_table = f"{self.research_schema}.pipeline_runs"
                        cur.execute(
                            f"UPDATE {runs_table} SET status = %s, completed_utc = CURRENT_TIMESTAMP, stage_summary = %s WHERE run_id = %s;",
                            ("SUCCEEDED", json.dumps({stage_name: {k: v["row_count"] for k, v in published_meta.items()}}, sort_keys=True), active_run_id),
                        )
                conn.commit()
            except Exception as exc:
                try:
                    conn.rollback()
                except Exception:
                    pass
                if auto_model_run:
                    self._record_model_run_failure_best_effort(active_mr_id, str(exc))
                if self._is_missing_relation_error(exc):
                    raise FileNotFoundError(f"Required PostgreSQL analytics table missing during '{stage_name}': {self._sanitize_error(exc)}") from exc
                if self._is_integrity_error(exc):
                    raise ValueError(f"Constraint failure saving analytics stage '{stage_name}': {self._sanitize_error(exc)}") from exc
                raise self._wrap_query_error(f"Atomic analytics publication failed for '{stage_name}'", exc) from exc
            finally:
                try:
                    cur.close()
                except Exception:
                    pass
        return published_meta

    def analytics_table_exists(self, table_id: str) -> bool:
        spec = get_analytics_spec(table_id)
        full_table = f"{self.research_schema}.{spec.table_name}"
        try:
            with self._connection_scope() as conn:
                cur = conn.cursor()
                try:
                    cur.execute(f"SELECT 1 FROM {full_table} LIMIT 1;")
                    return cur.fetchone() is not None
                finally:
                    cur.close()
        except Exception as exc:
            if self._is_missing_relation_error(exc):
                return False
            raise self._wrap_query_error(f"Failed checking analytics table '{full_table}'", exc) from exc

    def get_analytics_table(self, table_id: str, *, filters: Optional[Mapping[str, Any]] = None, columns: Optional[Sequence[str]] = None) -> pd.DataFrame:
        spec = get_analytics_spec(table_id)
        table = f"{self.research_schema}.{spec.table_name}"
        selected_cols = validate_requested_columns(columns, spec.columns, table_id) or list(spec.columns)
        for c in selected_cols:
            validate_sql_identifier(c, "analytics column")
        where_parts: List[str] = []
        params: List[Any] = []
        if filters:
            for col, val in filters.items():
                validate_sql_identifier(col, "filter column")
                if col not in spec.columns:
                    raise ValueError(f"Unsupported filter column '{col}' for '{table_id}'.")
                if isinstance(val, (list, tuple, set)):
                    vals = list(val)
                    if not vals:
                        return pd.DataFrame(columns=selected_cols)
                    clause, clause_params = self._build_in_clause(col, vals)
                    where_parts.append(clause)
                    params.extend(clause_params)
                elif val is None:
                    where_parts.append(f"{col} IS NULL")
                else:
                    where_parts.append(f"{col} = %s")
                    params.append(val)
        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        query = f"SELECT {', '.join(selected_cols)} FROM {table}{where_sql} ORDER BY {', '.join(spec.default_order_by)};"
        df = self._execute_query(query, params, table_name=table)
        if df.empty and not filters:
            raise FileNotFoundError(f"Required PostgreSQL analytics dataset '{table_id}' (table '{table}') contains 0 rows.")
        if "product_code" in df.columns:
            from .research_interface import normalize_product_code_series
            df["product_code"] = normalize_product_code_series(df["product_code"])
        for col in spec.bool_columns:
            if col in df.columns:
                df[col] = df[col].astype(bool)
        for col in spec.int_columns:
            if col in df.columns and not df.empty:
                df[col] = pd.to_numeric(df[col], errors="raise").astype("int64")
        for col in spec.float_columns:
            if col in df.columns and not df.empty:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        return df.copy(deep=True)

    def get_frozen_threshold_artifact(self, artifact_id: str = "frozen_threshold_selection") -> Dict[str, Any]:
        table = f"{self.research_schema}.frozen_threshold_artifacts"
        df = self._execute_query(f"SELECT artifact_data FROM {table} WHERE artifact_id = %s;", (artifact_id,), table_name=table)
        if df.empty:
            raise FileNotFoundError(f"Frozen threshold artifact '{artifact_id}' not found in PostgreSQL table '{table}'.")
        payload = df["artifact_data"].iloc[0]
        if isinstance(payload, str):
            return json.loads(payload)
        return dict(payload)
