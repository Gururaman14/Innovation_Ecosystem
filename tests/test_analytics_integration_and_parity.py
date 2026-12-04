import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import run_pipeline
from config import LAYER_A_PANEL, MODELS_DIR, RESULTS_DIR
from econometric_models.estimate_hdfe_ppml import run_hdfe_ppml_estimation
from src.decision_analytics.threshold_optimizer import (
    compute_file_sha256,
    evaluate_frozen_thresholds,
    run_threshold_optimization,
    verify_frozen_artifact_integrity,
)
from src.econometrics.firth_logit import run_layer_b_models, run_layer_b_suite
from src.econometrics.ppml import get_verified_ppml_results
from src.machine_learning.chronological_cv import run_chronological_ml_workflow
from src.storage import FileSystemResearchRepository, InMemoryResearchRepository
from src.storage.analytics_interface import validate_analytics_dataframe
from src.storage.postgresql import DataRepositoryQueryError
from src.storage.research_postgresql import PostgreSQLResearchRepository
from src.trajectory.dtw_engine import evaluate_dtw_clustering
from tests.test_research_storage_and_pipeline import (
    SQLITE_SCHEMA_DDL,
    _CopyCapableSQLiteCursor,
    _SQLitePGConnectionProxy,
    _translate_pg_sql_to_sqlite,
)


SQLITE_ANALYTICS_DDL = """
CREATE TABLE research__frozen_threshold_artifacts (
    artifact_id TEXT PRIMARY KEY,
    version TEXT NOT NULL,
    validation_data_sha256 TEXT NOT NULL,
    created_timestamp_utc TEXT NOT NULL,
    artifact_data TEXT NOT NULL
);

CREATE TABLE research__model_runs (
    model_run_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES research__pipeline_runs (run_id),
    stage_name TEXT NOT NULL CHECK (stage_name IN ('econometrics_ppml', 'econometrics_firth', 'ml_chronological_cv', 'threshold_optimization', 'dtw_trajectory')),
    model_family TEXT NOT NULL,
    source_dataset_id TEXT NOT NULL,
    source_version_id TEXT,
    source_checksum TEXT,
    config_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL CHECK (status IN ('RUNNING', 'SUCCEEDED', 'FAILED', 'ROLLED_BACK')),
    is_active INTEGER NOT NULL DEFAULT 0,
    started_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    completed_utc TEXT,
    error_message TEXT
);

CREATE UNIQUE INDEX uq_model_runs_active
    ON research__model_runs (stage_name, model_family)
    WHERE is_active = 1;

CREATE TABLE research__ppml_estimation_results (
    model_id TEXT PRIMARY KEY,
    specification TEXT NOT NULL,
    fixed_effects TEXT NOT NULL,
    n_obs INTEGER NOT NULL,
    separated_dyads_dropped INTEGER NOT NULL,
    deviance REAL NOT NULL,
    deviance_reduction_pct REAL NOT NULL,
    density_coef REAL NOT NULL,
    density_se REAL NOT NULL,
    density_p REAL NOT NULL,
    rd_coef REAL NOT NULL,
    rd_se REAL NOT NULL,
    rd_p REAL NOT NULL,
    inter_coef REAL NOT NULL,
    inter_se REAL NOT NULL,
    inter_p REAL NOT NULL,
    inter_ci_95 TEXT NOT NULL,
    log_gdp_coef REAL,
    log_gdp_se REAL,
    log_gdp_p REAL,
    openness_coef REAL NOT NULL,
    openness_se REAL NOT NULL,
    openness_p REAL NOT NULL,
    sample_diagnostics TEXT NOT NULL DEFAULT '{}',
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE research__firth_hypothesis_results (
    test_id TEXT PRIMARY KEY,
    target_hypothesis TEXT NOT NULL,
    specification TEXT NOT NULL,
    metric TEXT NOT NULL,
    point_estimate REAL NOT NULL,
    se REAL,
    p_value REAL NOT NULL,
    verdict TEXT NOT NULL,
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE research__firth_parameter_estimates (
    model_name TEXT NOT NULL,
    term_name TEXT NOT NULL,
    estimate REAL NOT NULL,
    se REAL NOT NULL,
    p_value REAL,
    n_obs INTEGER NOT NULL,
    n_events INTEGER NOT NULL,
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (model_name, term_name)
);

CREATE TABLE research__ml_cv_folds (
    outer_fold TEXT PRIMARY KEY,
    validation_year INTEGER NOT NULL,
    b6_selected_c REAL NOT NULL,
    b6_selected_l1_ratio REAL NOT NULL,
    b6_inner_val_pr_auc REAL NOT NULL,
    b7_selected_max_depth INTEGER NOT NULL,
    b7_selected_lr REAL NOT NULL,
    b7_selected_n_est INTEGER NOT NULL,
    b7_inner_val_pr_auc REAL NOT NULL,
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE research__ml_predictions (
    split_type TEXT NOT NULL CHECK (split_type IN ('oof', 'test')),
    country TEXT NOT NULL,
    year INTEGER NOT NULL CHECK ((split_type = 'oof' AND year < 2019) OR (split_type = 'test' AND year >= 2019)),
    product_code TEXT NOT NULL,
    fold TEXT,
    actual_entry INTEGER NOT NULL CHECK (actual_entry IN (0, 1)),
    pred_prob_b2_macro REAL NOT NULL,
    pred_prob_b4_firth REAL NOT NULL,
    pred_prob_b6_elasticnet REAL NOT NULL,
    pred_prob_b7_xgboost REAL NOT NULL,
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (split_type, country, year, product_code)
);

CREATE TABLE research__ml_model_metrics (
    split_type TEXT NOT NULL CHECK (split_type IN ('oof', 'test')),
    model_name TEXT NOT NULL,
    validation_design TEXT NOT NULL,
    n_obs INTEGER NOT NULL,
    n_events INTEGER NOT NULL,
    prevalence REAL NOT NULL,
    roc_auc REAL NOT NULL,
    pr_auc REAL NOT NULL,
    brier_score REAL NOT NULL,
    log_loss REAL NOT NULL,
    config_json TEXT NOT NULL,
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (split_type, model_name)
);

CREATE TABLE research__ml_feature_importance (
    model_name TEXT NOT NULL,
    feature_name TEXT NOT NULL,
    importance_type TEXT NOT NULL,
    importance_value REAL NOT NULL,
    rank_order INTEGER NOT NULL,
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (model_name, feature_name, importance_type)
);

CREATE TABLE research__threshold_optimization_results (
    split_type TEXT NOT NULL CHECK (split_type IN ('oof', 'test')),
    model_name TEXT NOT NULL,
    criterion TEXT NOT NULL,
    threshold_value REAL NOT NULL,
    precision_val REAL NOT NULL,
    recall_val REAL NOT NULL,
    f1_val REAL NOT NULL,
    f2_val REAL NOT NULL,
    mcc_val REAL NOT NULL,
    enterprise_cost REAL NOT NULL,
    validation_n INTEGER NOT NULL,
    validation_events INTEGER NOT NULL,
    source_oof_sha256 TEXT NOT NULL,
    artifact_version TEXT NOT NULL,
    is_frozen_verified INTEGER NOT NULL,
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (split_type, model_name, criterion)
);

CREATE TABLE research__threshold_fold_stability (
    model TEXT NOT NULL,
    fold_id TEXT NOT NULL,
    validation_year INTEGER NOT NULL,
    fold_observations_n INTEGER NOT NULL,
    fold_entry_events_n INTEGER NOT NULL,
    fold_prevalence REAL NOT NULL,
    opt_f1_threshold REAL NOT NULL,
    opt_f1_score REAL NOT NULL,
    opt_f1_precision REAL NOT NULL,
    opt_f1_recall REAL NOT NULL,
    opt_f2_threshold REAL NOT NULL,
    opt_f2_score REAL NOT NULL,
    opt_f2_precision REAL NOT NULL,
    opt_f2_recall REAL NOT NULL,
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (model, fold_id)
);

CREATE TABLE research__dtw_trajectory_features (
    country TEXT NOT NULL,
    year INTEGER NOT NULL,
    mean_density REAL NOT NULL,
    rd_intensity REAL NOT NULL,
    active_products INTEGER NOT NULL,
    mean_density_norm REAL NOT NULL,
    rd_intensity_norm REAL NOT NULL,
    active_products_norm REAL NOT NULL,
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country, year)
);

CREATE TABLE research__dtw_pairwise_distances (
    country_i TEXT NOT NULL,
    country_j TEXT NOT NULL,
    dtw_distance REAL NOT NULL CHECK (dtw_distance >= 0.0),
    window_size INTEGER NOT NULL,
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (country_i, country_j)
);

CREATE TABLE research__dtw_run_clusters (
    country TEXT PRIMARY KEY,
    cluster_id INTEGER NOT NULL,
    is_medoid INTEGER NOT NULL CHECK (is_medoid IN (0, 1)),
    cophenetic_correlation REAL NOT NULL,
    pam_loss REAL NOT NULL,
    pam_medoids_json TEXT NOT NULL,
    model_run_id TEXT NOT NULL REFERENCES research__model_runs (model_run_id),
    published_utc TEXT DEFAULT CURRENT_TIMESTAMP
);
"""


class AnalyticsPGSimulator:
    def __init__(self, supports_copy_expert: bool = True):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("PRAGMA foreign_keys = ON;")
        self.db.executescript(SQLITE_SCHEMA_DDL + "\n" + SQLITE_ANALYTICS_DDL)
        self.db.commit()
        self.supports_copy_expert = supports_copy_expert
        self.state = {"queries": [], "named_cursors": [], "fetchmany_sizes": [], "copy_calls": [], "commits": 0, "rollbacks": 0}

    def connect(self):
        return _SQLitePGConnectionProxy(self.db, self.state, supports_copy_expert=self.supports_copy_expert)

    def seed_frozen_threshold_artifact(self, artifact_path: Path = Path("artifacts") / "threshold_selection.json") -> dict:
        with open(artifact_path, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
        meta = payload["artifact_metadata"]
        self.db.execute(
            "INSERT OR REPLACE INTO research__frozen_threshold_artifacts VALUES (?, ?, ?, ?, ?)",
            ("frozen_threshold_selection", str(meta["version"]), str(meta["validation_data_sha256"]), str(meta["created_timestamp_utc"]), json.dumps(payload)),
        )
        self.db.commit()
        return payload

    def close(self):
        self.db.close()

class TestAnalyticsSchemaConstraintsAndRollback(unittest.TestCase):
    def setUp(self):
        self.sim = AnalyticsPGSimulator()
        self.pg_repo = PostgreSQLResearchRepository(connect_fn=self.sim.connect)

    def tearDown(self):
        self.sim.close()

    def test_sql_12_and_13_define_expected_analytics_objects(self):
        sql12 = Path("sql/12_create_analytics_tables.sql").read_text(encoding="utf-8")
        sql13 = Path("sql/13_verify_analytics_tables.sql").read_text(encoding="utf-8")
        expected_tables = [
            "research.model_runs",
            "research.ppml_estimation_results",
            "research.firth_hypothesis_results",
            "research.firth_parameter_estimates",
            "research.ml_cv_folds",
            "research.ml_predictions",
            "research.ml_model_metrics",
            "research.ml_feature_importance",
            "research.threshold_optimization_results",
            "research.threshold_fold_stability",
            "research.dtw_trajectory_features",
            "research.dtw_pairwise_distances",
            "research.dtw_run_clusters",
        ]
        for tbl in expected_tables:
            self.assertIn(tbl, sql12)
            self.assertIn(tbl.split(".")[1], sql13)

    def test_ml_predictions_rejects_temporal_leakage_and_duplicate_pks(self):
        leaked_oof = pd.DataFrame([{
            "split_type": "oof", "country": "USA", "year": 2019, "product_code": "8542", "fold": "Fold_4",
            "actual_entry": 0, "pred_prob_b2_macro": 0.01, "pred_prob_b4_firth": 0.01, "pred_prob_b6_elasticnet": 0.01, "pred_prob_b7_xgboost": 0.01,
        }])
        with self.assertRaises(ValueError):
            validate_analytics_dataframe("ml_predictions", leaked_oof)

        leaked_test = pd.DataFrame([{
            "split_type": "test", "country": "USA", "year": 2018, "product_code": "8542", "fold": None,
            "actual_entry": 0, "pred_prob_b2_macro": 0.01, "pred_prob_b4_firth": 0.01, "pred_prob_b6_elasticnet": 0.01, "pred_prob_b7_xgboost": 0.01,
        }])
        with self.assertRaises(ValueError):
            validate_analytics_dataframe("ml_predictions", leaked_test)

        dup_df = pd.DataFrame([
            {"model_id": "M1", "specification": "S1", "fixed_effects": "None", "n_obs": 10, "separated_dyads_dropped": 0, "deviance": 1.0, "deviance_reduction_pct": 0.0, "density_coef": 1.0, "density_se": 0.1, "density_p": 0.01, "rd_coef": 0.1, "rd_se": 0.1, "rd_p": 0.5, "inter_coef": 0.0, "inter_se": 0.1, "inter_p": 0.5, "inter_ci_95": "[0,0]", "log_gdp_coef": 0.1, "log_gdp_se": 0.1, "log_gdp_p": 0.5, "openness_coef": 0.1, "openness_se": 0.1, "openness_p": 0.5, "sample_diagnostics": "{}"},
            {"model_id": "M1", "specification": "S1", "fixed_effects": "None", "n_obs": 10, "separated_dyads_dropped": 0, "deviance": 1.0, "deviance_reduction_pct": 0.0, "density_coef": 1.0, "density_se": 0.1, "density_p": 0.01, "rd_coef": 0.1, "rd_se": 0.1, "rd_p": 0.5, "inter_coef": 0.0, "inter_se": 0.1, "inter_p": 0.5, "inter_ci_95": "[0,0]", "log_gdp_coef": 0.1, "log_gdp_se": 0.1, "log_gdp_p": 0.5, "openness_coef": 0.1, "openness_se": 0.1, "openness_p": 0.5, "sample_diagnostics": "{}"},
        ])
        with self.assertRaises(ValueError):
            self.pg_repo.save_analytics_table("ppml_estimation_results", dup_df, stage_name="econometrics_ppml", model_family="hdfe_ppml")

    def test_atomic_multi_table_rollback_preserves_prior_v1_results(self):
        v1_tables = {
            "dtw_trajectory_features": pd.DataFrame([{"country": "MYS", "year": 2024, "mean_density": 0.2, "rd_intensity": 1.1, "active_products": 120, "mean_density_norm": 0.0, "rd_intensity_norm": 0.0, "active_products_norm": 0.0}]),
            "dtw_pairwise_distances": pd.DataFrame([{"country_i": "MYS", "country_j": "MYS", "dtw_distance": 0.0, "window_size": 3}]),
            "dtw_run_clusters": pd.DataFrame([{"country": "MYS", "cluster_id": 1, "is_medoid": 1, "cophenetic_correlation": 0.75, "pam_loss": 0.0, "pam_medoids_json": json.dumps(["MYS"])}]),
        }
        v1_meta = self.pg_repo.save_analytics_bundle(stage_name="dtw_trajectory", model_family="multivariate_dtw_pam", tables=v1_tables, source_dataset_id="layer_a_gravity_panel", source_version_id="v1")
        v1_mr_id = v1_meta["dtw_run_clusters"]["model_run_id"]

        def fail_on_cluster(conn, tid, stg_table):
            if tid == "dtw_run_clusters":
                raise RuntimeError("Simulated DB crash mid multi-table commit")

        failing_pg = PostgreSQLResearchRepository(connect_fn=self.sim.connect, pre_publish_hook=fail_on_cluster)
        v2_tables = {
            "dtw_trajectory_features": pd.DataFrame([{"country": "USA", "year": 2024, "mean_density": 0.9, "rd_intensity": 3.4, "active_products": 300, "mean_density_norm": 1.0, "rd_intensity_norm": 1.0, "active_products_norm": 1.0}]),
            "dtw_pairwise_distances": pd.DataFrame([{"country_i": "USA", "country_j": "USA", "dtw_distance": 0.0, "window_size": 3}]),
            "dtw_run_clusters": pd.DataFrame([{"country": "USA", "cluster_id": 2, "is_medoid": 1, "cophenetic_correlation": 0.99, "pam_loss": 0.0, "pam_medoids_json": json.dumps(["USA"])}]),
        }
        rollbacks_before = self.sim.state["rollbacks"]
        with self.assertRaises(DataRepositoryQueryError):
            failing_pg.save_analytics_bundle(stage_name="dtw_trajectory", model_family="multivariate_dtw_pam", tables=v2_tables, model_run_id="mr_v2_failed", source_dataset_id="layer_a_gravity_panel")
        self.assertGreaterEqual(self.sim.state["rollbacks"], rollbacks_before + 1)

        self.assertEqual(list(self.pg_repo.get_analytics_table("dtw_trajectory_features")["country"]), ["MYS"])
        self.assertEqual(list(self.pg_repo.get_analytics_table("dtw_pairwise_distances")["country_i"]), ["MYS"])
        self.assertEqual(list(self.pg_repo.get_analytics_table("dtw_run_clusters")["country"]), ["MYS"])
        self.assertTrue(self.pg_repo.get_model_run(v1_mr_id)["is_active"])

class TestFullAnalyticsIntegrationAndBaselineParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fs_repo = FileSystemResearchRepository()
        cls.sim = AnalyticsPGSimulator()
        cls.pg_repo = PostgreSQLResearchRepository(connect_fn=cls.sim.connect)
        cls.sim.seed_frozen_threshold_artifact()
        df_grav = cls.fs_repo.get_layer_a_gravity_panel()
        df_b = cls.fs_repo.get_layer_b_target_panel()
        cls.grav_meta = cls.pg_repo.save_layer_a_gravity_panel(df_grav, version_id="grav-baseline-v1")
        cls.b_meta = cls.pg_repo.save_layer_b_target_panel(df_b, version_id="layerb-baseline-v1")

    @classmethod
    def tearDownClass(cls):
        cls.sim.close()

    def test_econometrics_ppml_and_firth_parity_and_persistence(self):
        df_ppml_pg = get_verified_ppml_results(write_output=False, repository=self.pg_repo, persist_db=True, verify_layer_a=True)
        df_ppml_fs = pd.read_csv(MODELS_DIR / "ppml_final_results.csv")
        df_ppml_fs["Fixed_Effects"] = df_ppml_fs["Fixed_Effects"].fillna("None")
        pd.testing.assert_frame_equal(df_ppml_pg, df_ppml_fs, atol=1e-10)

        db_ppml = self.pg_repo.get_analytics_table("ppml_estimation_results")
        self.assertEqual(len(db_ppml), 5)
        diag = json.loads(db_ppml["sample_diagnostics"].iloc[0])
        self.assertEqual(diag["estimation_rows"], 79704)
        self.assertEqual(diag["all_zero_separated_dyads"], 85)
        self.assertEqual(diag["source_version_id"], "grav-baseline-v1")

        sub_grav = self.pg_repo.get_layer_a_gravity_panel(countries=["USA", "DEU", "MYS"], years=[2019, 2020, 2021])
        hdfe_pg = run_hdfe_ppml_estimation(repository=InMemoryResearchRepository(layer_a_gravity_panel=sub_grav), max_iter=6, quiet=True)
        hdfe_df = run_hdfe_ppml_estimation(df=sub_grav, max_iter=6, quiet=True)
        self.assertEqual(hdfe_pg["n_obs"], hdfe_df["n_obs"])
        self.assertAlmostEqual(hdfe_pg["deviance"], hdfe_df["deviance"], places=6)

        suite_pg = run_layer_b_suite(repository=self.pg_repo, persist_db=True)
        hyp_disk = pd.read_csv(MODELS_DIR / "authoritative_hypothesis_matrix.csv")
        pd.testing.assert_frame_equal(suite_pg["hypothesis_df"], hyp_disk, atol=1e-10)

        db_hyp = self.pg_repo.get_analytics_table("firth_hypothesis_results")
        db_params = self.pg_repo.get_analytics_table("firth_parameter_estimates")
        self.assertEqual(len(db_hyp), 5)
        self.assertEqual(len(db_params), 12)
        self.assertEqual(int(db_params["n_obs"].iloc[0]), 4147)

        mem_repo = InMemoryResearchRepository(layer_b_target_panel=self.pg_repo.get_layer_b_target_panel())
        hyp_mem = run_layer_b_models(repository=mem_repo, persist_db=True)
        pd.testing.assert_frame_equal(hyp_mem, suite_pg["hypothesis_df"], atol=1e-10)

    def test_chronological_ml_and_threshold_and_dtw_parity_and_versioning(self):
        artifact_path = Path("artifacts") / "threshold_selection.json"
        hash_before = compute_file_sha256(artifact_path)

        ml_res = run_chronological_ml_workflow(nested=True, repository=self.pg_repo, write_output=False, persist_db=True)
        oof_disk = pd.read_csv(RESULTS_DIR / "machine_learning" / "training_chronological_oof_predictions.csv", dtype={"product_code": str})
        oof_disk["product_code"] = oof_disk["product_code"].str.zfill(4)
        test_disk = pd.read_csv(RESULTS_DIR / "machine_learning" / "test_predictions_untouched.csv", dtype={"product_code": str})
        test_disk["product_code"] = test_disk["product_code"].str.zfill(4)
        cv_disk = pd.read_csv(RESULTS_DIR / "machine_learning" / "nested_cv_hyperparameter_log.csv")

        pd.testing.assert_frame_equal(ml_res["oof_df"].sort_values(["country", "year", "product_code"]).reset_index(drop=True), oof_disk.sort_values(["country", "year", "product_code"]).reset_index(drop=True), atol=1e-6)
        pd.testing.assert_frame_equal(ml_res["test_df"].sort_values(["country", "year", "product_code"]).reset_index(drop=True), test_disk.sort_values(["country", "year", "product_code"]).reset_index(drop=True), atol=1e-6)
        self.assertEqual(list(ml_res["cv_folds_df"]["b6_selected_c"]), list(cv_disk["B6_Selected_C"]))
        self.assertEqual(list(ml_res["cv_folds_df"]["b7_selected_n_est"]), list(cv_disk["B7_Selected_N_Est"]))

        db_preds = self.pg_repo.get_analytics_table("ml_predictions")
        self.assertEqual(len(db_preds[db_preds["split_type"] == "oof"]), 1195)
        self.assertEqual(len(db_preds[db_preds["split_type"] == "test"]), 1713)
        self.assertEqual(len(self.pg_repo.get_analytics_table("ml_model_metrics")), 8)
        self.assertEqual(len(self.pg_repo.get_analytics_table("ml_feature_importance")), 32)

        with open(artifact_path, "r", encoding="utf-8") as fp:
            art_payload = json.load(fp)
        ok_sha, _ = verify_frozen_artifact_integrity(art_payload, filepath_oof=RESULTS_DIR / "machine_learning" / "training_chronological_oof_predictions.csv", strict=True)
        self.assertTrue(ok_sha)
        bad_art = json.loads(json.dumps(art_payload))
        bad_art["artifact_metadata"]["validation_data_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            verify_frozen_artifact_integrity(bad_art, filepath_oof=RESULTS_DIR / "machine_learning" / "training_chronological_oof_predictions.csv", strict=True)

        df_official, df_leakage, summary_pg = evaluate_frozen_thresholds(repository=self.pg_repo, write_outputs=False, persist_db=True)
        eval_disk = pd.read_csv(RESULTS_DIR / "decision_analytics" / "test_evaluation_frozen_thresholds.csv")
        pd.testing.assert_frame_equal(df_official, eval_disk, atol=1e-6)
        self.assertEqual(len(df_leakage), 12)
        self.assertEqual(len(self.pg_repo.get_analytics_table("threshold_optimization_results")), 24)
        self.assertEqual(len(self.pg_repo.get_analytics_table("threshold_fold_stability")), 16)
        self.assertEqual(compute_file_sha256(artifact_path), hash_before)

        dtw_pg = evaluate_dtw_clustering(repository=self.pg_repo, write_output=False, persist_db=True)
        dtw_fs = evaluate_dtw_clustering(filepath=LAYER_A_PANEL, write_output=False)
        self.assertEqual(dtw_pg["pam_medoids"], dtw_fs["pam_medoids"])
        self.assertEqual(dtw_pg["cophenetic_correlation"], dtw_fs["cophenetic_correlation"])
        self.assertEqual(dtw_pg["pam_loss"], dtw_fs["pam_loss"])

        dist_disk = pd.read_csv(RESULTS_DIR / "trajectories" / "dtw_distance_matrix.csv", index_col=0)
        dist_db = self.pg_repo.get_analytics_table("dtw_pairwise_distances").pivot(index="country_i", columns="country_j", values="dtw_distance")
        dist_db = dist_db.loc[dist_disk.index, dist_disk.columns]
        np.testing.assert_allclose(dist_db.values, dist_disk.values, rtol=1e-10, atol=1e-10)
        self.assertEqual(len(self.pg_repo.get_analytics_table("dtw_trajectory_features")), 288)
        self.assertEqual(len(self.pg_repo.get_analytics_table("dtw_run_clusters")), 18)

        dtw_pg_2 = evaluate_dtw_clustering(repository=self.pg_repo, write_output=False, persist_db=True)
        self.assertEqual(dtw_pg_2["pam_loss"], dtw_pg["pam_loss"])
        mr_rows = pd.read_sql_query(
            "SELECT model_run_id, is_active, status FROM research__model_runs WHERE stage_name = 'dtw_trajectory' ORDER BY rowid",
            self.sim.db,
        )
        self.assertEqual(len(mr_rows), 2)
        self.assertEqual(list(mr_rows["is_active"]), [0, 1])

    def test_cli_stages_run_id_fs_compatibility_and_failure_status(self):
        from src.storage import ANALYTICS_TABLE_SPECS
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_paths = {tid: Path(tmp_dir) / f"{tid}.csv" for tid in ANALYTICS_TABLE_SPECS}
            tmp_fs = FileSystemResearchRepository(paths=out_paths)
            with patch("run_pipeline.create_research_repository", return_value=tmp_fs):
                rc = run_pipeline.main(["--backend", "filesystem", "--sync-db", "--run-id", "fs_cli_run_01", "--stage", "econometrics"])
            self.assertEqual(rc, 0)
            self.assertTrue((Path(tmp_dir) / "ppml_estimation_results.csv").exists())
            self.assertTrue((Path(tmp_dir) / "firth_hypothesis_results.csv").exists())

        with patch("run_pipeline.create_research_repository", return_value=self.pg_repo):
            self.assertEqual(run_pipeline.main(["--backend", "postgresql", "--sync-db", "--run-id", "pg_cli_ml_01", "--stage", "ml"]), 0)
            self.assertEqual(run_pipeline.main(["--backend", "postgresql", "--sync-db", "--run-id", "pg_cli_thr_01", "--stage", "thresholds"]), 0)
        run_rec = pd.read_sql_query("SELECT run_id, status FROM research__model_runs WHERE run_id = 'pg_cli_ml_01'", self.sim.db)
        self.assertFalse(run_rec.empty)
        self.assertEqual(run_rec["status"].iloc[0], "SUCCEEDED")

        with patch("run_pipeline.create_research_repository", return_value=self.pg_repo), patch("run_pipeline.run_stage_dtw", side_effect=RuntimeError("Simulated CLI DTW crash")):
            with self.assertRaises(RuntimeError):
                run_pipeline.main(["--backend", "postgresql", "--sync-db", "--run-id", "pg_cli_fail_01", "--stage", "dtw"])
        failed_rec = pd.read_sql_query("SELECT run_id, status, error_message FROM research__pipeline_runs WHERE run_id = 'pg_cli_fail_01'", self.sim.db)
        self.assertEqual(failed_rec["status"].iloc[0], "FAILED")
        self.assertIn("Simulated CLI DTW crash", failed_rec["error_message"].iloc[0])

if __name__ == "__main__":
    unittest.main()
