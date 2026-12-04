import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.express as px

import dashboard.app as dashboard_app
from dashboard.components import style_figure
from dashboard.data_loader import (
    load_cached_analytics_bundle,
    load_cached_data,
    load_cached_policy_simulator,
    load_cached_siting_advisor,
    resolve_research_repository,
)
from dashboard.styles import get_custom_css
from dashboard.views.decision_analytics import render_decision_analytics
from dashboard.views.overview import render_overview
from dashboard.views.policy_simulator import render_policy_simulator
from dashboard.views.siting import render_enterprise_siting
from dashboard.views.trajectories import render_trajectories
from src.decision_analytics.counterfactual_simulator import CounterfactualPolicySimulator, run_multi_strategy_comparison
from src.decision_analytics.siting_advisor import HighTechSitingAdvisor, format_executive_report
from src.econometrics.ppml import get_verified_ppml_results
from src.storage import (
    FileSystemDataRepository,
    FileSystemResearchRepository,
    InMemoryDataRepository,
    InMemoryResearchRepository,
    get_repository_cache_identity,
)
from src.storage.postgresql import DataRepositoryConnectionError, DataRepositoryQueryError, PostgreSQLDataRepository
from src.storage.research_interface import WDI_LAG2_COLUMNS
from src.storage.research_postgresql import PostgreSQLResearchRepository
from tests.test_analytics_integration_and_parity import AnalyticsPGSimulator


class _BlockProxy:
    def __init__(self, root):
        self._root = root

    def __enter__(self):
        return self._root

    def __exit__(self, exc_type, exc, tb):
        return False

    def __getattr__(self, name):
        return getattr(self._root, name)

class _StreamlitStub:
    def __init__(self, widget_overrides=None):
        self.widget_overrides = dict(widget_overrides or {})
        self.session_state = {}
        self.sidebar = _BlockProxy(self)
        self.markdown_calls = []
        self.metrics = []
        self.charts = []
        self.chart_kwargs = []
        self.tables = []
        self.warnings = []
        self.infos = []
        self.errors = []
        self.captions = []
        self.jsons = []
        self.selectbox_calls = []
        self.slider_calls = []
        self.stopped = False

    def set_page_config(self, **kwargs):
        pass

    def markdown(self, text, **kwargs):
        self.markdown_calls.append(str(text))

    def write(self, *args, **kwargs):
        self.markdown_calls.extend(str(a) for a in args)

    def caption(self, text):
        self.captions.append(str(text))

    def info(self, text):
        self.infos.append(str(text))

    def warning(self, text):
        self.warnings.append(str(text))

    def error(self, text):
        self.errors.append(str(text))

    def stop(self):
        self.stopped = True

    def metric(self, label, value, **kwargs):
        self.metrics.append((label, value))

    def plotly_chart(self, fig, **kwargs):
        self.charts.append(fig)
        self.chart_kwargs.append(dict(kwargs))

    def dataframe(self, df, **kwargs):
        self.tables.append(df.copy() if isinstance(df, pd.DataFrame) else df)

    def table(self, df):
        self.tables.append(df.copy() if isinstance(df, pd.DataFrame) else df)

    def json(self, obj):
        self.jsons.append(obj)

    def columns(self, spec, **kwargs):
        n = spec if isinstance(spec, int) else len(spec)
        return [_BlockProxy(self) for _ in range(n)]

    def tabs(self, labels):
        return [_BlockProxy(self) for _ in labels]

    def expander(self, label, **kwargs):
        return _BlockProxy(self)

    def selectbox(self, label, options, index=0, **kwargs):
        opts = list(options)
        self.selectbox_calls.append((label, opts))
        if label in self.widget_overrides:
            return self.widget_overrides[label]
        return opts[index] if opts else None

    def multiselect(self, label, options, default=None, **kwargs):
        if label in self.widget_overrides:
            return list(self.widget_overrides[label])
        return list(default) if default is not None else list(options)[:2]

    def slider(self, label, min_value=None, max_value=None, value=None, **kwargs):
        self.slider_calls.append({"label": label, "min_value": min_value, "max_value": max_value, "value": value, "step": kwargs.get("step")})
        if label in self.widget_overrides:
            return self.widget_overrides[label]
        return value

    def radio(self, label, options, **kwargs):
        opts = list(options)
        if label in self.widget_overrides:
            return self.widget_overrides[label]
        return opts[0] if opts else None

def _build_synthetic_research_frames():
    rows_a_cap = []
    rows_a_grav = []
    rows_b = []
    wdi_common = {col: 1.0 for col in WDI_LAG2_COLUMNS}
    wdi_common.update({"trade_openness_lag2": 135.0, "rd_expenditure_lag2": 1.05, "gdp_current_usd_lag2": 4.2e11})
    country_cfgs = [
        ("DEU", 0.5107, 3.07, 4.4e12, 85.0, 2, 1.5e8),
        ("MYS", 0.1908, 1.01, 4.2e11, 132.0, 1, 8.0e7),
        ("USA", 0.3071, 3.49, 2.7e13, 27.0, 2, 2.2e8),
    ]
    prods = [
        ("8479", "Machinery and mechanical appliances", "Machinery", "Industrial", 0.5107),
        ("8542", "Electronic integrated circuits", "Computers and Electronics", "Electronics", 0.1200),
    ]
    for country, base_d, rd_val, gdp_val, open_val, clus, exp_base in country_cfgs:
        for yr in (2018, 2024):
            for p_code, p_name, sector, cat, dens_override in prods:
                dens = dens_override if country == "DEU" and p_code == "8479" else (0.1908 if country == "MYS" and p_code == "8542" else (0.3071 if country == "USA" and p_code == "8542" else base_d * 0.6))
                exp_val = exp_base * (1.1 if yr == 2024 else 1.0)
                rows_a_cap.append({
                    "country": country,
                    "year": yr,
                    "product_code": p_code,
                    "export_value_usd": exp_val,
                    "Trade_Status": "Active" if dens > 0.25 else "Latent",
                    "total_merchandise_exports_usd": exp_val * 20.0,
                    "product_name": p_name,
                    "category": cat,
                    "is_target": 1,
                    "rca": 1.4 if dens > 0.25 else 0.4,
                    "capability": 1.0 if dens > 0.25 else 0.0,
                })
                grav_row = {
                    "country": country,
                    "year": yr,
                    "product_code": p_code,
                    "export_value_usd": exp_val,
                    "Trade_Status": "Active" if dens > 0.25 else "Latent",
                    "total_merchandise_exports_usd": exp_val * 20.0,
                    "product_name": p_name,
                    "category": cat,
                    "is_target": 1,
                    "rca": 1.4 if dens > 0.25 else 0.4,
                    "capability": 1.0 if dens > 0.25 else 0.0,
                    "density_lag2": dens,
                    "lagged_density": dens,
                    **wdi_common,
                    "rd_expenditure_lag2": rd_val,
                    "gdp_current_usd_lag2": gdp_val,
                    "trade_openness_lag2": open_val,
                    "log_export_value": float(np.log(exp_val)),
                }
                rows_a_grav.append(grav_row)
                rows_b.append({
                    "country": country,
                    "year": yr,
                    "product_code": p_code,
                    "export_value_usd": exp_val,
                    "Trade_Status": "Active" if dens > 0.25 else "Latent",
                    "total_merchandise_exports_usd": exp_val * 20.0,
                    "product_name": p_name,
                    "sector": sector,
                    "is_target": 1,
                    "rca": 1.4 if dens > 0.25 else 0.4,
                    "capability": 1.0 if dens > 0.25 else 0.0,
                    "density_lag2": dens,
                    "lagged_density": dens,
                    "capability_lag2": 0.0,
                    "product_entry": 1.0 if (country == "DEU" and yr == 2024 and p_code == "8479") else 0.0,
                    **wdi_common,
                    "rd_expenditure_lag2": rd_val,
                    "gdp_current_usd_lag2": gdp_val,
                    "trade_openness_lag2": open_val,
                })
    return pd.DataFrame(rows_a_cap), pd.DataFrame(rows_a_grav), pd.DataFrame(rows_b), prods, country_cfgs

def _seed_full_analytics_pg():
    pg_sim = AnalyticsPGSimulator()
    pg_repo = PostgreSQLResearchRepository(connect_fn=pg_sim.connect)
    df_cap, df_grav, df_b, prods, country_cfgs = _build_synthetic_research_frames()

    for idx, (p_code, p_name, sector, cat, _) in enumerate(prods):
        pg_sim.db.execute(
            "INSERT INTO raw__product_reference VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (p_code, int(p_code), p_code, p_name, cat, 1, p_name, sector, 1, "prod.csv", f"sha_p_{idx}"),
        )
    for idx, (c_code, _, _, _, _, clus, _) in enumerate(country_cfgs):
        pg_sim.db.execute(
            "INSERT INTO raw__country_reference VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (c_code, c_code, 100 + idx, "Europe" if c_code == "DEU" else "Asia/Americas", "Advanced" if c_code != "MYS" else "Emerging", "Core", "test", "country.csv", f"sha_c_{idx}"),
        )
    pg_sim.db.commit()

    pg_repo.save_layer_a_capability_panel(df_cap)
    pg_repo.save_layer_a_gravity_panel(df_grav)
    pg_repo.save_layer_b_target_panel(df_b)
    pg_sim.seed_frozen_threshold_artifact()

    get_verified_ppml_results(repository=pg_repo, persist_db=True, verify_layer_a=True, write_output=False)

    firth_hyp = pd.DataFrame([{"test_id": "H1-A", "target_hypothesis": "Adjacent Reinforcement", "specification": "Model B2", "metric": "beta_3", "point_estimate": 0.7704, "se": 1.5991, "p_value": 0.6300, "verdict": "Not Supported (p > 0.05)"}])
    firth_par = pd.DataFrame([{"model_name": "Model_B4_Firth", "term_name": "density_lag2", "estimate": 1.8779, "se": 1.1, "p_value": 0.09, "n_obs": 4147, "n_events": 166}])
    pg_repo.save_analytics_bundle(stage_name="econometrics_firth", model_family="firth", tables={"firth_hypothesis_results": firth_hyp, "firth_parameter_estimates": firth_par})

    cv_df = pd.DataFrame([{"outer_fold": "Fold_2014", "validation_year": 2014, "b6_selected_c": 1.0, "b6_selected_l1_ratio": 0.5, "b6_inner_val_pr_auc": 0.08, "b7_selected_max_depth": 3, "b7_selected_lr": 0.05, "b7_selected_n_est": 100, "b7_inner_val_pr_auc": 0.09}])
    preds_df = pd.DataFrame([
        {"split_type": "test", "country": "DEU", "year": 2024, "product_code": "8479", "fold": "test", "actual_entry": 1, "pred_prob_b2_macro": 0.09, "pred_prob_b4_firth": 0.11, "pred_prob_b6_elasticnet": 0.15, "pred_prob_b7_xgboost": 0.21},
        {"split_type": "test", "country": "MYS", "year": 2024, "product_code": "8542", "fold": "test", "actual_entry": 0, "pred_prob_b2_macro": 0.02, "pred_prob_b4_firth": 0.03, "pred_prob_b6_elasticnet": 0.04, "pred_prob_b7_xgboost": 0.03},
    ])
    metrics_df = pd.DataFrame([
        {"split_type": "oof", "model_name": "Model B7 (XGBoost)", "validation_design": "Chronological CV", "n_obs": 2500, "n_events": 100, "prevalence": 0.04, "roc_auc": 0.72, "pr_auc": 0.09, "brier_score": 0.038, "log_loss": 0.16, "config_json": "{}"},
        {"split_type": "test", "model_name": "Model B7 (XGBoost)", "validation_design": "Holdout 2019-2024", "n_obs": 1647, "n_events": 66, "prevalence": 0.04, "roc_auc": 0.74, "pr_auc": 0.10, "brier_score": 0.037, "log_loss": 0.15, "config_json": "{}"},
    ])
    imp_df = pd.DataFrame([
        {"model_name": "Model_B7_XGBoost", "feature_name": "lagged_density", "importance_type": "shap_mean_abs", "importance_value": 0.276, "rank_order": 1},
        {"model_name": "Model_B7_XGBoost", "feature_name": "trade_openness_lag2", "importance_type": "shap_mean_abs", "importance_value": 0.334, "rank_order": 2},
    ])
    pg_repo.save_analytics_bundle(stage_name="ml_chronological_cv", model_family="ml", tables={"ml_cv_folds": cv_df, "ml_predictions": preds_df, "ml_model_metrics": metrics_df, "ml_feature_importance": imp_df})

    opt_df = pd.DataFrame([{"split_type": "test", "model_name": "Model B7 (XGBoost)", "criterion": "opt_f1", "threshold_value": 0.1592, "precision_val": 0.18, "recall_val": 0.32, "f1_val": 0.23, "f2_val": 0.27, "mcc_val": 0.19, "enterprise_cost": 120.0, "validation_n": 1647, "validation_events": 66, "source_oof_sha256": "a" * 64, "artifact_version": "v2", "is_frozen_verified": True}])
    stab_df = pd.DataFrame([{"model": "Model B7 (XGBoost)", "fold_id": "Fold_2014", "validation_year": 2014, "fold_observations_n": 500, "fold_entry_events_n": 20, "fold_prevalence": 0.04, "opt_f1_threshold": 0.15, "opt_f1_score": 0.22, "opt_f1_precision": 0.17, "opt_f1_recall": 0.30, "opt_f2_threshold": 0.07, "opt_f2_score": 0.25, "opt_f2_precision": 0.12, "opt_f2_recall": 0.50}])
    pg_repo.save_analytics_bundle(stage_name="threshold_optimization", model_family="threshold", tables={"threshold_optimization_results": opt_df, "threshold_fold_stability": stab_df})

    traj_df = pd.DataFrame([
        {"country": "DEU", "year": 2018, "mean_density": 0.50, "rd_intensity": 3.05, "active_products": 250, "mean_density_norm": 1.1, "rd_intensity_norm": 0.9, "active_products_norm": 1.2},
        {"country": "DEU", "year": 2024, "mean_density": 0.51, "rd_intensity": 3.07, "active_products": 255, "mean_density_norm": 1.2, "rd_intensity_norm": 1.0, "active_products_norm": 1.3},
        {"country": "MYS", "year": 2018, "mean_density": 0.18, "rd_intensity": 1.00, "active_products": 120, "mean_density_norm": -0.6, "rd_intensity_norm": -0.5, "active_products_norm": -0.4},
        {"country": "MYS", "year": 2024, "mean_density": 0.19, "rd_intensity": 1.01, "active_products": 125, "mean_density_norm": -0.5, "rd_intensity_norm": -0.4, "active_products_norm": -0.3},
    ])
    dist_df = pd.DataFrame([
        {"country_i": "DEU", "country_j": "DEU", "dtw_distance": 0.0, "window_size": 2},
        {"country_i": "DEU", "country_j": "MYS", "dtw_distance": 2.45, "window_size": 2},
        {"country_i": "MYS", "country_j": "DEU", "dtw_distance": 2.45, "window_size": 2},
        {"country_i": "MYS", "country_j": "MYS", "dtw_distance": 0.0, "window_size": 2},
    ])
    clus_df = pd.DataFrame([
        {"country": "DEU", "cluster_id": 2, "is_medoid": 1, "cophenetic_correlation": 0.87, "pam_loss": 12.3, "pam_medoids_json": '{"2": "DEU"}'},
        {"country": "MYS", "cluster_id": 1, "is_medoid": 1, "cophenetic_correlation": 0.87, "pam_loss": 12.3, "pam_medoids_json": '{"1": "MYS"}'},
        {"country": "USA", "cluster_id": 2, "is_medoid": 0, "cophenetic_correlation": 0.87, "pam_loss": 12.3, "pam_medoids_json": '{"2": "DEU"}'},
    ])
    pg_repo.save_analytics_bundle(stage_name="dtw_trajectory", model_family="dtw", tables={"dtw_trajectory_features": traj_df, "dtw_pairwise_distances": dist_df, "dtw_run_clusters": clus_df})
    return pg_sim, pg_repo

class TestPhase4LoadersAndCacheIsolation(unittest.TestCase):
    def setUp(self):
        load_cached_data.clear()
        load_cached_analytics_bundle.clear()
        load_cached_siting_advisor.clear()
        load_cached_policy_simulator.clear()

    def tearDown(self):
        load_cached_data.clear()
        load_cached_analytics_bundle.clear()
        load_cached_siting_advisor.clear()
        load_cached_policy_simulator.clear()

    def test_resolve_research_repository_preserves_backend_and_credentials(self):
        secret = "TopSecretPg#42"
        pg_data_repo = PostgreSQLDataRepository(host="db.internal", port=5433, database="eco", user="alice", password=secret, schema="research")
        with patch("src.storage.filesystem.FileSystemDataRepository.__init__", side_effect=AssertionError("Unexpected FS fallback")):
            pg_res_repo = resolve_research_repository(repository=pg_data_repo)
        self.assertIsInstance(pg_res_repo, PostgreSQLResearchRepository)
        self.assertEqual(pg_res_repo.host, "db.internal")
        self.assertEqual(pg_res_repo.port, 5433)
        self.assertEqual(pg_res_repo.database, "eco")
        self.assertEqual(pg_res_repo.schema, "research")

        identity_pg = get_repository_cache_identity(pg_res_repo)
        identity_data = get_repository_cache_identity(pg_data_repo)
        identity_fs = get_repository_cache_identity(FileSystemResearchRepository())
        identity_mem = get_repository_cache_identity(InMemoryResearchRepository())

        self.assertNotIn(secret, identity_pg)
        self.assertNotEqual(identity_pg, identity_data)
        self.assertNotEqual(identity_pg, identity_fs)
        self.assertNotEqual(identity_pg, identity_mem)
        self.assertIsInstance(resolve_research_repository(repository=FileSystemDataRepository()), FileSystemResearchRepository)
        self.assertIsInstance(resolve_research_repository(repository=InMemoryDataRepository()), InMemoryResearchRepository)

    def test_analytics_bundle_cache_isolation_and_error_propagation(self):
        secret = "NoLeakSecret!99"
        failing_pg = PostgreSQLResearchRepository(password=secret, connect_fn=lambda: (_ for _ in ()).throw(Exception(f"auth failed password={secret}")))
        with patch("src.storage.research_filesystem.FileSystemResearchRepository.get_analytics_table", side_effect=AssertionError("Silent FS fallback")):
            with patch("dashboard.data_loader._load_legacy_fs_analytics_table", side_effect=AssertionError("Silent legacy FS fallback")):
                with self.assertRaises(DataRepositoryConnectionError) as ctx:
                    load_cached_analytics_bundle(_research_repository=failing_pg)
            self.assertNotIn(secret, str(ctx.exception))

        pg_sim, pg_repo = _seed_full_analytics_pg()
        pg_bundle = load_cached_analytics_bundle(_research_repository=pg_repo)
        self.assertEqual(pg_bundle["backend"], "postgresql")
        self.assertIsNotNone(pg_bundle["tables"]["ppml_estimation_results"])
        self.assertGreater(pg_bundle["capability_summary"]["total_rows"], 0)
        self.assertGreater(pg_bundle["layer_b_summary"]["n_obs"], 0)

        fs_bundle = load_cached_analytics_bundle(_research_repository=FileSystemResearchRepository())
        self.assertEqual(fs_bundle["backend"], "filesystem")
        self.assertIsNot(pg_bundle["tables"]["ppml_estimation_results"], fs_bundle["tables"]["ppml_estimation_results"])
        self.assertEqual(len(fs_bundle["tables"]["ppml_estimation_results"]), 5)
        self.assertEqual(fs_bundle["capability_summary"]["n_countries"], 18)

class TestPhase4SimulatorsParityAndMissingValues(unittest.TestCase):
    def test_siting_advisor_pg_research_repo_year_and_sector_filtering(self):
        pg_sim, pg_repo = _seed_full_analytics_pg()
        advisor_2024 = HighTechSitingAdvisor(research_repository=pg_repo, year=2024)
        self.assertIn("Machinery", advisor_2024.get_available_sectors())
        self.assertEqual(advisor_2024.get_products_for_sector("Machinery"), ["8479"])

        res_pg = advisor_2024.evaluate_entry_opportunity("DEU", "8479")
        df_grav_all = pg_repo.get_layer_a_gravity_panel()
        df_prod_all = pg_repo.get_product_reference()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            df_grav_all.to_csv(p / "grav.csv", index=False)
            df_prod_all.to_csv(p / "prod.csv", index=False)
            pd.DataFrame({"sector": ["Machinery", "Computers and Electronics"], "Entry_Rate_Pct": [50.0, 0.0]}).to_csv(p / "sec.csv", index=False)
            pd.DataFrame({"Country": ["DEU", "MYS", "USA"], "Cluster_ID": [2, 1, 2], "Cluster_Archetype": ["Frontier Diversified Innovators", "Catching-Up / Medium-Tech Emerging Economies", "Frontier Diversified Innovators"]}).to_csv(p / "dtw.csv", index=False)
            fs_repo = FileSystemDataRepository(paths={"gravity_panel": p / "grav.csv", "product_mapping": p / "prod.csv", "sector_distribution": p / "sec.csv", "dtw_assignments": p / "dtw.csv"})
            res_fs = HighTechSitingAdvisor(repository=fs_repo, year=2024).evaluate_entry_opportunity("DEU", "8479")
            self.assertEqual(res_pg["capability_density"], res_fs["capability_density"])
            self.assertEqual(res_pg["calibrated_entry_probability"], res_fs["calibrated_entry_probability"])
            self.assertEqual(res_pg["strategic_tier"], res_fs["strategic_tier"])

        advisor_2018 = HighTechSitingAdvisor(research_repository=pg_repo, year=2018)
        res_2018 = advisor_2018.evaluate_entry_opportunity("MYS", "8542")
        self.assertEqual(res_2018["year"], 2018)

    def test_siting_advisor_missing_nan_stays_na_without_zero_imputation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            pd.DataFrame({
                "country": ["UTO"],
                "year": [2024],
                "product_code": ["8542"],
                "rd_expenditure_lag2": [np.nan],
                "gdp_current_usd_lag2": [1e12],
                "trade_openness_lag2": [50.0],
                "lagged_density": [np.nan],
            }).to_csv(p / "grav.csv", index=False)
            pd.DataFrame({"sector": ["Electronics"], "Entry_Rate_Pct": [4.0]}).to_csv(p / "sec.csv", index=False)
            pd.DataFrame({"Country": ["UTO"], "Cluster_ID": [1], "Cluster_Archetype": ["Emerging"]}).to_csv(p / "dtw.csv", index=False)
            pd.DataFrame({"hs4_code": ["8542"], "hs4_description": ["Circuits"], "sector": ["Electronics"]}).to_csv(p / "prod.csv", index=False)

            repo = FileSystemDataRepository(paths={"gravity_panel": p / "grav.csv", "sector_distribution": p / "sec.csv", "dtw_assignments": p / "dtw.csv", "product_mapping": p / "prod.csv"})
            advisor = HighTechSitingAdvisor(repository=repo, year=2024)
            res = advisor.evaluate_entry_opportunity("UTO", "8542")
            self.assertIsNone(res["calibrated_entry_probability"])
            self.assertIsNone(res["capability_density"])
            self.assertEqual(res["action_code"], "DATA_UNAVAILABLE")
            report_text = format_executive_report(res)
            self.assertIn("N/A", report_text)

    def test_policy_simulator_pg_parity_and_negative_positive_export_gains(self):
        pg_sim, pg_repo = _seed_full_analytics_pg()
        sim_pg = CounterfactualPolicySimulator(research_repository=pg_repo)
        self.assertEqual(sorted(sim_pg.get_available_countries()), ["DEU", "MYS", "USA"])

        res_pos = sim_pg.simulate_rd_shock("MYS", delta_rd_pct_gdp=0.50, strategy="broad_brush")
        self.assertGreater(res_pos["total_export_gain_m_usd"], 0.0)

        res_neg = sim_pg.simulate_rd_shock("DEU", delta_rd_pct_gdp=0.50, strategy="broad_brush", sector_filter="Machinery")
        self.assertLess(res_neg["total_export_gain_m_usd"], 0.0)

        sim_fs = CounterfactualPolicySimulator()
        res_fs_deu = sim_fs.simulate_rd_shock("DEU", delta_rd_pct_gdp=0.50, strategy="broad_brush")
        self.assertLess(res_fs_deu["total_export_gain_m_usd"], 0.0)

        df_comp = run_multi_strategy_comparison("DEU", delta_rd=0.50, research_repository=pg_repo, write_output=False)
        self.assertEqual(len(df_comp), 3)
        self.assertTrue((df_comp["Export_Gain_Million_USD"] < 0).any())

        bundle = load_cached_analytics_bundle(_research_repository=pg_repo)
        ctx = sim_pg.get_policy_context_summary(analytics_bundle=bundle)
        self.assertEqual(ctx["layer_b_n_obs"], 12)
        self.assertIn("ppml_spec3", ctx)
        self.assertTrue(ctx["frozen_sha256_present"])

    def test_policy_simulator_extracts_frozen_b7_thresholds_and_dropdown_options(self):
        frozen_payload = json.loads((Path("artifacts") / "threshold_selection.json").read_text(encoding="utf-8"))
        b7_frozen = frozen_payload["selected_thresholds"]["Model_B7_XGBoost"]
        expected_f1 = float(b7_frozen["frozen_threshold_f1"])
        expected_f2 = float(b7_frozen["frozen_threshold_f2"])
        f1_label = f"Frozen B7 F1 ({expected_f1 * 100:.2f}%)"
        f2_label = f"Frozen B7 F2 ({expected_f2 * 100:.2f}%)"

        pg_sim, pg_repo = _seed_full_analytics_pg()
        bundle = load_cached_analytics_bundle(_research_repository=pg_repo)
        sim_pg = CounterfactualPolicySimulator(research_repository=pg_repo)

        for ctx in (
            sim_pg.get_policy_context_summary(analytics_bundle=bundle),
            sim_pg.get_policy_context_summary(),
            CounterfactualPolicySimulator(repository=FileSystemDataRepository()).get_policy_context_summary(),
        ):
            opts = ctx["threshold_options"]
            self.assertEqual(list(opts.keys()), ["Baseline Entry Rate (4.93%)", f1_label, f2_label])
            self.assertAlmostEqual(opts["Baseline Entry Rate (4.93%)"], 0.0493, places=6)
            self.assertAlmostEqual(opts[f1_label], expected_f1, places=6)
            self.assertAlmostEqual(opts[f2_label], expected_f2, places=6)

        fallback_ctx = sim_pg.get_policy_context_summary(
            analytics_bundle={
                "frozen_threshold_artifact": {
                    "selected_thresholds": {
                        "Model B7 (XGBoost)": {"opt_f1_threshold": 0.1234, "opt_f2_threshold": float("nan")}
                    }
                }
            }
        )
        self.assertEqual(
            list(fallback_ctx["threshold_options"].keys()),
            ["Baseline Entry Rate (4.93%)", "Frozen B7 F1 (12.34%)"],
        )

        st_pol = _StreamlitStub(widget_overrides={"Economy": "DEU"})
        with patch("dashboard.views.policy_simulator.st", st_pol), patch("dashboard.components.st", st_pol):
            render_policy_simulator(repository=None, research_repository=pg_repo, analytics_bundle=bundle)
        thresh_calls = [opts for label, opts in st_pol.selectbox_calls if label == "Operating entry threshold"]
        self.assertEqual(len(thresh_calls), 1)
        self.assertEqual(thresh_calls[0], ["Baseline Entry Rate (4.93%)", f1_label, f2_label])

class TestPhase4DashboardViewsAndAppIntegration(unittest.TestCase):
    def setUp(self):
        load_cached_data.clear()
        load_cached_analytics_bundle.clear()
        load_cached_siting_advisor.clear()
        load_cached_policy_simulator.clear()

    def tearDown(self):
        load_cached_data.clear()
        load_cached_analytics_bundle.clear()
        load_cached_siting_advisor.clear()
        load_cached_policy_simulator.clear()

    def test_all_five_views_render_cleanly_on_pg_research_repo(self):
        pg_sim, pg_repo = _seed_full_analytics_pg()
        bundle = load_cached_analytics_bundle(_research_repository=pg_repo)
        tables = bundle["tables"]

        st_over = _StreamlitStub()
        with patch("dashboard.views.overview.st", st_over), patch("dashboard.components.st", st_over):
            render_overview(analytics_bundle=bundle, research_repository=pg_repo)
        self.assertGreaterEqual(len(st_over.charts), 3)
        self.assertGreaterEqual(sum("<table" in m for m in st_over.markdown_calls), 3)
        self.assertEqual(len(st_over.errors), 0)

        st_siting = _StreamlitStub(widget_overrides={"Panel year": 2024, "Target economy": "DEU"})
        with patch("dashboard.views.siting.st", st_siting), patch("dashboard.components.st", st_siting):
            render_enterprise_siting(repository=None, research_repository=pg_repo)
        self.assertEqual(len(st_siting.errors), 0)
        self.assertFalse(st_siting.stopped)
        self.assertEqual(len(st_siting.metrics), 4)
        self.assertEqual(len(st_siting.charts), 1)

        st_pol = _StreamlitStub(widget_overrides={"Economy": "DEU"})
        with patch("dashboard.views.policy_simulator.st", st_pol), patch("dashboard.components.st", st_pol):
            render_policy_simulator(repository=None, research_repository=pg_repo, analytics_bundle=bundle)
        self.assertEqual(len(st_pol.errors), 0)
        self.assertGreaterEqual(len(st_pol.charts), 2)
        self.assertGreaterEqual(sum("<table" in m for m in st_pol.markdown_calls), 1)
        fin_fig = st_pol.charts[1]
        y_vals = [float(y) for tr in fin_fig.data for y in tr.y]
        self.assertTrue(any(v < 0 for v in y_vals))
        self.assertTrue(any(v > 0 for v in y_vals))

        df_preds = tables["ml_predictions"]
        df_eval = pd.DataFrame([{"Model": "Model B7 (XGBoost)", "Test_ROC_AUC": 0.74, "Test_PR_AUC": 0.10, "Frozen_F1_Threshold": 0.1592, "Test_Precision_at_F1": 0.18, "Test_Recall_at_F1": 0.32, "Test_F1_Score": 0.23, "Test_TP_at_F1": 1, "Test_FP_at_F1": 0, "Frozen_F2_Threshold": 0.0724, "Test_Precision_at_F2": 0.12, "Test_Recall_at_F2": 0.50, "Test_F2_Score": 0.25, "Test_TP_at_F2": 1, "Test_FP_at_F2": 0}])
        df_audit = pd.DataFrame([{"Model": "Model B7", "Evaluation_Type": "Frozen"}])
        st_da = _StreamlitStub()
        with patch("dashboard.views.decision_analytics.st", st_da), patch("dashboard.components.st", st_da):
            render_decision_analytics(df_preds, df_eval, df_audit, bundle["frozen_threshold_artifact"], analytics_bundle=bundle)
        self.assertGreaterEqual(len(st_da.charts), 4)
        self.assertGreaterEqual(sum("<table" in m for m in st_da.markdown_calls), 4)
        self.assertEqual(len(st_da.errors), 0)

        dist_wide = tables["dtw_pairwise_distances"].pivot(index="country_i", columns="country_j", values="dtw_distance")
        dtw_assign = pd.DataFrame([{"Country": "DEU", "Cluster_ID": 2, "Cluster_Archetype": "Frontier", "Mean_Density_2024": 0.51, "RD_Expenditure_2024": 3.07, "Active_HighTech_Products_2024": 255}])
        st_traj = _StreamlitStub()
        with patch("dashboard.views.trajectories.st", st_traj), patch("dashboard.components.st", st_traj):
            render_trajectories(dist_wide, dtw_assign, analytics_bundle=bundle)
        self.assertGreaterEqual(len(st_traj.charts), 2)
        self.assertGreaterEqual(sum("<table" in m for m in st_traj.markdown_calls), 3)
        self.assertEqual(len(st_traj.errors), 0)

    def test_app_cli_backend_parsing_and_error_handling_without_fs_fallback(self):
        self.assertEqual(dashboard_app.parse_cli_backend(["--backend", "postgresql"]), "postgresql")
        self.assertEqual(dashboard_app.parse_cli_backend(["--backend", "filesystem", "--server.port", "8501"]), "filesystem")
        self.assertIsNone(dashboard_app.parse_cli_backend([]))

        pg_data_repo = PostgreSQLDataRepository(password="s3cr3t", connect_fn=lambda: (_ for _ in ()).throw(Exception("conn refused")))
        st_err = _StreamlitStub()
        with patch.object(dashboard_app, "st", st_err):
            with patch("src.storage.filesystem.FileSystemDataRepository.__init__", side_effect=AssertionError("Silent FS fallback")):
                out = dashboard_app.load_dashboard_analytics(pg_data_repo)
        self.assertIsNone(out)
        self.assertTrue(st_err.stopped)
        self.assertEqual(len(st_err.errors), 1)
        self.assertNotIn("s3cr3t", st_err.errors[0])

    def test_siting_view_displays_na_when_fs_year_has_missing_macro(self):
        pg_sim, pg_repo = _seed_full_analytics_pg()
        pg_sim.db.execute("UPDATE research__layer_a_gravity_panel SET rd_expenditure_lag2 = NULL, lagged_density = NULL WHERE country = 'USA' AND year = 2024;")
        pg_sim.db.commit()
        load_cached_siting_advisor.clear()
        st_na = _StreamlitStub(widget_overrides={"Panel year": 2024, "Target economy": "USA"})
        with patch("dashboard.views.siting.st", st_na), patch("dashboard.components.st", st_na):
            render_enterprise_siting(repository=None, research_repository=pg_repo)
        self.assertTrue(any(val == "N/A" for _, val in st_na.metrics))

    def test_all_five_views_render_cleanly_on_filesystem_baseline(self):
        fs_repo = FileSystemDataRepository()
        _, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json = load_cached_data(_repository=fs_repo)
        fs_bundle = load_cached_analytics_bundle(_repository=fs_repo)

        st_fs = _StreamlitStub(widget_overrides={"Panel year": 2024, "Target economy": "DEU", "Economy": "DEU"})
        with patch("dashboard.views.overview.st", st_fs), patch("dashboard.views.siting.st", st_fs), patch("dashboard.views.policy_simulator.st", st_fs), patch("dashboard.views.decision_analytics.st", st_fs), patch("dashboard.views.trajectories.st", st_fs), patch("dashboard.components.st", st_fs):
            dashboard_app.dispatch_view("Overview", fs_repo, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json, analytics_bundle=fs_bundle)
            dashboard_app.dispatch_view("Enterprise Siting", fs_repo, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json)
            dashboard_app.dispatch_view("R&D Policy Simulator", fs_repo, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json, analytics_bundle=fs_bundle)
            dashboard_app.dispatch_view("Decision Analytics", fs_repo, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json, analytics_bundle=fs_bundle)
            dashboard_app.dispatch_view("Innovation Trajectories", fs_repo, df_dist, df_dtw, df_preds, df_eval, df_audit, frozen_json, analytics_bundle=fs_bundle)

        self.assertEqual(len(st_fs.errors), 0)
        self.assertGreaterEqual(len(st_fs.charts), 9)
        self.assertGreaterEqual(sum("<table" in m for m in st_fs.markdown_calls), 6)

    def test_plotly_titles_width_stretch_and_no_deprecated_container_width(self):
        untitled = style_figure(px.bar(pd.DataFrame({"x": ["A", "B"], "y": [1, 2]}), x="x", y="y"), 360)
        self.assertEqual(untitled.layout.title.text, "")
        self.assertNotEqual(str(untitled.layout.title.text).lower(), "undefined")
        self.assertLessEqual(untitled.layout.margin.t, 30)

        titled = style_figure(px.bar(pd.DataFrame({"x": ["A", "B"], "y": [1, 2]}), x="x", y="y", title="Explicit Title"), 360)
        self.assertEqual(titled.layout.title.text, "Explicit Title")
        self.assertEqual(titled.layout.margin.t, 65)

        pg_sim, pg_repo = _seed_full_analytics_pg()
        bundle = load_cached_analytics_bundle(_research_repository=pg_repo)
        tables = bundle["tables"]
        st_all = _StreamlitStub(widget_overrides={"Panel year": 2024, "Target economy": "DEU", "Economy": "DEU"})
        df_preds = tables["ml_predictions"]
        df_eval = pd.DataFrame([{"Model": "Model B7 (XGBoost)", "Test_ROC_AUC": 0.74, "Test_PR_AUC": 0.10, "Frozen_F1_Threshold": 0.1592, "Test_Precision_at_F1": 0.18, "Test_Recall_at_F1": 0.32, "Test_F1_Score": 0.23, "Test_TP_at_F1": 1, "Test_FP_at_F1": 0, "Frozen_F2_Threshold": 0.0724, "Test_Precision_at_F2": 0.12, "Test_Recall_at_F2": 0.50, "Test_F2_Score": 0.25, "Test_TP_at_F2": 1, "Test_FP_at_F2": 0}])
        df_audit = pd.DataFrame([{"Model": "Model B7", "Evaluation_Type": "Frozen"}])
        dist_wide = tables["dtw_pairwise_distances"].pivot(index="country_i", columns="country_j", values="dtw_distance")
        dtw_assign = pd.DataFrame([{"Country": "DEU", "Cluster_ID": 2, "Cluster_Archetype": "Frontier", "Mean_Density_2024": 0.51, "RD_Expenditure_2024": 3.07, "Active_HighTech_Products_2024": 255}])

        with patch("dashboard.views.overview.st", st_all), patch("dashboard.views.siting.st", st_all), patch("dashboard.views.policy_simulator.st", st_all), patch("dashboard.views.decision_analytics.st", st_all), patch("dashboard.views.trajectories.st", st_all), patch("dashboard.components.st", st_all):
            render_overview(analytics_bundle=bundle, research_repository=pg_repo)
            render_enterprise_siting(repository=None, research_repository=pg_repo)
            render_policy_simulator(repository=None, research_repository=pg_repo, analytics_bundle=bundle)
            render_decision_analytics(df_preds, df_eval, df_audit, bundle["frozen_threshold_artifact"], analytics_bundle=bundle)
            render_trajectories(dist_wide, dtw_assign, analytics_bundle=bundle)

        self.assertGreaterEqual(len(st_all.charts), 10)
        for fig, kwargs in zip(st_all.charts, st_all.chart_kwargs):
            title_txt = getattr(getattr(fig.layout, "title", None), "text", "")
            self.assertIsNotNone(title_txt)
            self.assertNotEqual(str(title_txt).strip().lower(), "undefined")
            self.assertEqual(kwargs.get("width"), "stretch")
            self.assertNotIn("use_container_width", kwargs)

        for py_file in Path("dashboard").rglob("*.py"):
            self.assertNotIn("use_container_width", py_file.read_text(encoding="utf-8"))

    def test_presentation_tables_hide_internal_columns_and_preserve_bundle_data(self):
        pg_sim, pg_repo = _seed_full_analytics_pg()
        bundle = load_cached_analytics_bundle(_research_repository=pg_repo)
        sec_df = bundle["layer_b_summary"]["sector_summary"]
        self.assertIn("dens_sum", sec_df.columns)
        self.assertIn("dens_n", sec_df.columns)

        st_over = _StreamlitStub()
        with patch("dashboard.views.overview.st", st_over), patch("dashboard.components.st", st_over):
            render_overview(analytics_bundle=bundle, research_repository=pg_repo)
        over_tables = [m for m in st_over.markdown_calls if "<table" in m]
        self.assertGreaterEqual(len(over_tables), 3)
        for html_tbl in over_tables:
            self.assertNotIn("dens_sum", html_tbl)
            self.assertNotIn("dens_n", html_tbl)
        self.assertIn("dens_sum", bundle["layer_b_summary"]["sector_summary"].columns)
        self.assertIn("dens_n", bundle["layer_b_summary"]["sector_summary"].columns)

        tables = bundle["tables"]
        st_da = _StreamlitStub()
        with patch("dashboard.views.decision_analytics.st", st_da), patch("dashboard.components.st", st_da):
            render_decision_analytics(tables["ml_predictions"], None, None, bundle["frozen_threshold_artifact"], analytics_bundle=bundle)
        da_tables = [m for m in st_da.markdown_calls if "<table" in m]
        self.assertGreaterEqual(len(da_tables), 1)
        for html_tbl in da_tables:
            self.assertNotIn("config_json", html_tbl)
        self.assertIn("config_json", bundle["tables"]["ml_model_metrics"].columns)

    def test_styles_enforce_table_header_and_expander_contrast_in_light_and_dark_themes(self):
        css = get_custom_css()
        self.assertIn("background: transparent !important;", css)
        self.assertIn("table.research-table thead th", css)
        self.assertIn("background: #EAEFE9 !important;", css)
        self.assertIn("color: #1E2A24 !important;", css)
        self.assertIn("[data-testid=\"stExpander\"] details[open] > summary", css)
        self.assertIn("background: #F4F6F3 !important;", css)
        self.assertIn("fill: #1E2A24 !important;", css)
        self.assertIn("@media (prefers-color-scheme: dark)", css)

    def test_slider_semantics_and_policy_threshold_switching_preserved(self):
        pg_sim, pg_repo = _seed_full_analytics_pg()
        bundle = load_cached_analytics_bundle(_research_repository=pg_repo)
        df_preds = bundle["tables"]["ml_predictions"]
        b7_frozen = bundle["frozen_threshold_artifact"]["selected_thresholds"]["Model_B7_XGBoost"]
        f1_label = f"Frozen B7 F1 ({float(b7_frozen['frozen_threshold_f1']) * 100:.2f}%)"
        f2_label = f"Frozen B7 F2 ({float(b7_frozen['frozen_threshold_f2']) * 100:.2f}%)"

        st_b6 = _StreamlitStub()
        with patch("dashboard.views.decision_analytics.st", st_b6), patch("dashboard.components.st", st_b6):
            render_decision_analytics(df_preds, None, None, bundle["frozen_threshold_artifact"], analytics_bundle=bundle)
        thresh_b6 = next(s for s in st_b6.slider_calls if s["label"] == "Operating threshold")
        self.assertEqual((thresh_b6["min_value"], thresh_b6["max_value"], thresh_b6["step"], thresh_b6["value"]), (0.01, 0.35, 0.005, 0.1213))

        st_b7 = _StreamlitStub(widget_overrides={"Model": "XGBoost model (B7)"})
        with patch("dashboard.views.decision_analytics.st", st_b7), patch("dashboard.components.st", st_b7):
            render_decision_analytics(df_preds, None, None, bundle["frozen_threshold_artifact"], analytics_bundle=bundle)
        thresh_b7 = next(s for s in st_b7.slider_calls if s["label"] == "Operating threshold")
        self.assertEqual((thresh_b7["min_value"], thresh_b7["max_value"], thresh_b7["step"], thresh_b7["value"]), (0.01, 0.35, 0.005, 0.1330))

        for label, expected_pct in ((f1_label, f"{float(b7_frozen['frozen_threshold_f1']) * 100:.2f}%"), (f2_label, f"{float(b7_frozen['frozen_threshold_f2']) * 100:.2f}%")):
            st_pol = _StreamlitStub(widget_overrides={"Economy": "MYS", "Operating entry threshold": label})
            with patch("dashboard.views.policy_simulator.st", st_pol), patch("dashboard.components.st", st_pol):
                render_policy_simulator(repository=None, research_repository=pg_repo, analytics_bundle=bundle)
            shock_s = next(s for s in st_pol.slider_calls if "R&D expenditure" in s["label"])
            self.assertEqual((shock_s["min_value"], shock_s["max_value"], shock_s["step"], shock_s["value"]), (0.10, 2.00, 0.10, 0.50))
            insights = [m for m in st_pol.markdown_calls if 'class="insight"' in m]
            self.assertTrue(any(expected_pct in msg for msg in insights))

if __name__ == "__main__":
    unittest.main()
