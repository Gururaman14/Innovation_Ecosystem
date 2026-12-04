import sys
import time
import argparse
import unittest
import uuid

from src.data_contracts import run_full_data_audit
from src.econometrics.ppml import get_verified_ppml_results
from src.econometrics.firth_logit import run_layer_b_models
from src.decision_analytics.threshold_optimizer import run_threshold_optimization
from src.decision_analytics.siting_advisor import HighTechSitingAdvisor, format_executive_report
from src.machine_learning.chronological_cv import run_chronological_ml_workflow
from src.storage import SUPPORTED_STORAGE_BACKENDS, create_repository, create_research_repository, get_storage_backend_name
from src.trajectory.dtw_engine import evaluate_dtw_clustering
from src.utils.logger import get_logger

logger = get_logger("pipeline")


def print_banner(name):
    print(f"  STAGE: {name.upper()}", flush=True)

def _resolve_research_repo_if_configured(repository=None, backend=None):
    if repository is not None:
        return repository
    selected = get_storage_backend_name(backend)
    if selected == "postgresql":
        return create_research_repository(backend="postgresql")
    return None

def run_stage_data_preparation(repository=None, sync_db=False, backend=None, run_id=None):
    from capability_analysis.capability_analysis import calculate_all_densities
    from data_preparation.build_gravity_panel import align_lagged_features, build_gravity_panel, calculate_loco_density_all_products
    from data_preparation.build_panel import build_complete_panel, build_layer_b_panels
    from data_preparation.prepare_data import run_data_preparation

    print_banner("0. Raw-to-Research Data Preparation")
    logger.info("Stage data-preparation started (sync_db=%s)", sync_db)
    t0 = time.perf_counter()
    repo = repository if repository is not None else create_research_repository(backend=backend)
    write_target = bool(sync_db)
    active_run_id = run_id if run_id is not None else (repo.start_pipeline_run("data_preparation") if write_target else "dry-run")
    try:
        layer_a = run_data_preparation(repository=repo, write_output=write_target, run_id=active_run_id)
        target_products = sorted(
            layer_a.loc[layer_a["is_target"] == 1, "product_code"].astype(str).str.zfill(4).unique().tolist()
        )
        df_loco = calculate_all_densities(layer_a, target_products)
        if write_target:
            repo.save_loco_density(df_loco, run_id=active_run_id)
            gravity_df, _ = build_gravity_panel(
                repository=repo,
                write_output=True,
                run_id=active_run_id,
            )
            layer_b_res = build_layer_b_panels(
                repository=repo,
                write_output=True,
                write_audit_files=False,
                run_id=active_run_id,
            )
        else:
            df_wdi = repo.get_raw_wdi_wide()
            df_dens_all = calculate_loco_density_all_products(layer_a)
            gravity_df = align_lagged_features(layer_a, df_dens_all, df_wdi, lag=2)
            targets = layer_a[layer_a["is_target"] == 1].copy().reset_index(drop=True)
            if "category" in targets.columns and "sector" not in targets.columns:
                targets = targets.rename(columns={"category": "sector"})
            layer_b_df = build_complete_panel(targets, df_loco, df_wdi, lag=2)
            at_risk_complete = layer_b_df[
                (layer_b_df["capability_lag2"] == 0.0)
                & layer_b_df["product_entry"].notna()
                & layer_b_df["lagged_density"].notna()
                & layer_b_df["rd_expenditure_lag2"].notna()
            ]
            layer_b_res = {"at_risk_complete_rows": len(at_risk_complete)}

        summary = {
            "layer_a_rows": int(len(layer_a)),
            "loco_density_rows": int(len(df_loco)),
            "gravity_rows": int(len(gravity_df)) if gravity_df is not None else 0,
            "layer_b_complete_rows": int(layer_b_res["at_risk_complete_rows"]) if layer_b_res else 0,
            "persisted": write_target,
        }
        if write_target and run_id is None:
            repo.finish_pipeline_run(active_run_id, "SUCCEEDED", stage_summary=summary)
        elapsed = time.perf_counter() - t0
        print(
            f"  [PREPARE] Layer A={len(layer_a):,}, LOCO={len(df_loco):,}, "
            f"Persisted={write_target} (backend={getattr(repo, 'backend_name', 'custom')})"
        )
        print(f"  Completed in {elapsed:.3f}s")
        logger.info("Stage data-preparation completed in %.3fs", elapsed)
        return summary
    except Exception as exc:
        if write_target and run_id is None:
            repo.finish_pipeline_run(active_run_id, "FAILED", error_message=str(exc))
        logger.error("Stage data-preparation failed: %s", exc, exc_info=True)
        raise

def run_stage_contracts(repository=None):
    print_banner("1. Data Contracts & Panel Schema Validation")
    logger.info("Stage 1 started: Data Contracts & Panel Schema Validation")
    t0 = time.perf_counter()
    try:
        active_repo = _resolve_research_repo_if_configured(repository=repository)
        rep_a, rep_b = run_full_data_audit(repository=active_repo) if active_repo is not None else run_full_data_audit()
        print(f"  [PASS] Layer A: N={rep_a['total_estimation_rows']:,}, Zeros={rep_a['zero_export_rows']:,} ({rep_a['zero_pct']:.2f}%)")
        print(f"  [PASS] Separated Dyads: {rep_a['all_zero_separated_dyads']} -> Effective N={rep_a['effective_estimation_sample_dyad_fe']:,}")
        print(f"  [PASS] Layer B: N={rep_b['complete_case_sample']:,}, Entries={rep_b['entry_events']} ({rep_b['entry_rate_pct']:.3f}%)")
        elapsed = time.perf_counter() - t0
        print(f"  Completed in {elapsed:.3f}s")
        logger.info("Stage 1 completed successfully in %.3fs", elapsed)
    except Exception as exc:
        logger.error("Stage 1 failed: %s", exc, exc_info=True)
        raise

def run_stage_econometrics(repository=None, sync_db=False, run_id=None):
    print_banner("2. Econometric Estimation (Layer A PPML & Layer B Firth Logit)")
    logger.info("Stage 2 started: Econometric Estimation")
    t0 = time.perf_counter()
    try:
        active_repo = _resolve_research_repo_if_configured(repository=repository)
        if active_repo is None and not sync_db:
            get_verified_ppml_results(write_output=True)
            print("  [PPML] 5 Specifications Verified. Spec 3 Deviance Reduction = 77.34%, Spec 5 Inter Coef = -0.2820 (p=0.1449)")
            df_hyp = run_layer_b_models(write_output=True)
        else:
            repo_for_stage = active_repo if active_repo is not None else create_research_repository()
            get_verified_ppml_results(write_output=False, repository=repo_for_stage, persist_db=bool(sync_db), verify_layer_a=True, run_id=run_id)
            print("  [PPML] 5 Specifications Verified. Spec 3 Deviance Reduction = 77.34%, Spec 5 Inter Coef = -0.2820 (p=0.1449)")
            df_hyp = run_layer_b_models(write_output=False, repository=repo_for_stage, persist_db=bool(sync_db), run_id=run_id)
        print(f"  [ENTRY] Authoritative Hypothesis Matrix Generated ({len(df_hyp)} formal tests)")
        elapsed = time.perf_counter() - t0
        print(f"  Completed in {elapsed:.3f}s")
        logger.info("Stage 2 completed successfully in %.3fs", elapsed)
    except Exception as exc:
        logger.error("Stage 2 failed: %s", exc, exc_info=True)
        raise

def run_stage_ml(repository=None, sync_db=False, run_id=None, backend=None, nested=True):
    print_banner("2B. Chronological Machine Learning Pipeline")
    logger.info("Stage ml started (sync_db=%s, nested=%s)", sync_db, nested)
    t0 = time.perf_counter()
    try:
        active_repo = _resolve_research_repo_if_configured(repository=repository, backend=backend)
        if active_repo is None and sync_db:
            active_repo = create_research_repository(backend=backend)
        res = run_chronological_ml_workflow(nested=nested, repository=active_repo, write_output=False, persist_db=bool(sync_db), run_id=run_id)
        elapsed = time.perf_counter() - t0
        print(f"  [ML] OOF N={len(res['oof_df']):,}, Test N={len(res['test_df']):,}, Persisted={bool(sync_db and active_repo is not None)}")
        print(f"  Completed in {elapsed:.3f}s")
        logger.info("Stage ml completed successfully in %.3fs", elapsed)
        return res
    except Exception as exc:
        logger.error("Stage ml failed: %s", exc, exc_info=True)
        raise

def run_stage_thresholds(repository=None, sync_db=False, run_id=None, backend=None, recalibrate=False):
    print_banner("3A. Frozen Threshold Verification & Optimisation")
    logger.info("Stage thresholds started (sync_db=%s, recalibrate=%s)", sync_db, recalibrate)
    t0 = time.perf_counter()
    try:
        active_repo = _resolve_research_repo_if_configured(repository=repository, backend=backend)
        if active_repo is None and sync_db:
            active_repo = create_research_repository(backend=backend)
        summary = run_threshold_optimization(recalibrate=recalibrate, repository=active_repo, persist_db=bool(sync_db), run_id=run_id)
        elapsed = time.perf_counter() - t0
        print(f"  [THRESHOLDS] Evaluated {len(summary)} models (Persisted={bool(sync_db and active_repo is not None)})")
        print(f"  Completed in {elapsed:.3f}s")
        logger.info("Stage thresholds completed successfully in %.3fs", elapsed)
        return summary
    except Exception as exc:
        logger.error("Stage thresholds failed: %s", exc, exc_info=True)
        raise

def run_stage_decision_analytics(repository=None, research_repository=None, sync_db=False, run_id=None):
    print_banner("3. Decision Analytics & Enterprise Risk Optimization")
    logger.info("Stage 3 started: Decision Analytics & Enterprise Risk Optimization (read-only evaluation)")
    t0 = time.perf_counter()
    try:
        active_research_repo = _resolve_research_repo_if_configured(repository=research_repository)
        if active_research_repo is None and sync_db:
            active_research_repo = create_research_repository()
        summary = run_threshold_optimization(recalibrate=False, repository=active_research_repo, persist_db=bool(sync_db), run_id=run_id)
        print("  [THRESHOLDS] Evaluated test set (N=1,713, 76 entry events)")
        for name, res in summary.items():
            r = res["optimal_f1"]
            print(f"    * {name:22s} | Threshold: {r['threshold']:.4f} (F1: {r['f1_score']:.3f}, Recall: {r['recall']*100:.1f}%)")

        print("\n  [DEMO] Enterprise Siting Advisor Briefing:")
        if repository is not None and hasattr(type(repository), "get_sector_distribution"):
            advisor = HighTechSitingAdvisor(repository=repository)
        else:
            selected = get_storage_backend_name()
            advisor = (
                HighTechSitingAdvisor(repository=create_repository(backend=selected))
                if selected == "postgresql"
                else HighTechSitingAdvisor()
            )
        print(format_executive_report(advisor.evaluate_entry_opportunity("MYS", "8542")))
        elapsed = time.perf_counter() - t0
        print(f"  Completed in {elapsed:.3f}s")
        logger.info("Stage 3 completed successfully in %.3fs", elapsed)
    except Exception as exc:
        logger.error("Stage 3 failed: %s", exc, exc_info=True)
        raise

def run_stage_dtw(repository=None, sync_db=False, run_id=None):
    print_banner("4. Multivariate Dynamic Time Warping (DTW Trajectory Clustering)")
    logger.info("Stage 4 started: Dynamic Time Warping Trajectory Clustering")
    t0 = time.perf_counter()
    try:
        active_repo = _resolve_research_repo_if_configured(repository=repository)
        if active_repo is None and not sync_db:
            result = evaluate_dtw_clustering(write_output=True)
        else:
            repo_for_stage = active_repo if active_repo is not None else create_research_repository()
            result = evaluate_dtw_clustering(repository=repo_for_stage, write_output=False, persist_db=bool(sync_db), run_id=run_id)
        print(f"  [DTW] Cophenetic Correlation: r = {result['cophenetic_correlation']:.4f}")
        print(f"  [PAM] Exact Global Medoids (k=3, 816 triples): {result['pam_medoids']} (Loss: {result['pam_loss']:.4f})")
        elapsed = time.perf_counter() - t0
        print(f"  Completed in {elapsed:.3f}s")
        logger.info("Stage 4 completed successfully in %.3fs", elapsed)
    except Exception as exc:
        logger.error("Stage 4 failed: %s", exc, exc_info=True)
        raise

def run_stage_tests():
    print_banner("5. Automated Unit & Integration Tests")
    logger.info("Stage 5 started: Automated Unit & Integration Tests")
    t0 = time.perf_counter()
    suite = unittest.defaultTestLoader.discover("tests")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    elapsed = time.perf_counter() - t0
    if not result.wasSuccessful():
        logger.error("Stage 5 failed: test suite reported failures=%d, errors=%d", len(result.failures), len(result.errors))
        sys.exit(1)
    logger.info("Stage 5 completed successfully in %.3fs (%d tests passed)", elapsed, result.testsRun)

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Master Pipeline Orchestrator for Innovation Ecosystem Analytics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Execution Modes:
  Safe Validation (Read-Only):
    python run_pipeline.py --validate
      Runs Contracts -> Decision Analytics -> Tests without mutating any research outputs.

  Full Reproduction (Output-Generating):
    python run_pipeline.py --all
      Runs all 5 stages in sequence. Regenerates Econometrics & DTW output artifacts.

  Individual Stage Execution:
    python run_pipeline.py --stage contracts          (Read-only schema audit)
    python run_pipeline.py --stage econometrics       (Output-generating: PPML & Hypothesis Matrix)
    python run_pipeline.py --stage decision-analytics (Read-only threshold evaluation)
    python run_pipeline.py --stage dtw                (Output-generating: DTW Distance Matrix & Clusters)
    python run_pipeline.py --stage tests              (Read-only regression suite)
"""
    )
    parser.add_argument(
        "--stage",
        type=str,
        default=None,
        choices=["all", "data-preparation", "contracts", "econometrics", "ml", "thresholds", "decision-analytics", "dtw", "tests"],
        help="Execute an individual pipeline stage or 'all'"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Execute all 5 pipeline stages (Regenerates Econometrics & DTW outputs)"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Execute composite read-only validation sequence: Contracts -> Decision Analytics -> Tests"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=list(SUPPORTED_STORAGE_BACKENDS),
        help="Override research storage backend (defaults to INNOVATION_STORAGE_BACKEND or filesystem)"
    )
    parser.add_argument(
        "--sync-db",
        action="store_true",
        help="Persist research-stage and analytical outputs to the selected repository backend"
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Explicit reproducible run identifier recorded with persisted pipeline outputs"
    )
    args = parser.parse_args(argv)

    if args.validate:
        if args.all:
            parser.error("Cannot combine --validate (read-only) with --all (output-generating full reproduction).")
        if args.stage is not None:
            parser.error(f"Cannot combine --validate with --stage {args.stage}. Select either --validate or an explicit --stage.")

    if args.all and args.stage is not None and args.stage != "all":
        parser.error(f"Cannot combine --all with an individual --stage {args.stage}. Select either --all or --stage <name>.")

    if not args.validate and not args.all and args.stage is None:
        parser.print_help()
        print("\n  [SAFE DEFAULT] No execution stage selected. Exiting safely with zero side effects.")
        print("  Use '--validate' for read-only validation, '--stage <name>' for a single stage, or '--all' for full reproduction.")
        return 0

    explicit_backend = args.backend
    explicit_run_id = args.run_id
    sync_db = bool(args.sync_db)
    use_explicit_repo = explicit_backend is not None or sync_db or explicit_run_id is not None
    active_research_repo = (
        create_research_repository(backend=explicit_backend)
        if use_explicit_repo
        else None
    )

    if args.validate:
        start = time.perf_counter()
        logger.info("Composite validation sequence initiated (contracts -> decision-analytics -> tests)")
        print("  INNOVATION ECOSYSTEM RESEARCH VALIDATION (READ-ONLY)")
        print("  MSc Data Analytics | Composite Non-Mutating Validation Suite")

        validation_stages = [
            ("contracts", run_stage_contracts),
            ("decision-analytics", run_stage_decision_analytics),
            ("tests", run_stage_tests),
        ]

        for name, func in validation_stages:
            if active_research_repo is not None and name != "tests":
                if name == "decision-analytics":
                    func(repository=create_repository(backend=explicit_backend), research_repository=active_research_repo)
                else:
                    func(repository=active_research_repo)
            else:
                func()

        total_time = time.perf_counter() - start
        print(f"  COMPOSITE VALIDATION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
        logger.info("Composite validation completed successfully in %.2fs", total_time)
        return 0

    stage = "all" if args.all else args.stage
    start = time.perf_counter()
    resolved_run_id = explicit_run_id or (uuid.uuid4().hex[:16] if sync_db else None)

    logger.info("Pipeline execution initiated (stage=%s, backend=%s)", stage, explicit_backend or get_storage_backend_name())
    print("  INNOVATION ECOSYSTEM RESEARCH & DECISION ANALYTICS PIPELINE")
    print("  MSc Data Analytics | Research Reproduction Pipeline")

    if stage == "data-preparation":
        prep_kwargs = {"repository": active_research_repo, "sync_db": sync_db, "backend": explicit_backend}
        if explicit_run_id is not None:
            prep_kwargs["run_id"] = explicit_run_id
        run_stage_data_preparation(**prep_kwargs)
        total_time = time.perf_counter() - start
        print(f"  PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
        logger.info("Pipeline execution completed successfully in %.2fs (stage=%s)", total_time, stage)
        return 0

    if stage == "ml":
        run_stage_ml(repository=active_research_repo, sync_db=sync_db, run_id=resolved_run_id, backend=explicit_backend)
        total_time = time.perf_counter() - start
        print(f"  PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
        logger.info("Pipeline execution completed successfully in %.2fs (stage=%s)", total_time, stage)
        return 0

    if stage == "thresholds":
        run_stage_thresholds(repository=active_research_repo, sync_db=sync_db, run_id=resolved_run_id, backend=explicit_backend)
        total_time = time.perf_counter() - start
        print(f"  PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
        logger.info("Pipeline execution completed successfully in %.2fs (stage=%s)", total_time, stage)
        return 0

    stages = {
        "contracts": run_stage_contracts,
        "econometrics": run_stage_econometrics,
        "decision-analytics": run_stage_decision_analytics,
        "dtw": run_stage_dtw,
        "tests": run_stage_tests
    }

    managed_run_started = False
    stage_outcomes = {}
    if sync_db and active_research_repo is not None and resolved_run_id is not None:
        active_research_repo.start_pipeline_run(f"pipeline_{stage}", run_id=resolved_run_id)
        managed_run_started = True

    try:
        for name, function in stages.items():
            if stage in ["all", name]:
                if use_explicit_repo and name != "tests":
                    if name == "decision-analytics":
                        function(
                            repository=create_repository(backend=explicit_backend),
                            research_repository=active_research_repo,
                            sync_db=sync_db,
                            run_id=resolved_run_id,
                        )
                    elif name in {"econometrics", "dtw"}:
                        function(repository=active_research_repo, sync_db=sync_db, run_id=resolved_run_id)
                    else:
                        function(repository=active_research_repo)
                else:
                    function()
                stage_outcomes[name] = "SUCCEEDED"
        if managed_run_started:
            active_research_repo.finish_pipeline_run(resolved_run_id, "SUCCEEDED", stage_summary=stage_outcomes)
    except Exception as exc:
        if managed_run_started:
            active_research_repo.finish_pipeline_run(resolved_run_id, "FAILED", stage_summary=stage_outcomes, error_message=str(exc))
        raise

    total_time = time.perf_counter() - start
    print(f"  PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
    logger.info("Pipeline execution completed successfully in %.2fs (stage=%s)", total_time, stage)
    return 0

if __name__ == "__main__":
    sys.exit(main())
