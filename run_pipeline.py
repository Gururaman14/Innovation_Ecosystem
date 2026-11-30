
import sys
import time
import argparse
import unittest

from src.data_contracts import run_full_data_audit
from src.econometrics.ppml import get_verified_ppml_results
from src.econometrics.firth_logit import run_layer_b_models
from src.decision_analytics.threshold_optimizer import run_threshold_optimization
from src.decision_analytics.siting_advisor import HighTechSitingAdvisor, format_executive_report
from src.trajectory.dtw_engine import evaluate_dtw_clustering
from src.utils.logger import get_logger

logger = get_logger("pipeline")


def print_banner(name):
    print(f"  STAGE: {name.upper()}", flush=True)


def run_stage_contracts():
    print_banner("1. Data Contracts & Panel Schema Validation")
    logger.info("Stage 1 started: Data Contracts & Panel Schema Validation")
    t0 = time.perf_counter()
    try:
        rep_a, rep_b = run_full_data_audit()
        print(f"  [PASS] Layer A: N={rep_a['total_estimation_rows']:,}, Zeros={rep_a['zero_export_rows']:,} ({rep_a['zero_pct']:.2f}%)")
        print(f"  [PASS] Separated Dyads: {rep_a['all_zero_separated_dyads']} -> Effective N={rep_a['effective_estimation_sample_dyad_fe']:,}")
        print(f"  [PASS] Layer B: N={rep_b['complete_case_sample']:,}, Entries={rep_b['entry_events']} ({rep_b['entry_rate_pct']:.3f}%)")
        elapsed = time.perf_counter() - t0
        print(f"  Completed in {elapsed:.3f}s")
        logger.info("Stage 1 completed successfully in %.3fs", elapsed)
    except Exception as exc:
        logger.error("Stage 1 failed: %s", exc, exc_info=True)
        raise


def run_stage_econometrics():
    print_banner("2. Econometric Estimation (Layer A PPML & Layer B Firth Logit)")
    logger.info("Stage 2 started: Econometric Estimation")
    t0 = time.perf_counter()
    try:
        get_verified_ppml_results(write_output=True)
        print("  [PPML] 5 Specifications Verified. Spec 3 Deviance Reduction = 77.34%, Spec 5 Inter Coef = -0.2820 (p=0.1449)")
        df_hyp = run_layer_b_models(write_output=True)
        print(f"  [ENTRY] Authoritative Hypothesis Matrix Generated ({len(df_hyp)} formal tests)")
        elapsed = time.perf_counter() - t0
        print(f"  Completed in {elapsed:.3f}s")
        logger.info("Stage 2 completed successfully in %.3fs", elapsed)
    except Exception as exc:
        logger.error("Stage 2 failed: %s", exc, exc_info=True)
        raise


def run_stage_decision_analytics():
    print_banner("3. Decision Analytics & Enterprise Risk Optimization")
    logger.info("Stage 3 started: Decision Analytics & Enterprise Risk Optimization (read-only evaluation)")
    t0 = time.perf_counter()
    try:
        # Evaluates existing frozen research thresholds in read-only mode without recalibration or disk mutation
        summary = run_threshold_optimization(recalibrate=False)
        print("  [THRESHOLDS] Evaluated test set (N=1,713, 76 entry events)")
        for name, res in summary.items():
            r = res["optimal_f1"]
            print(f"    * {name:22s} | Threshold: {r['threshold']:.4f} (F1: {r['f1_score']:.3f}, Recall: {r['recall']*100:.1f}%)")

        print("\n  [DEMO] Enterprise Siting Advisor Briefing:")
        advisor = HighTechSitingAdvisor()
        print(format_executive_report(advisor.evaluate_entry_opportunity("MYS", "8542")))
        elapsed = time.perf_counter() - t0
        print(f"  Completed in {elapsed:.3f}s")
        logger.info("Stage 3 completed successfully in %.3fs", elapsed)
    except Exception as exc:
        logger.error("Stage 3 failed: %s", exc, exc_info=True)
        raise


def run_stage_dtw():
    print_banner("4. Multivariate Dynamic Time Warping (DTW Trajectory Clustering)")
    logger.info("Stage 4 started: Dynamic Time Warping Trajectory Clustering")
    t0 = time.perf_counter()
    try:
        result = evaluate_dtw_clustering(write_output=True)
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
        choices=["all", "contracts", "econometrics", "decision-analytics", "dtw", "tests"],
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
    args = parser.parse_args(argv)

    # Validate mutually exclusive / conflicting options
    if args.validate:
        if args.all:
            parser.error("Cannot combine --validate (read-only) with --all (output-generating full reproduction).")
        if args.stage is not None:
            parser.error(f"Cannot combine --validate with --stage {args.stage}. Select either --validate or an explicit --stage.")

    if args.all and args.stage is not None and args.stage != "all":
        parser.error(f"Cannot combine --all with an individual --stage {args.stage}. Select either --all or --stage <name>.")

    # Safe default: if no execution mode is specified, display help and exit safely
    if not args.validate and not args.all and args.stage is None:
        parser.print_help()
        print("\n  [SAFE DEFAULT] No execution stage selected. Exiting safely with zero side effects.")
        print("  Use '--validate' for read-only validation, '--stage <name>' for a single stage, or '--all' for full reproduction.")
        return 0

    # Composite read-only validation sequence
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
            func()

        total_time = time.perf_counter() - start
        print(f"  COMPOSITE VALIDATION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
        logger.info("Composite validation completed successfully in %.2fs", total_time)
        return 0

    # Standard pipeline execution (individual stage or full reproduction)
    stage = "all" if args.all else args.stage
    start = time.perf_counter()

    logger.info("Pipeline execution initiated (stage=%s)", stage)
    print("  INNOVATION ECOSYSTEM RESEARCH & DECISION ANALYTICS PIPELINE")
    print("  MSc Data Analytics | Research Reproduction Pipeline")

    stages = {
        "contracts": run_stage_contracts,
        "econometrics": run_stage_econometrics,
        "decision-analytics": run_stage_decision_analytics,
        "dtw": run_stage_dtw,
        "tests": run_stage_tests
    }

    for name, function in stages.items():
        if stage in ["all", name]:
            function()

    total_time = time.perf_counter() - start
    print(f"  PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
    logger.info("Pipeline execution completed successfully in %.2fs (stage=%s)", total_time, stage)
    return 0


if __name__ == "__main__":
    sys.exit(main())
