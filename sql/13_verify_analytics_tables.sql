SELECT 'model_runs' AS table_name, COUNT(*) AS row_count FROM research.model_runs
UNION ALL SELECT 'ppml_estimation_results', COUNT(*) FROM research.ppml_estimation_results
UNION ALL SELECT 'firth_hypothesis_results', COUNT(*) FROM research.firth_hypothesis_results
UNION ALL SELECT 'firth_parameter_estimates', COUNT(*) FROM research.firth_parameter_estimates
UNION ALL SELECT 'ml_cv_folds', COUNT(*) FROM research.ml_cv_folds
UNION ALL SELECT 'ml_predictions', COUNT(*) FROM research.ml_predictions
UNION ALL SELECT 'ml_model_metrics', COUNT(*) FROM research.ml_model_metrics
UNION ALL SELECT 'ml_feature_importance', COUNT(*) FROM research.ml_feature_importance
UNION ALL SELECT 'threshold_optimization_results', COUNT(*) FROM research.threshold_optimization_results
UNION ALL SELECT 'threshold_fold_stability', COUNT(*) FROM research.threshold_fold_stability
UNION ALL SELECT 'dtw_trajectory_features', COUNT(*) FROM research.dtw_trajectory_features
UNION ALL SELECT 'dtw_pairwise_distances', COUNT(*) FROM research.dtw_pairwise_distances
UNION ALL SELECT 'dtw_run_clusters', COUNT(*) FROM research.dtw_run_clusters
ORDER BY table_name;

SELECT model_run_id, run_id, stage_name, model_family, source_dataset_id, source_version_id, source_checksum, status, is_active, completed_utc
FROM research.model_runs
WHERE is_active = TRUE
ORDER BY stage_name, model_family;

SELECT 'ml_predictions_leakage_violations' AS check_name, COUNT(*) AS issue_count
FROM research.ml_predictions
WHERE (split_type = 'oof' AND year >= 2019) OR (split_type = 'test' AND year < 2019)
UNION ALL
SELECT 'multiple_active_model_runs', COUNT(*)
FROM (
    SELECT stage_name, model_family
    FROM research.model_runs
    WHERE is_active = TRUE
    GROUP BY stage_name, model_family
    HAVING COUNT(*) > 1
) AS dup_runs
ORDER BY check_name;
