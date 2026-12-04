SELECT 'country_metadata' AS table_name, COUNT(*) AS row_count FROM research.country_metadata
UNION ALL
SELECT 'product_mapping', COUNT(*) FROM research.product_mapping
UNION ALL
SELECT 'sector_distribution', COUNT(*) FROM research.sector_distribution
UNION ALL
SELECT 'dtw_cluster_assignments', COUNT(*) FROM research.dtw_cluster_assignments
UNION ALL
SELECT 'dtw_distance_matrix', COUNT(*) FROM research.dtw_distance_matrix
UNION ALL
SELECT 'test_evaluation_frozen_thresholds', COUNT(*) FROM research.test_evaluation_frozen_thresholds
UNION ALL
SELECT 'threshold_leakage_audit', COUNT(*) FROM research.threshold_leakage_audit
UNION ALL
SELECT 'test_predictions', COUNT(*) FROM research.test_predictions
UNION ALL
SELECT 'frozen_threshold_artifacts', COUNT(*) FROM research.frozen_threshold_artifacts
ORDER BY table_name;