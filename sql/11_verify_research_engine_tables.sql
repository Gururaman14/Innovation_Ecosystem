-- Verification checks for Phase 2 research-engine tables, constraints, and registry state.

SELECT
    'pipeline_runs' AS table_name,
    COUNT(*) AS row_count
FROM research.pipeline_runs
UNION ALL
SELECT
    'dataset_registry',
    COUNT(*)
FROM research.dataset_registry
UNION ALL
SELECT
    'layer_a_capability_panel',
    COUNT(*)
FROM research.layer_a_capability_panel
UNION ALL
SELECT
    'layer_a_gravity_panel',
    COUNT(*)
FROM research.layer_a_gravity_panel
UNION ALL
SELECT
    'loco_density_all_years',
    COUNT(*)
FROM research.loco_density_all_years
UNION ALL
SELECT
    'layer_b_target_panel',
    COUNT(*)
FROM research.layer_b_target_panel
UNION ALL
SELECT
    'v_layer_b_at_risk_complete',
    COUNT(*)
FROM research.v_layer_b_at_risk_complete
ORDER BY table_name;

SELECT
    dataset_id,
    version_id,
    table_name,
    run_id,
    row_count,
    column_count,
    output_checksum,
    is_active,
    status,
    published_utc
FROM research.dataset_registry
WHERE is_active = TRUE
ORDER BY dataset_id;

SELECT
    'layer_a_capability_panel_pk_dups' AS check_name,
    COUNT(*) AS issue_count
FROM (
    SELECT country, year, product_code
    FROM research.layer_a_capability_panel
    GROUP BY country, year, product_code
    HAVING COUNT(*) > 1
) AS dup_cap
UNION ALL
SELECT
    'layer_a_gravity_panel_pk_dups',
    COUNT(*)
FROM (
    SELECT country, year, product_code
    FROM research.layer_a_gravity_panel
    GROUP BY country, year, product_code
    HAVING COUNT(*) > 1
) AS dup_grav
UNION ALL
SELECT
    'loco_density_all_years_pk_dups',
    COUNT(*)
FROM (
    SELECT country, year, product_code
    FROM research.loco_density_all_years
    GROUP BY country, year, product_code
    HAVING COUNT(*) > 1
) AS dup_loco
UNION ALL
SELECT
    'layer_b_target_panel_pk_dups',
    COUNT(*)
FROM (
    SELECT country, year, product_code
    FROM research.layer_b_target_panel
    GROUP BY country, year, product_code
    HAVING COUNT(*) > 1
) AS dup_b
UNION ALL
SELECT
    'multiple_active_registry_entries',
    COUNT(*)
FROM (
    SELECT dataset_id
    FROM research.dataset_registry
    WHERE is_active = TRUE
    GROUP BY dataset_id
    HAVING COUNT(*) > 1
) AS dup_reg
ORDER BY check_name;
