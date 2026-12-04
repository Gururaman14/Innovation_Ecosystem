SELECT
    table_name,
    COUNT(*) AS column_count
FROM information_schema.columns
WHERE table_schema = 'research'
GROUP BY table_name
ORDER BY table_name;