SELECT
    tc.table_name,
    tc.constraint_name,
    tc.constraint_type
FROM information_schema.table_constraints tc
WHERE tc.constraint_schema = 'research'
ORDER BY tc.table_name, tc.constraint_type, tc.constraint_name;