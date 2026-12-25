-- Row-level security for phr_mcp_ro. Run once, after schema.sql, as phr_app or postgres.
-- Table owner (phr_app) is not restricted.

BEGIN;

ALTER TABLE employees      ENABLE ROW LEVEL SECURITY;
ALTER TABLE leave_balances ENABLE ROW LEVEL SECURITY;
ALTER TABLE leave_requests ENABLE ROW LEVEL SECURITY;

CREATE POLICY mcp_read ON employees FOR SELECT TO phr_mcp_ro USING (
    employee_id = current_setting('app.employee_id', true)
    OR employee_id = current_setting('app.manager_id', true)
    OR current_setting('app.role', true) IN ('hr', 'admin')
);

CREATE POLICY mcp_read ON leave_balances FOR SELECT TO phr_mcp_ro USING (
    employee_id = current_setting('app.employee_id', true)
    OR current_setting('app.role', true) IN ('hr', 'admin')
);

CREATE POLICY mcp_read ON leave_requests FOR SELECT TO phr_mcp_ro USING (
    employee_id = current_setting('app.employee_id', true)
);

COMMIT;
