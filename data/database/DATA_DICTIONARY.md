# pHR — Data Dictionary

Synthetic data only. Follows `context/schema.md`. Run `schema.sql`, then `seed.sql`.

## Relationships
- `employees.manager_id` → `employees` (nullable, deferred)
- `user_credentials.employee_id` → `employees` (1:1)
- `leave_balances.employee_id` → `employees`
- `leave_requests.employee_id` → `employees`

## employees
| Column | Type | Rules |
|---|---|---|
| employee_id | VARCHAR(10) | PK, e.g. E102 |
| full_name | VARCHAR(100) | required |
| email | VARCHAR(120) | required, unique |
| department | VARCHAR(20) | HR, IT, Engineering, Finance, Sales, Operations |
| job_title | VARCHAR(80) | required |
| manager_id | VARCHAR(10) | FK, not self |
| access_role | VARCHAR(10) | employee, hr, it, admin (app maps to Employee, HR, IT, Admin) |

## user_credentials
| Column | Type | Rules |
|---|---|---|
| employee_id | VARCHAR(10) | PK, FK |
| password_hash | TEXT | Argon2id; seed is `PLACEHOLDER_REPLACE_AT_SEED` |
| is_active | BOOLEAN | E118 false |
| failed_attempts | INT | >= 0 |
| locked_until | TIMESTAMP | nullable |
| created_at | TIMESTAMP | defaults to database time; existing rows use migration time |
| updated_at | TIMESTAMP | app sets on change |

## leave_balances
| Column | Type | Rules |
|---|---|---|
| id | UUID | PK, deterministic in seed |
| employee_id | VARCHAR(10) | FK |
| leave_type | VARCHAR(10) | earned, casual, sick |
| leave_year | INTEGER | calendar year |
| total_days | DECIMAL(5,1) | earned includes carry-forward |
| used_days | DECIMAL(5,1) | approved requests |
| pending_days | DECIMAL(5,1) | pending requests (reserved) |

Unique (employee_id, leave_type, leave_year). All >= 0. `remaining = total_days - used_days - pending_days` (not stored, >= 0).

## leave_requests
| Column | Type | Rules |
|---|---|---|
| request_id | UUID | PK; `c0000000-0000-4000-8000-<12-digit number>` in seed |
| employee_id | VARCHAR(10) | FK |
| leave_type | VARCHAR(10) | earned, casual, sick |
| start_date, end_date | DATE | end >= start |
| days_requested | DECIMAL(5,1) | > 0, <= calendar span |
| status | VARCHAR(10) | pending, approved, rejected, cancelled |
| submitted_at | TIMESTAMP | required |

## Not included
- [PROPOSED] conversations, messages, voice_sessions.
- [PROPOSED] DB roles and RLS.
- Triggers: app must keep used/pending in sync with requests.

## Test data
E102 (employee) and E103 (peer): denial test. HR: E105, E106, E123. IT: E108, E109, E124. Admin: E107. Inactive login: E118.

## Seeding (`scripts/seed_db.py`)
- Reads `seed_data.json` (same data as `seed.sql`; use one of the two). Format per table: `columns` + `rows`.
- `leave_balances.id` = md5(employee_id + leave_type + year) as UUID. `request_no` becomes `request_id`.
- One transaction. Existing key = row left untouched (no updates). Other violations roll back all.
- Keys: employees/user_credentials `employee_id`; balances (employee_id, leave_type, leave_year); requests `request_id`.
- A re-inserted deleted request does not adjust an existing balance; `verify_db.py` detects it.
- Placeholder hashes become Argon2id of `SEED_USER_PASSWORD`; refused if `APP_ENV=production`.

## Assumptions
- Entitlements per leave policy: EL 18 + carry-forward (max 30), CL 6, SL 12. E116, E117, E118 prorated.
- Weekends excluded; no company holidays modelled.
