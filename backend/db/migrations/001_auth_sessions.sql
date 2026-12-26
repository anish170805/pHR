-- Add server-side JWT session records. Additive only; existing employee and
-- credential rows are not changed. Run once against the configured DATABASE_URL.
BEGIN;

DO $$
BEGIN
    IF to_regclass('public.employees') IS NULL THEN
        RAISE EXCEPTION 'Required table public.employees does not exist';
    END IF;
    IF to_regclass('public.auth_sessions') IS NOT NULL THEN
        RAISE EXCEPTION 'public.auth_sessions already exists; inspect it before applying';
    END IF;
END
$$;

CREATE TABLE public.auth_sessions (
    session_id  UUID         PRIMARY KEY,
    employee_id VARCHAR(10)  NOT NULL REFERENCES public.employees (employee_id),
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT now(),
    expires_at  TIMESTAMPTZ  NOT NULL,
    revoked_at  TIMESTAMPTZ,
    CHECK (expires_at > created_at)
);

CREATE INDEX ix_auth_sessions_employee_id
    ON public.auth_sessions (employee_id);

CREATE INDEX ix_auth_sessions_active_expiry
    ON public.auth_sessions (expires_at)
    WHERE revoked_at IS NULL;

COMMIT;
