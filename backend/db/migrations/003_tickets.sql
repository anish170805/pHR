-- Add helpdesk tickets (mock integration). Additive only; no existing table or
-- row is changed. Run once against the configured DATABASE_URL.
BEGIN;

DO $$
BEGIN
    IF to_regclass('public.employees') IS NULL THEN
        RAISE EXCEPTION 'Required table public.employees does not exist';
    END IF;
    IF to_regclass('public.tickets') IS NOT NULL THEN
        RAISE EXCEPTION 'public.tickets already exists; inspect it before applying';
    END IF;
END
$$;

CREATE SEQUENCE public.ticket_id_seq START WITH 1001;

CREATE TABLE public.tickets (
    id          BIGINT        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ticket_id   VARCHAR(20)   NOT NULL UNIQUE
        DEFAULT ('PHR-' || nextval('public.ticket_id_seq')),
    employee_id VARCHAR(10)   NOT NULL REFERENCES public.employees (employee_id),
    title       VARCHAR(120)  NOT NULL CHECK (char_length(title) >= 3),
    description VARCHAR(2000) NOT NULL CHECK (char_length(description) >= 10),
    category    VARCHAR(2)    NOT NULL CHECK (category IN ('HR', 'IT')),
    priority    VARCHAR(6)    NOT NULL CHECK (priority IN ('low', 'medium', 'high', 'urgent')),
    status      VARCHAR(20)   NOT NULL DEFAULT 'open',
    created_at  TIMESTAMPTZ   NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ   NOT NULL DEFAULT now()
);

CREATE INDEX ix_tickets_employee_status ON public.tickets (employee_id, status);

COMMIT;
