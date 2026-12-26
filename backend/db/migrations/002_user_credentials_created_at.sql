-- Add account creation time without changing existing credential values.
-- Existing rows receive migration-time now() because historical creation time
-- was not stored in the original schema.
BEGIN;

DO $$
BEGIN
    IF to_regclass('public.user_credentials') IS NULL THEN
        RAISE EXCEPTION 'Required table public.user_credentials does not exist';
    END IF;
    IF EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'user_credentials'
          AND column_name = 'created_at'
    ) THEN
        RAISE EXCEPTION 'public.user_credentials.created_at already exists; inspect it before applying';
    END IF;
END
$$;

ALTER TABLE public.user_credentials
    ADD COLUMN created_at TIMESTAMP NOT NULL DEFAULT now();

COMMIT;
