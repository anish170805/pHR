-- Persistent text-chat history: one conversation per chat and its ordered
-- messages. Additive only; no existing table or row is changed.
BEGIN;

DO $$
BEGIN
    IF to_regclass('public.employees') IS NULL THEN
        RAISE EXCEPTION 'Required table public.employees does not exist';
    END IF;
    IF to_regclass('public.conversations') IS NOT NULL THEN
        RAISE EXCEPTION 'public.conversations already exists; inspect it before applying';
    END IF;
    IF to_regclass('public.messages') IS NOT NULL THEN
        RAISE EXCEPTION 'public.messages already exists; inspect it before applying';
    END IF;
END
$$;

CREATE TABLE public.conversations (
    conversation_id VARCHAR(128) PRIMARY KEY,
    employee_id     VARCHAR(10)  NOT NULL REFERENCES public.employees (employee_id)
        ON DELETE CASCADE,
    title           VARCHAR(200) NOT NULL DEFAULT 'New chat'
        CHECK (char_length(title) >= 1),
    ticket_draft    JSONB,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX ix_conversations_employee_updated
    ON public.conversations (employee_id, updated_at DESC);

CREATE TABLE public.messages (
    id              BIGINT       GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id VARCHAR(128) NOT NULL REFERENCES public.conversations (conversation_id)
        ON DELETE CASCADE,
    role            VARCHAR(10)  NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT         NOT NULL,
    citations       JSONB        NOT NULL DEFAULT '[]'::jsonb,
    partial         BOOLEAN      NOT NULL DEFAULT FALSE,
    failed_sources  JSONB        NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX ix_messages_conversation_id ON public.messages (conversation_id, id);

COMMIT;
