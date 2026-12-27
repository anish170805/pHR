-- pHR PostgreSQL schema (PostgreSQL 14+), follows context/schema.md. Run once on an empty database.

BEGIN;

CREATE TABLE employees (
    employee_id VARCHAR(10)  PRIMARY KEY CHECK (employee_id ~ '^E[0-9]{3,}$'),
    full_name   VARCHAR(100) NOT NULL,
    email       VARCHAR(120) NOT NULL UNIQUE,
    department  VARCHAR(20)  NOT NULL CHECK (department IN
        ('HR', 'IT', 'Engineering', 'Finance', 'Sales', 'Operations')),
    job_title   VARCHAR(80)  NOT NULL,
    manager_id  VARCHAR(10)  REFERENCES employees (employee_id)
        DEFERRABLE INITIALLY DEFERRED,
    access_role VARCHAR(10)  NOT NULL DEFAULT 'employee'
        CHECK (access_role IN ('employee', 'hr', 'it', 'admin')),
    CHECK (manager_id <> employee_id)
);

CREATE TABLE user_credentials (
    employee_id     VARCHAR(10) PRIMARY KEY REFERENCES employees (employee_id),
    password_hash   TEXT        NOT NULL,
    is_active       BOOLEAN     NOT NULL DEFAULT TRUE,
    failed_attempts INT         NOT NULL DEFAULT 0 CHECK (failed_attempts >= 0),
    locked_until    TIMESTAMP,
    created_at      TIMESTAMP   NOT NULL DEFAULT now(),
    updated_at      TIMESTAMP   NOT NULL DEFAULT now()
);

CREATE TABLE leave_balances (
    id           UUID         PRIMARY KEY,
    employee_id  VARCHAR(10)  NOT NULL REFERENCES employees (employee_id),
    leave_type   VARCHAR(10)  NOT NULL CHECK (leave_type IN ('earned', 'casual', 'sick')),
    leave_year   INTEGER      NOT NULL,
    total_days   DECIMAL(5,1) NOT NULL CHECK (total_days >= 0),
    used_days    DECIMAL(5,1) NOT NULL DEFAULT 0 CHECK (used_days >= 0),
    pending_days DECIMAL(5,1) NOT NULL DEFAULT 0 CHECK (pending_days >= 0),
    UNIQUE (employee_id, leave_type, leave_year),
    CHECK (total_days - used_days - pending_days >= 0)
);

CREATE TABLE leave_requests (
    request_id     UUID         PRIMARY KEY,
    employee_id    VARCHAR(10)  NOT NULL REFERENCES employees (employee_id),
    leave_type     VARCHAR(10)  NOT NULL CHECK (leave_type IN ('earned', 'casual', 'sick')),
    start_date     DATE         NOT NULL,
    end_date       DATE         NOT NULL,
    days_requested DECIMAL(5,1) NOT NULL CHECK (days_requested > 0),
    status         VARCHAR(10)  NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending', 'approved', 'rejected', 'cancelled')),
    submitted_at   TIMESTAMP    NOT NULL DEFAULT now(),
    CHECK (end_date >= start_date),
    CHECK (days_requested <= end_date - start_date + 1)
);

CREATE INDEX ix_employees_manager ON employees (manager_id);
CREATE INDEX ix_leave_requests_employee ON leave_requests (employee_id, start_date);

-- Server-side session state for revocable authentication tokens.
CREATE TABLE auth_sessions (
    session_id  UUID         PRIMARY KEY,
    employee_id VARCHAR(10)  NOT NULL REFERENCES employees (employee_id),
    created_at  TIMESTAMPTZ  NOT NULL DEFAULT now(),
    expires_at  TIMESTAMPTZ  NOT NULL,
    revoked_at  TIMESTAMPTZ,
    CHECK (expires_at > created_at)
);

CREATE INDEX ix_auth_sessions_employee_id ON auth_sessions (employee_id);
CREATE INDEX ix_auth_sessions_active_expiry
    ON auth_sessions (expires_at) WHERE revoked_at IS NULL;

-- Helpdesk tickets (mock integration). Not granted to phr_mcp_ro.
CREATE SEQUENCE ticket_id_seq START WITH 1001;

CREATE TABLE tickets (
    id          BIGINT        GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ticket_id   VARCHAR(20)   NOT NULL UNIQUE
        DEFAULT ('PHR-' || nextval('ticket_id_seq')),
    employee_id VARCHAR(10)   NOT NULL REFERENCES employees (employee_id),
    title       VARCHAR(120)  NOT NULL CHECK (char_length(title) >= 3),
    description VARCHAR(2000) NOT NULL CHECK (char_length(description) >= 10),
    category    VARCHAR(2)    NOT NULL CHECK (category IN ('HR', 'IT')),
    priority    VARCHAR(6)    NOT NULL CHECK (priority IN ('low', 'medium', 'high', 'urgent')),
    status      VARCHAR(20)   NOT NULL DEFAULT 'open',
    created_at  TIMESTAMPTZ   NOT NULL DEFAULT now(),
    updated_at  TIMESTAMPTZ   NOT NULL DEFAULT now()
);

CREATE INDEX ix_tickets_employee_status ON tickets (employee_id, status);

-- Persistent text-chat history.
CREATE TABLE conversations (
    conversation_id VARCHAR(128) PRIMARY KEY,
    employee_id     VARCHAR(10)  NOT NULL REFERENCES employees (employee_id)
        ON DELETE CASCADE,
    title           VARCHAR(200) NOT NULL DEFAULT 'New chat'
        CHECK (char_length(title) >= 1),
    ticket_draft    JSONB,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX ix_conversations_employee_updated
    ON conversations (employee_id, updated_at DESC);

CREATE TABLE messages (
    id              BIGINT       GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    conversation_id VARCHAR(128) NOT NULL REFERENCES conversations (conversation_id)
        ON DELETE CASCADE,
    role            VARCHAR(10)  NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT         NOT NULL,
    citations       JSONB        NOT NULL DEFAULT '[]'::jsonb,
    partial         BOOLEAN      NOT NULL DEFAULT FALSE,
    failed_sources  JSONB        NOT NULL DEFAULT '[]'::jsonb,
    created_at      TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE INDEX ix_messages_conversation_id ON messages (conversation_id, id);

COMMIT;
