"""SQLAlchemy Core metadata for authentication persistence."""

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    Uuid,
    func,
    text,
)

metadata = MetaData()

user_credentials = Table(
    "user_credentials",
    metadata,
    Column(
        "employee_id",
        String(10),
        ForeignKey("employees.employee_id"),
        primary_key=True,
    ),
    Column("password_hash", Text, nullable=False),
    Column("is_active", Boolean, nullable=False, server_default=text("true")),
    Column("failed_attempts", Integer, nullable=False, server_default=text("0")),
    Column("locked_until", DateTime(timezone=False), nullable=True),
    Column(
        "created_at",
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
    ),
    Column(
        "updated_at",
        DateTime(timezone=False),
        nullable=False,
        server_default=func.now(),
    ),
)

auth_sessions = Table(
    "auth_sessions",
    metadata,
    Column("session_id", Uuid(as_uuid=True), primary_key=True),
    Column(
        "employee_id",
        String(10),
        ForeignKey("employees.employee_id"),
        nullable=False,
    ),
    Column(
        "created_at",
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    ),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    Column("revoked_at", DateTime(timezone=True), nullable=True),
    Index("ix_auth_sessions_employee_id", "employee_id"),
    Index(
        "ix_auth_sessions_active_expiry",
        "expires_at",
        postgresql_where=text("revoked_at IS NULL"),
    ),
)
