from app.auth.models import auth_sessions, user_credentials


def test_user_credentials_model_has_creation_and_update_timestamps() -> None:
    assert user_credentials.primary_key.columns.keys() == ["employee_id"]
    assert user_credentials.c.created_at.nullable is False
    assert user_credentials.c.created_at.server_default is not None
    assert user_credentials.c.updated_at.nullable is False
    assert user_credentials.c.updated_at.server_default is not None


def test_auth_session_model_matches_revocable_session_contract() -> None:
    assert list(auth_sessions.columns.keys()) == [
        "session_id",
        "employee_id",
        "created_at",
        "expires_at",
        "revoked_at",
    ]
    assert auth_sessions.primary_key.columns.keys() == ["session_id"]
    foreign_key = next(iter(auth_sessions.c.employee_id.foreign_keys))
    assert foreign_key.target_fullname == "employees.employee_id"
    assert auth_sessions.c.created_at.nullable is False
    assert auth_sessions.c.expires_at.nullable is False
    assert auth_sessions.c.revoked_at.nullable is True


def test_active_session_expiry_index_excludes_revoked_sessions() -> None:
    index = next(index for index in auth_sessions.indexes if index.name == "ix_auth_sessions_active_expiry")
    assert [column.name for column in index.columns] == ["expires_at"]
    assert str(index.dialect_options["postgresql"]["where"]) == "revoked_at IS NULL"
