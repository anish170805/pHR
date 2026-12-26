"""Offline checks of the collection schema; no live services."""

from __future__ import annotations

import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from weaviate.classes.config import Tokenization  # noqa: E402

from rag.embedding import _schema_properties  # noqa: E402


def test_only_allowed_roles_uses_field_tokenization() -> None:
    tokenization = {p.name: p.tokenization for p in _schema_properties()}
    assert tokenization.pop("allowed_roles") == Tokenization.FIELD
    assert set(tokenization.values()) == {None}
