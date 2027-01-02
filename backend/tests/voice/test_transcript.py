"""Spoken transcript normalization; no live services."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_BACKEND = Path(__file__).resolve().parents[2]
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from app.voice.transcript import normalize_transcript  # noqa: E402


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("E 1 0 3", "E103"),
        ("e-103", "E103"),
        ("E one zero three", "E103"),
        ("e one", "e one"),
    ],
)
def test_normalizes_spoken_employee_ids(spoken: str, expected: str) -> None:
    assert normalize_transcript(spoken) == expected


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("leaves", "leave"),
        ("How many casual leaves do I have?", "How many casual leave do I have?"),
        ("Leaves?", "Leave?"),
    ],
)
def test_normalizes_leaves_to_leave(spoken: str, expected: str) -> None:
    assert normalize_transcript(spoken) == expected


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        (
            "How many list days do I have left?",
            "How many leave days do I have left?",
        ),
        ("Sick list balance", "Sick leave balance"),
        ("What is the list policy?", "What is the leave policy?"),
        ("How many list do I have?", "How many leave do I have?"),
        ("Do I have any list left?", "Do I have any leave left?"),
        ("I need list for tomorrow", "I need leave for tomorrow"),
        ("I want to apply for leaf", "I want to apply for leave"),
    ],
)
def test_corrects_list_to_leave_in_leave_context(spoken: str, expected: str) -> None:
    assert normalize_transcript(spoken) == expected


@pytest.mark.parametrize(
    "spoken",
    [
        "List my leaves",
        "List my tickets",
        "List tickets for the last 5 days",
        "I need a list of policies",
        "Show me the tickets I raised",
    ],
)
def test_keeps_list_as_a_verb_when_listing(spoken: str) -> None:
    expected = spoken.replace("leaves", "leave")
    assert normalize_transcript(spoken) == expected


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("What is the polciy on work from home?", "What is the policy on work from home?"),
        ("Check my leave balence", "Check my leave balance"),
        ("Raise a tickt for my laptop", "Raise a ticket for my laptop"),
        ("My salery is wrong", "My salary is wrong"),
        ("How many sick laeve days do I have?", "How many sick leave days do I have?"),
        ("Balence", "Balance"),
    ],
)
def test_fuzzy_corrects_domain_typos(spoken: str, expected: str) -> None:
    assert normalize_transcript(spoken) == expected


@pytest.mark.parametrize(
    "spoken",
    [
        "Police verification policy",
        "I live in the office",
        "Email laeve@example.com now",
        "What is the notice period?",
        "Show me the tickets I raised",
    ],
)
def test_does_not_overcorrect_valid_words_or_protected_text(spoken: str) -> None:
    assert normalize_transcript(spoken) == spoken
