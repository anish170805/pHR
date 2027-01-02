"""Normalize spoken transcripts. Not a security control."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

_DIGITS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_TOKEN = r"(?:\d+|" + "|".join(_DIGITS) + r")"
_EMPLOYEE_ID = re.compile(rf"\be(?:[\s-]*{_TOKEN}\b)+", re.I)

_WORD = re.compile(r"[A-Za-z]+")
_PROTECTED_SPAN = re.compile(r"\S+@\S+|\b(?:https?://|www\.)\S+", re.I)

# Words the helpdesk understands. STT typos are matched back to this list.
_DOMAIN_TERMS = (
    "leave", "balance", "casual", "sick", "earned", "maternity", "paternity",
    "annual", "vacation", "entitlement", "accrual", "policy", "salary", "payroll",
    "reimbursement", "expense", "attendance", "onboarding", "offboarding",
    "resignation", "probation", "notice", "ticket", "laptop", "hardware",
    "software", "password", "account", "email", "vpn", "network", "security",
    "benefits", "insurance", "compensation", "performance", "appraisal",
    "promotion", "transfer", "department", "manager", "employee", "profile",
    "request", "history", "status", "holiday", "shift", "overtime", "travel",
    "work", "home", "apply", "pending", "approved", "rejected", "document",
)

# Explicit fixes that are not typos of a domain word.
_DIRECT_ALIASES = {"leaves": "leave"}
_CONTEXTUAL_LEAVE_WORDS = frozenset({"list", "leaf"})

# Real words that are close to a domain term; never fuzzy-correct them.
_PROTECTED_WORDS = frozenset({
    "about", "after", "all", "also", "and", "any", "around", "available",
    "because", "been", "before", "being", "benefit", "benefits", "between",
    "both", "but", "can", "check", "company", "could", "day", "days", "did",
    "does", "done", "down", "each", "employer", "employment", "even", "every",
    "for", "from", "get", "give", "has", "have", "her", "here", "him", "his",
    "how", "into", "its", "just", "know", "like", "list", "live", "make",
    "many", "may", "me", "more", "most", "much", "must", "my", "need", "no",
    "not", "now", "of", "off", "office", "officer", "on", "once", "one",
    "only", "or", "other", "our", "out", "over", "own", "please", "police",
    "put", "quest", "question", "same", "say", "see", "should", "show",
    "since", "so", "some", "state", "states", "stats", "story", "such",
    "take", "tell", "than", "that", "the", "their", "them", "then", "there",
    "these", "they", "this", "those", "through", "time", "to", "today", "too",
    "under", "until", "up", "us", "use", "very", "want", "was", "way", "we",
    "well", "were", "what", "when", "where", "which", "while", "who", "why",
    "will", "with", "would", "year", "yes", "yet", "you", "your", "manual",
    "mail", "manner", "designation", "valance", "statue", "noticed", "tickets",
    "policies", "employees", "requests", "holidays", "benefits", "days",
})

_FUZZY_MIN_SCORE = 0.82
_FUZZY_SUFFIXES = ("s", "ed", "ing")

# "list" is a real verb ("list my tickets"), so only read it as "leave" when
# the rest of the sentence is clearly about leave and it is not listing an object.
_LEAVE_STRONG_CUES = frozenset({
    "leave", "leaves", "balance", "casual", "sick", "earned", "maternity",
    "paternity", "annual", "vacation", "holiday", "holidays", "absence",
    "absent", "entitlement", "accrual", "quota", "allowance", "apply",
    "applying", "request", "requesting", "take", "taking", "taken", "avail",
    "want", "need",
})
_LEAVE_WEAK_CUES = frozenset({
    "day", "days", "break", "off", "left", "remaining", "available", "need",
    "want", "how", "many", "much", "next", "tomorrow", "today", "week", "month",
})
_LEAVE_NEXT_CUES = frozenset({
    "day", "days", "balance", "policy", "entitlement", "accrual", "quota",
    "allowance", "left", "break",
})
_TICKET_CUES = frozenset({
    "ticket", "tickets", "raise", "raised", "helpdesk", "laptop", "software",
})
# When "list" is followed by these, it is the verb "to list".
_LIST_AS_VERB_NEXT = frozenset({
    "my", "your", "his", "her", "our", "their", "the", "a", "an", "all", "of",
    "open", "raised", "existing", "pending", "tickets", "ticket", "leave",
    "leaves", "requests", "request", "policies", "history", "status", "profile",
})


@dataclass(frozen=True)
class _Word:
    start: int
    end: int
    text: str
    protected: bool


def _match_case(source: str, target: str) -> str:
    if source.isupper():
        return target.upper()
    if source[:1].isupper() and source[1:].islower():
        return target.capitalize()
    return target


def _leave_context(words: list[_Word], index: int) -> bool:
    prev_word = words[index - 1].text.lower() if index > 0 else ""
    next_word = words[index + 1].text.lower() if index + 1 < len(words) else ""
    if next_word in _LIST_AS_VERB_NEXT:
        return False
    if next_word in _LEAVE_NEXT_CUES or prev_word in _LEAVE_STRONG_CUES:
        return True
    others = [
        word.text.lower()
        for i, word in enumerate(words)
        if i != index and not word.protected
    ]
    if any(word in _LEAVE_STRONG_CUES for word in others):
        return True
    if any(word in _TICKET_CUES for word in others):
        return False
    return sum(word in _LEAVE_WEAK_CUES for word in others) >= 2


def _is_adjacent_transposition(left: str, right: str) -> bool:
    if len(left) != len(right):
        return False
    diffs = [i for i, (a, b) in enumerate(zip(left, right)) if a != b]
    return (
        len(diffs) == 2
        and diffs[1] == diffs[0] + 1
        and left[diffs[0]] == right[diffs[1]]
        and left[diffs[1]] == right[diffs[0]]
    )


def _fuzzy_correct(token: str) -> str | None:
    if (
        token in _DOMAIN_TERMS
        or token in _PROTECTED_WORDS
        or len(token) < 3
        or token.endswith(_FUZZY_SUFFIXES)
    ):
        return None
    best: str | None = None
    best_score = 0.0
    tied = False
    for term in _DOMAIN_TERMS:
        if term in _PROTECTED_WORDS or len(term) < 4:
            continue
        if term[0] != token[0] or abs(len(term) - len(token)) > 2:
            continue
        score = SequenceMatcher(None, token, term, autojunk=False).ratio()
        if _is_adjacent_transposition(token, term):
            score = max(score, _FUZZY_MIN_SCORE)
        if score > best_score:
            best, best_score, tied = term, score, False
        elif score == best_score:
            tied = True
    return best if best is not None and not tied and best_score >= _FUZZY_MIN_SCORE else None


def _normalize_domain_terms(text: str) -> str:
    spans = [(m.start(), m.end()) for m in _PROTECTED_SPAN.finditer(text)]
    words = [
        _Word(
            m.start(),
            m.end(),
            m.group(0),
            any(start <= m.start() and m.end() <= end for start, end in spans),
        )
        for m in _WORD.finditer(text)
    ]
    pieces: list[str] = []
    cursor = 0
    for index, word in enumerate(words):
        pieces.append(text[cursor:word.start])
        replacement: str | None = None
        if not word.protected:
            lower = word.text.lower()
            if lower in _DIRECT_ALIASES:
                replacement = _DIRECT_ALIASES[lower]
            elif lower in _CONTEXTUAL_LEAVE_WORDS and _leave_context(words, index):
                replacement = "leave"
            else:
                replacement = _fuzzy_correct(lower)
        if replacement is None:
            pieces.append(word.text)
        else:
            pieces.append(_match_case(word.text, replacement))
        cursor = word.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def normalize_transcript(text: str) -> str:
    def join(match: re.Match) -> str:
        parts = re.findall(_TOKEN, match.group(0)[1:], flags=re.I)
        digits = "".join(_DIGITS.get(p.lower(), p) for p in parts)
        return f"E{digits}" if len(digits) >= 3 else match.group(0)

    text = _EMPLOYEE_ID.sub(join, text).strip()
    return _normalize_domain_terms(text)
