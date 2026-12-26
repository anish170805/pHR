"""Normalize spoken employee IDs. Not a security control."""

from __future__ import annotations

import re

_DIGITS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_TOKEN = r"(?:\d+|" + "|".join(_DIGITS) + r")"
_EMPLOYEE_ID = re.compile(rf"\be(?:[\s-]*{_TOKEN}\b)+", re.I)


def normalize_transcript(text: str) -> str:
    def join(match: re.Match) -> str:
        parts = re.findall(_TOKEN, match.group(0)[1:], flags=re.I)
        digits = "".join(_DIGITS.get(p.lower(), p) for p in parts)
        return f"E{digits}" if len(digits) >= 3 else match.group(0)

    return _EMPLOYEE_ID.sub(join, text).strip()
