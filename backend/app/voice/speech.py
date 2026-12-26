"""Turn a written answer into text that sounds right when spoken."""

from __future__ import annotations

import re


def to_spoken_text(answer: str) -> str:
    """Full answer, never truncated. Only removes things that sound wrong."""
    text = re.sub(r"```.*?```", " ", answer, flags=re.S)
    text = re.sub(r"\s*\[\d+\]", "", text)  # citation markers
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)  # markdown links
    lines = []
    for line in text.splitlines():
        if re.fullmatch(r"[\s|:-]*", line):  # blank lines and table rules
            continue
        line = re.sub(r"^\s*(?:#{1,6}|>|[-*+]|\d+\.)\s+", "", line)
        line = re.sub(r"[*`]+", "", line).strip().strip("|").replace("|", ",").strip()
        if line:
            lines.append(line if line[-1] in ".!?:,;" else f"{line}.")
    return re.sub(r"\s+", " ", " ".join(lines)).strip()
