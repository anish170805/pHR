"""Small talk answered without an LLM. Only whole-message matches count."""

from __future__ import annotations

import re

WELCOME = "Hello! I'm pHR, your HR and IT helpdesk assistant. How can I help you today?"

_NAME = r"(?: (?:there|phr|team))?"
_PATTERNS = (
    (r"hi|hii+|hello|hey|namaste|good (?:morning|afternoon|evening|day)", WELCOME),
    (r"how are you(?: doing)?(?: today)?", "I'm doing well, thank you. How can I help you today?"),
    (r"thanks|thank you(?: so much| very much)?", "You're welcome. Can I help with anything else?"),
    (r"bye|goodbye|see you(?: later)?", "Goodbye! Have a good day."),
)


def small_talk_reply(message: str) -> str | None:
    """Return a fixed reply if the message is only small talk, else None."""
    text = " ".join(re.sub(r"[^a-z]+", " ", message.lower()).split())
    # Digits or non-English text may carry a real request: leave it to the router.
    if not text or any(c.isdigit() or (c.isalpha() and not c.isascii()) for c in message):
        return None
    any_phrase = "|".join(pattern for pattern, _ in _PATTERNS)
    if not re.fullmatch(rf"(?:(?:{any_phrase}){_NAME}(?: |$))+", text):
        return None
    # "Hi, thank you" answers the last thing said.
    return max(
        (
            (match.start(), reply)
            for pattern, reply in _PATTERNS
            for match in re.finditer(rf"\b(?:{pattern})\b", text)
        )
    )[1]
