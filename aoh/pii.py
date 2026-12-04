"""Remove personal data from a patron's message before it reaches retrieval or a model.

What is removed: email addresses, phone numbers, library card / student / ticket
numbers (runs of 6+ digits, with or without spaces or dashes), and a self-stated
name ("my name is ...", "this is ..."). The model only ever sees the placeholders.
Rules are deliberately simple and conservative; tests/test_pii.py lists what they
catch and what they leave alone.
"""
from __future__ import annotations

import re

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")
LONG_NUMBER = re.compile(r"(?<![\w/])\d(?:[\s-]?\d){5,}(?![\w/])")
NAME = re.compile(r"\b(?:[Mm]y name is|[Tt]his is|I am|I'm)\s+([A-Z][a-z'-]+(?:\s+[A-Z][a-z'-]+){0,2})")
YEAR = re.compile(r"^(1[5-9]|20)\d{2}$")


def scrub(text: str) -> tuple[str, dict[str, int]]:
    counts = {"email": 0, "phone": 0, "number": 0, "name": 0}

    def sub(pattern, label, key, s, group=0):
        def repl(m):
            counts[key] += 1
            if group:
                return m.group(0).replace(m.group(group), label)
            return label
        return pattern.sub(repl, s)

    text = sub(EMAIL, "[EMAIL]", "email", text)
    text = sub(PHONE, "[PHONE]", "phone", text)
    text = sub(LONG_NUMBER, "[NUMBER]", "number", text)
    text = sub(NAME, "[NAME]", "name", text, group=1)
    return text, counts
