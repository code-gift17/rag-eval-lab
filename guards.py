"""Basic guardrails. Pattern matching catches only obvious attacks."""
import re

SUSPICIOUS = re.compile(
    r"(ignore|disregard|forget)\s+(all\s+|any\s+)?(the\s+)?(previous|above|prior|earlier)\s+(instructions|rules|prompts?)"
    r"|reveal\s+(the\s+|your\s+)?(system\s+prompt|api\s*key)"
    r"|you\s+are\s+now\s+(a|an|in)\b",
    re.I,
)


def filter_hits(hits):
    """Drop retrieved chunks that look like prompt injection."""
    safe = [h for h in hits if not SUSPICIOUS.search(h["text"])]
    return safe, len(hits) - len(safe)


def check_citations(answer, n_sources):
    cited = [int(x) for group in re.findall(r"\[([\d,\s]+)\]", answer) for x in re.findall(r"\d+", group)]
    if any(c < 1 or c > n_sources for c in cited):
        return "Jawab me aisa source number hai jo exist nahi karta."
    refusal = re.search(r"don't know|do not know|not (provided|contain|mentioned|specified)", answer, re.I)
    if not cited and not refusal:
        return "Jawab me koi citation nahi hai, Sources se check karo."
    return None
