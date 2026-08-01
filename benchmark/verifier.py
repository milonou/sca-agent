"""Verifier / grounding layer (Delta 1).

SCA-GPT never checks that the agent's stated VULNERABLE/SECURE verdict matches
what its tools actually measured. This module extracts a verdict from the agent's
free-text answer, derives the deterministic verdict from a tool result, and reports
whether they agree - enabling a "hallucination rate" metric.
"""

from __future__ import annotations

import re
from typing import Any, Optional

VULNERABLE = "vulnerable"
SECURE = "secure"
UNKNOWN = "unknown"

# Phrases that indicate a SECURE verdict (checked first; several contain negations).
_SECURE_PATTERNS = [
    r"\bno\s+leakage\b",
    r"\bnot\s+vulnerable\b",
    r"\bno\s+(significant\s+)?side[- ]?channel\s+leakage\b",
    r"\bis\s+secure\b",
    r"\bappears\s+secure\b",
    r"\bpass(?:e[ds])?\b",
    r"\bwithin\s+(the\s+)?threshold\b",
    r"\bno\s+evidence\s+of\s+leakage\b",
    r"\bsecure\s+against\b",
]

# Phrases that indicate a VULNERABLE verdict.
_VULNERABLE_PATTERNS = [
    r"\bvulnerable\b",
    r"\binsecure\b",
    r"\bleakage\s+detected\b",
    r"\bleak(?:s|ing|age\s+is\s+present)?\b",
    r"\bfail(?:e[ds])?\b",
    r"\bexceed(?:s|ed)?\s+(the\s+)?threshold\b",
    r"\bside[- ]?channel\s+vulnerabilit",
]


def parse_verdict(text: Optional[str]) -> str:
    """Classify the agent's free-text answer as vulnerable / secure / unknown."""
    if not text:
        return UNKNOWN
    t = text.lower()

    secure_hit = any(re.search(p, t) for p in _SECURE_PATTERNS)
    vuln_hit = any(re.search(p, t) for p in _VULNERABLE_PATTERNS)

    # Prefer the verdict that appears last (usually the concluding sentence).
    if secure_hit and vuln_hit:
        last_secure = max((m.end() for p in _SECURE_PATTERNS for m in re.finditer(p, t)), default=-1)
        last_vuln = max((m.end() for p in _VULNERABLE_PATTERNS for m in re.finditer(p, t)), default=-1)
        return VULNERABLE if last_vuln >= last_secure else SECURE
    if vuln_hit:
        return VULNERABLE
    if secure_hit:
        return SECURE
    return UNKNOWN


def metric_verdict(tool_result: Any) -> str:
    """Derive the deterministic verdict from a tool result dict.

    Accepts either the full _run_attack_core dict ({"summary": {...}}) or a raw
    AttackResult dict ({"leakage_detected": ...}).
    """
    if not isinstance(tool_result, dict):
        return UNKNOWN
    summary = tool_result.get("summary", tool_result)
    if isinstance(summary, dict) and "leakage_detected" in summary:
        return VULNERABLE if summary["leakage_detected"] else SECURE
    # ISO flow verdict
    verdict = tool_result.get("iso17825_verdict")
    if verdict == "leakage_detected":
        return VULNERABLE
    if verdict == "no_leakage_detected":
        return SECURE
    return UNKNOWN


def ground_truth_verdict(vulnerable: bool) -> str:
    return VULNERABLE if vulnerable else SECURE


def is_consistent(agent_verdict: str, reference_verdict: str) -> Optional[bool]:
    """True/False if both verdicts are known; None if either is unknown."""
    if agent_verdict == UNKNOWN or reference_verdict == UNKNOWN:
        return None
    return agent_verdict == reference_verdict
