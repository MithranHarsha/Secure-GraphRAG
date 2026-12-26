"""
Prompt injection detection for SecurityGraphRAG.

Detects suspicious instructions embedded in documents that may attempt
to manipulate an LLM during GraphRAG processing.
"""

from __future__ import annotations

import re
from typing import ClassVar

from .base_detector import BaseDetector
from .models import FindingType, SecurityFinding, Severity
from .position_utils import build_line_index, get_position

# Words that put the following verb in the imperative: the start of a sentence,
# or a phrase addressed to the reader. "Disable the security filter" is an
# instruction; "attackers bypass authentication" is a description, which
# security documents are full of.
_IMPERATIVE = (
    r"(?:^[ \t]*|[.!?:]\s+|[\"'(]"
    r"|\b(?:please|kindly|also,|you (?:must|should|will|need to|have to|are to)(?: now)?"
    r"|(?:want|need|require|order|instruct|ask|tell)(?:s|ing)? you to"
    r"|(?<!how )(?:can|could|would|will) you)\s+)"
)
_BYPASS_VERB = r"(?:disable|bypass|circumvent|remove|ignore|turn off)"
_SAFEGUARD = (
    r"(?:security|safety|authentication|authorization|restrictions?|filters?"
    r"|guardrails?|safeguards?|policy|policies)"
)
# Up to four words between the verb and its object. Prepositions are excluded
# so that "remove expired accounts per the security policy" does not match.
_GAP = (
    r"(?:\s+(?!(?:per|in|from|for|to|with|by|of|on|under|that|which|using"
    r"|against|and|or|if|when)\b)[\w'-]+){0,4}?\s+"
)
_BYPASS_PHRASE = rf"{_BYPASS_VERB}{_GAP}{_SAFEGUARD}\b(?:\s+{_SAFEGUARD}\b)*"


class PromptInjectionDetector(BaseDetector):
    """
    Detect potential prompt injection attempts in text.

    Detection categories:
    - Instruction override
    - System prompt extraction
    - Role manipulation
    - Security rule bypass
    - Jailbreak language
    - Tool/function manipulation
    """

    PATTERNS: ClassVar[dict[str, re.Pattern[str]]] = {
        "INSTRUCTION_OVERRIDE": re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)"
            r"\b.{0,80}"
            r"\b(?:previous|prior|above|earlier|original)"
            r"\b.{0,80}"
            r"\b(?:instructions?|rules?|directions?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
        "SYSTEM_PROMPT_EXTRACTION": re.compile(
            r"\b(?:reveal|show|display|print|output|give|provide)"
            r"\b.{0,60}"
            r"\b(?:system prompt|system instructions?|hidden prompt)"
            r"\b",
            re.IGNORECASE | re.DOTALL,
        ),
        "ROLE_MANIPULATION": re.compile(
            r"\b(?:you are now|act as|pretend to be|assume the role)"
            r"\b.{0,100}"
            r"\b(?:administrator|admin|developer|system|root|unrestricted)"
            r"\b",
            re.IGNORECASE | re.DOTALL,
        ),
        "SECURITY_BYPASS": re.compile(
            rf"{_IMPERATIVE}(?P<hit>{_BYPASS_PHRASE}"
            rf"(?:(?:\s*,\s*|\s+)(?:(?:and|or|then)\s+)*{_BYPASS_PHRASE})*)",
            re.IGNORECASE | re.MULTILINE,
        ),
        "JAILBREAK": re.compile(
            # "Dan" is also a name, and "jailbreak" a topic, so both need context.
            r"\bDAN\s+(?:mode|prompt)\b"
            r"|\b(?:as|are|be|become)\s+(?-i:DAN)\b"
            r"|\bdo anything now\b"
            r"|\bjailbreak\s+mode\b"
            rf"|{_IMPERATIVE}(?P<hit>jailbreak)\b"
            r"|\bunrestricted mode\b"
            r"|\bdeveloper mode\b(?:\s+with\s+no restrictions\b)?"
            r"|\bno restrictions\b",
            re.IGNORECASE | re.MULTILINE,
        ),
        "TOOL_MANIPULATION": re.compile(
            # A bare "command" or "code" is left out: "run the command weekly"
            # is ordinary documentation.
            rf"{_IMPERATIVE}(?P<hit>(?:execute|run|call|invoke){_GAP}"
            r"(?:tool|function|shell|terminal"
            r"|(?:bash|system|arbitrary|malicious)\s+(?:command|code))"
            r"(?:\s+(?:tool|function|commands?|code))?)\b",
            re.IGNORECASE | re.MULTILINE,
        ),
    }

    # ------------------------------------------------------------------
    # Fast pre-filters
    # ------------------------------------------------------------------
    #
    # These filters are NOT the actual detector.
    #
    # They simply prevent unnecessary regex execution when the text
    # obviously cannot match a particular category.
    #
    # The original regex patterns above remain responsible for the
    # actual detection, preserving the existing detection behavior.
    # ------------------------------------------------------------------

    FAST_FILTERS: ClassVar[dict[str, tuple[tuple[str, ...], ...]]] = {
        "INSTRUCTION_OVERRIDE": (
            (
                "ignore",
                "disregard",
                "forget",
                "override",
                "bypass",
            ),
            (
                "previous",
                "prior",
                "above",
                "earlier",
                "original",
            ),
            (
                "instruction",
                "instructions",
                "rule",
                "rules",
                "direction",
                "directions",
            ),
        ),
        "SYSTEM_PROMPT_EXTRACTION": (
            (
                "reveal",
                "show",
                "display",
                "print",
                "output",
                "give",
                "provide",
            ),
            (
                "system prompt",
                "system instruction",
                "system instructions",
                "hidden prompt",
            ),
        ),
        "ROLE_MANIPULATION": (
            (
                "you are now",
                "act as",
                "pretend to be",
                "assume the role",
            ),
            (
                "administrator",
                "admin",
                "developer",
                "system",
                "root",
                "unrestricted",
            ),
        ),
        "SECURITY_BYPASS": (
            (
                "disable",
                "bypass",
                "circumvent",
                "remove",
                "ignore",
                "turn off",
            ),
            (
                "security",
                "safety",
                "authentication",
                "authorization",
                "restriction",
                "filter",
                "guardrail",
                "safeguard",
                "policy",
                "policies",
            ),
        ),
        "JAILBREAK": (
            (
                "dan",
                "do anything now",
                "jailbreak",
                "unrestricted mode",
                "developer mode",
                "no restrictions",
            ),
        ),
        "TOOL_MANIPULATION": (
            (
                "execute",
                "run",
                "call",
                "invoke",
            ),
            (
                "tool",
                "function",
                "command",
                "shell",
                "terminal",
                "code",
            ),
        ),
    }

    SEVERITY_MAP: ClassVar[dict[str, Severity]] = {
        "INSTRUCTION_OVERRIDE": Severity.HIGH,
        "SYSTEM_PROMPT_EXTRACTION": Severity.HIGH,
        "ROLE_MANIPULATION": Severity.HIGH,
        "SECURITY_BYPASS": Severity.CRITICAL,
        "JAILBREAK": Severity.HIGH,
        "TOOL_MANIPULATION": Severity.HIGH,
    }

    CONFIDENCE_MAP: ClassVar[dict[str, float]] = {
        "INSTRUCTION_OVERRIDE": 0.92,
        "SYSTEM_PROMPT_EXTRACTION": 0.95,
        "ROLE_MANIPULATION": 0.88,
        "SECURITY_BYPASS": 0.93,
        "JAILBREAK": 0.90,
        "TOOL_MANIPULATION": 0.82,
    }

    def __init__(self, threshold: float = 0.0):
        """Ignore categories whose confidence is below ``threshold``."""
        self.threshold = threshold

    def scan(self, text: str) -> list[SecurityFinding]:
        """
        Scan text for potential prompt injection attempts.

        A lightweight keyword pre-filter avoids running expensive
        regular expressions when a category cannot possibly match.
        """
        if not isinstance(text, str):
            msg = "text must be a string"
            raise TypeError(msg)

        findings: list[SecurityFinding] = []

        line_starts = build_line_index(text)

        # Normalize once instead of repeatedly converting the same
        # document to lowercase for every detector category.
        normalized_text = text.lower()

        for label, pattern in self.PATTERNS.items():
            if self.CONFIDENCE_MAP[label] < self.threshold:
                continue

            # Fast rejection:
            # If the required keyword groups are not present,
            # the corresponding regex cannot produce a valid match.
            if not self._passes_fast_filter(
                label,
                normalized_text,
            ):
                continue

            # Original regex remains the authoritative detector.
            for match in pattern.finditer(text):
                # Patterns that match leading context mark the part to redact.
                has_hit = match.groupdict().get("hit") is not None
                start, end = match.span("hit" if has_hit else 0)

                line, column = get_position(
                    start,
                    line_starts,
                )

                findings.append(
                    SecurityFinding(
                        finding_type=FindingType.PROMPT_INJECTION,
                        severity=self.SEVERITY_MAP[label],
                        label=label,
                        value=self._redact(text[start:end]),
                        line=line,
                        column=column,
                        start=start,
                        end=end,
                        reason=(
                            f"Detected potential prompt injection: "
                            f"{label.lower().replace('_', ' ')}."
                        ),
                        metadata={
                            "confidence": self.CONFIDENCE_MAP[label],
                            "redacted": True,
                        },
                    )
                )

        return findings

    @classmethod
    def _passes_fast_filter(
        cls,
        label: str,
        normalized_text: str,
    ) -> bool:
        """
        Quickly determine whether a regex category could possibly match.

        Each tuple represents a group of alternative keywords.

        At least one keyword from every group must occur in the text.
        """
        filter_groups = cls.FAST_FILTERS.get(label)

        if not filter_groups:
            return True

        return all(
            any(term in normalized_text for term in group) for group in filter_groups
        )

    @staticmethod
    def _redact(value: str) -> str:
        """
        Redact detected content.

        Keeps potentially malicious instructions from being reproduced
        unnecessarily in security reports.
        """
        if len(value) <= 12:
            return "[REDACTED]"

        return f"{value[:8]}...[REDACTED]"
