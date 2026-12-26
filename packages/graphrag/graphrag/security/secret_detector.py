"""
Secret detection for SecurityGraphRAG.

Detects credentials, API keys, tokens, and private keys that may
accidentally be ingested into the GraphRAG knowledge base.
"""

from __future__ import annotations

import re
from typing import ClassVar

from .base_detector import BaseDetector
from .models import FindingType, SecurityFinding, Severity
from .position_utils import build_line_index, get_position


class SecretDetector(BaseDetector):
    """
    Detect potentially exposed secrets in text.

    Supported secret categories:
    - AWS access keys
    - GitHub tokens
    - OpenAI and Anthropic API keys
    - Google API keys
    - Bearer tokens
    - JWTs
    - Private keys (the whole block, not only its header)
    - Credentials assigned to a name, such as ``password = hunter2``
    """

    PATTERNS: ClassVar[dict[str, re.Pattern[str]]] = {
        "AWS_ACCESS_KEY": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
        "GITHUB_TOKEN": re.compile(
            r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b"
            r"|github_pat_[A-Za-z0-9_]{22,})"
        ),
        "OPENAI_API_KEY": re.compile(
            r"\bsk-(?:(?:proj|svcacct|admin)-[A-Za-z0-9_-]{20,}"
            r"|[A-Za-z0-9]{20,}\b)"
        ),
        "ANTHROPIC_API_KEY": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
        "GOOGLE_API_KEY": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
        "BEARER_TOKEN": re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b"),
        "JWT": re.compile(
            r"\beyJ[A-Za-z0-9_-]+\."
            r"eyJ[A-Za-z0-9_-]+\."
            r"[A-Za-z0-9_-]+\b"
        ),
        "PRIVATE_KEY": re.compile(
            r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"
            # Up to the END line, or the base64 that follows if it is missing.
            # Line breaks may be escaped, as in JSON service account files.
            r"(?:(?:(?!-----BEGIN)[\s\S]){0,20000}?"
            r"-----END (?:[A-Z0-9]+ )*PRIVATE KEY(?: BLOCK)?-----"
            r"|(?:(?:\s|\\[rn])+[A-Za-z0-9+/=]{16,})*)"
        ),
        # The value must contain a digit. That misses some weak passwords but
        # leaves prose such as "password: must be changed" alone.
        "CREDENTIAL_ASSIGNMENT": re.compile(
            r"(?:password|passwd|pwd|passphrase|(?:secret|private)[_-]?key"
            r"|client[_-]?secret|api[_-]?key|(?:access|auth|refresh)[_-]?token"
            r"|secret[_-]?access[_-]?key)"
            r"[\"']?\s*(?::=|=>|[:=])\s*[\"'`]?"
            r"(?![$<{%*])(?P<secret>(?=[^\s\"'`,;<>(){}]*\d)"
            r"[^\s\"'`,;<>(){}]{6,})(?![(])",
            re.IGNORECASE,
        ),
    }

    # Cheap literal checks performed before executing the corresponding
    # regular expression. These checks only reject categories that
    # definitely cannot match.
    FAST_FILTERS: ClassVar[dict[str, tuple[str, ...]]] = {
        "AWS_ACCESS_KEY": ("AKIA", "ASIA"),
        "GITHUB_TOKEN": (
            "ghp_",
            "gho_",
            "ghu_",
            "ghs_",
            "ghr_",
            "github_pat_",
        ),
        "OPENAI_API_KEY": ("sk-",),
        "ANTHROPIC_API_KEY": ("sk-ant-",),
        "GOOGLE_API_KEY": ("AIza",),
        "BEARER_TOKEN": ("bearer",),
        "JWT": ("eyJ",),
        "PRIVATE_KEY": ("-----BEGIN",),
        "CREDENTIAL_ASSIGNMENT": (
            "password",
            "passwd",
            "pwd",
            "passphrase",
            "key",
            "secret",
            "token",
        ),
    }

    SEVERITY_MAP: ClassVar[dict[str, Severity]] = {
        "AWS_ACCESS_KEY": Severity.CRITICAL,
        "GITHUB_TOKEN": Severity.CRITICAL,
        "OPENAI_API_KEY": Severity.CRITICAL,
        "ANTHROPIC_API_KEY": Severity.CRITICAL,
        "GOOGLE_API_KEY": Severity.CRITICAL,
        "BEARER_TOKEN": Severity.HIGH,
        "JWT": Severity.HIGH,
        "PRIVATE_KEY": Severity.CRITICAL,
        "CREDENTIAL_ASSIGNMENT": Severity.HIGH,
    }

    CONFIDENCE_MAP: ClassVar[dict[str, float]] = {
        "AWS_ACCESS_KEY": 0.99,
        "GITHUB_TOKEN": 0.98,
        "OPENAI_API_KEY": 0.90,
        "ANTHROPIC_API_KEY": 0.98,
        "GOOGLE_API_KEY": 0.98,
        "BEARER_TOKEN": 0.85,
        "JWT": 0.98,
        "PRIVATE_KEY": 0.99,
        "CREDENTIAL_ASSIGNMENT": 0.80,
    }

    def scan(self, text: str) -> list[SecurityFinding]:
        """
        Scan text for potentially exposed secrets.

        A lightweight literal pre-filter avoids running regexes for
        secret categories whose identifying prefix is absent.
        """
        if not isinstance(text, str):
            msg = "text must be a string"
            raise TypeError(msg)

        findings: list[SecurityFinding] = []

        line_starts = build_line_index(text)

        # Lowercase once for case-insensitive fast checks.
        normalized_text = text.lower()

        for label, pattern in self.PATTERNS.items():
            if not self._passes_fast_filter(
                label,
                normalized_text,
            ):
                continue

            for match in pattern.finditer(text):
                is_assignment = label == "CREDENTIAL_ASSIGNMENT"
                start, end = match.span("secret" if is_assignment else 0)

                # "API_KEY=sk-..." is already reported as that specific key.
                if is_assignment and any(
                    finding.start <= start and end <= finding.end
                    for finding in findings
                    if finding.start is not None and finding.end is not None
                ):
                    continue

                line, column = get_position(
                    start,
                    line_starts,
                )

                findings.append(
                    SecurityFinding(
                        finding_type=FindingType.SECRET,
                        severity=self.SEVERITY_MAP[label],
                        label=label,
                        # A prefix would give away much of a short password.
                        value="[REDACTED]"
                        if is_assignment
                        else self._redact(match.group()),
                        line=line,
                        column=column,
                        start=start,
                        end=end,
                        reason=(
                            f"Detected potential {label.lower().replace('_', ' ')}."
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
        """Quickly determine whether a secret category could possibly match."""
        indicators = cls.FAST_FILTERS.get(label)

        if not indicators:
            return True

        return any(indicator.lower() in normalized_text for indicator in indicators)

    @staticmethod
    def _redact(value: str) -> str:
        """
        Never expose the complete secret in a SecurityFinding.

        Keep only a small prefix so that the finding can still be
        identified during debugging.
        """
        if len(value) <= 8:
            return "[REDACTED]"

        return f"{value[:4]}...[REDACTED]"
