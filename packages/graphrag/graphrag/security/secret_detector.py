"""
Secret detection for SecurityGraphRAG.

Detects credentials, API keys, tokens, and private keys that may
accidentally be ingested into the GraphRAG knowledge base.
"""

from __future__ import annotations

import re
from typing import List

from .base_detector import BaseDetector
from .models import FindingType, SecurityFinding, Severity
from .position_utils import build_line_index, get_position


class SecretDetector(BaseDetector):
    """
    Detect potentially exposed secrets in text.

    Supported secret categories:
    - AWS access keys
    - GitHub personal access tokens
    - OpenAI API keys
    - Google API keys
    - Bearer tokens
    - JWTs
    - Private keys
    """

    PATTERNS = {
        "AWS_ACCESS_KEY": re.compile(
            r"\bAKIA[0-9A-Z]{16}\b"
        ),

        "GITHUB_TOKEN": re.compile(
            r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b"
        ),

        "OPENAI_API_KEY": re.compile(
            r"\bsk-[A-Za-z0-9]{20,}\b"
        ),

        "GOOGLE_API_KEY": re.compile(
            r"\bAIza[0-9A-Za-z_-]{35}\b"
        ),

        "BEARER_TOKEN": re.compile(
            r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{20,}\b"
        ),

        "JWT": re.compile(
            r"\beyJ[A-Za-z0-9_-]+\."
            r"eyJ[A-Za-z0-9_-]+\."
            r"[A-Za-z0-9_-]+\b"
        ),

        "PRIVATE_KEY": re.compile(
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----"
        ),
    }

    # Cheap literal checks performed before executing the corresponding
    # regular expression. These checks only reject categories that
    # definitely cannot match.
    FAST_FILTERS = {
        "AWS_ACCESS_KEY": ("AKIA",),

        "GITHUB_TOKEN": (
            "ghp_",
            "gho_",
            "ghu_",
            "ghs_",
            "ghr_",
        ),

        "OPENAI_API_KEY": ("sk-",),

        "GOOGLE_API_KEY": ("AIza",),

        "BEARER_TOKEN": ("bearer",),

        "JWT": ("eyJ",),

        "PRIVATE_KEY": ("-----BEGIN",),
    }

    SEVERITY_MAP = {
        "AWS_ACCESS_KEY": Severity.CRITICAL,
        "GITHUB_TOKEN": Severity.CRITICAL,
        "OPENAI_API_KEY": Severity.CRITICAL,
        "GOOGLE_API_KEY": Severity.CRITICAL,
        "BEARER_TOKEN": Severity.HIGH,
        "JWT": Severity.HIGH,
        "PRIVATE_KEY": Severity.CRITICAL,
    }

    CONFIDENCE_MAP = {
        "AWS_ACCESS_KEY": 0.99,
        "GITHUB_TOKEN": 0.98,
        "OPENAI_API_KEY": 0.90,
        "GOOGLE_API_KEY": 0.98,
        "BEARER_TOKEN": 0.85,
        "JWT": 0.98,
        "PRIVATE_KEY": 0.99,
    }

    def scan(self, text: str) -> List[SecurityFinding]:
        """
        Scan text for potentially exposed secrets.

        A lightweight literal pre-filter avoids running regexes for
        secret categories whose identifying prefix is absent.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        findings: List[SecurityFinding] = []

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
                start = match.start()
                end = match.end()

                line, column = get_position(
                    start,
                    line_starts,
                )

                findings.append(
                    SecurityFinding(
                        finding_type=FindingType.SECRET,
                        severity=self.SEVERITY_MAP[label],
                        label=label,
                        value=self._redact(match.group()),
                        line=line,
                        column=column,
                        start=start,
                        end=end,
                        reason=(
                            f"Detected potential "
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
        Quickly determine whether a secret category could possibly match.
        """

        indicators = cls.FAST_FILTERS.get(label)

        if not indicators:
            return True

        return any(
            indicator.lower() in normalized_text
            for indicator in indicators
        )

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