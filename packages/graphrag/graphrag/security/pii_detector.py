"""
PII detection for SecurityGraphRAG.

This module detects common forms of personally identifiable information
in text before it is processed or exposed by the GraphRAG pipeline.
"""

from __future__ import annotations

import re
from typing import List

from .base_detector import BaseDetector
from .models import FindingType, SecurityFinding, Severity


class PIIDetector(BaseDetector):
    """
    Detect personally identifiable information (PII) in text.

    Currently supported:
    - Email addresses
    - Phone numbers
    - Credit card numbers
    - IPv4 addresses

    Each detected item is returned as a SecurityFinding.
    """

    PATTERNS = {
        "EMAIL": re.compile(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        ),
        "PHONE": re.compile(
        r"(?<!\w)"
        r"(?:"
        r"\+91[\s.-]?\d{5}[\s.-]?\d{5}"
        r"|"
        r"\+?\d{1,3}[\s.-]?\(?\d{3,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}"
        r"|"
        r"\d{10}"
        r")"
        r"(?!\w)"
        ),
        "CREDIT_CARD": re.compile(
            r"\b(?:\d[ -]*?){13,19}\b"
        ),
        "IP_ADDRESS": re.compile(
            r"\b(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)"
            r"(?:\.(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)){3}\b"
        ),
    }

    SEVERITY_MAP = {
        "EMAIL": Severity.MEDIUM,
        "PHONE": Severity.MEDIUM,
        "CREDIT_CARD": Severity.HIGH,
        "IP_ADDRESS": Severity.LOW,
    }

    def scan(self, text: str) -> List[SecurityFinding]:
        """
        Scan text for personally identifiable information.

        Parameters
        ----------
        text : str
            Input text to scan.

        Returns
        -------
        List[SecurityFinding]
            List of detected PII findings.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        findings: List[SecurityFinding] = []

        for label, pattern in self.PATTERNS.items():
            for match in pattern.finditer(text):
                start = match.start()
                end = match.end()

                line, column = self._get_position(text, start)

                finding = SecurityFinding(
                    finding_type=FindingType.PII,
                    severity=self.SEVERITY_MAP[label],
                    label=label,
                    value=match.group(),
                    line=line,
                    column=column,
                    start=start,
                    end=end,
                    reason=f"Detected potential {label.lower().replace('_', ' ')}.",
                    metadata={
                        "confidence": self._get_confidence(label),
                    },
                )

                findings.append(finding)

        return findings

    @staticmethod
    def _get_position(text: str, position: int) -> tuple[int, int]:
        """
        Convert a character position into a 1-indexed line and column.
        """
        line = text.count("\n", 0, position) + 1

        last_newline = text.rfind("\n", 0, position)

        if last_newline == -1:
            column = position + 1
        else:
            column = position - last_newline

        return line, column

    @staticmethod
    def _get_confidence(label: str) -> float:
        """
        Return a baseline confidence score for each detection type.
        """
        confidence_map = {
            "EMAIL": 0.99,
            "PHONE": 0.85,
            "CREDIT_CARD": 0.90,
            "IP_ADDRESS": 0.95,
        }

        return confidence_map.get(label, 0.80)