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

    # Cheap indicators used before running the expensive regexes.
    #
    # These do NOT perform detection themselves.
    # They only decide which regexes are worth running.
    FAST_FILTERS = {
        "EMAIL": (
            ("@",),
            (".",),
        ),

        "PHONE": (
            (
                "0",
                "1",
                "2",
                "3",
                "4",
                "5",
                "6",
                "7",
                "8",
                "9",
            ),
        ),

        "CREDIT_CARD": (
            (
                "0",
                "1",
                "2",
                "3",
                "4",
                "5",
                "6",
                "7",
                "8",
                "9",
            ),
        ),

        "IP_ADDRESS": (
            (".",),
        ),
    }

    SEVERITY_MAP = {
        "EMAIL": Severity.MEDIUM,
        "PHONE": Severity.MEDIUM,
        "CREDIT_CARD": Severity.HIGH,
        "IP_ADDRESS": Severity.LOW,
    }

    CONFIDENCE_MAP = {
        "EMAIL": 0.99,
        "PHONE": 0.85,
        "CREDIT_CARD": 0.90,
        "IP_ADDRESS": 0.95,
    }

    def scan(self, text: str) -> List[SecurityFinding]:
        """
        Scan text for personally identifiable information.

        A lightweight pre-filter avoids unnecessary regex searches
        when the input clearly cannot contain a particular category.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        findings: List[SecurityFinding] = []

        for label, pattern in self.PATTERNS.items():

            # Skip expensive regex evaluation when the text does not
            # contain the basic characters required by the category.
            if not self._passes_fast_filter(label, text):
                continue

            for match in pattern.finditer(text):
                start = match.start()
                end = match.end()

                line, column = self._get_position(
                    text,
                    start,
                )

                findings.append(
                    SecurityFinding(
                        finding_type=FindingType.PII,
                        severity=self.SEVERITY_MAP[label],
                        label=label,
                        value=match.group(),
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
                        },
                    )
                )

        return findings

    @classmethod
    def _passes_fast_filter(
        cls,
        label: str,
        text: str,
    ) -> bool:
        """
        Quickly determine whether a PII category could possibly match.

        Each group contains alternative indicators.

        At least one indicator from every group must be present.
        """

        filter_groups = cls.FAST_FILTERS.get(label)

        if not filter_groups:
            return True

        return all(
            any(
                indicator in text
                for indicator in group
            )
            for group in filter_groups
        )

    @staticmethod
    def _get_position(
        text: str,
        position: int,
    ) -> tuple[int, int]:
        """
        Convert a character position into a 1-indexed line/column.
        """

        line = text.count(
            "\n",
            0,
            position,
        ) + 1

        last_newline = text.rfind(
            "\n",
            0,
            position,
        )

        if last_newline == -1:
            column = position + 1
        else:
            column = position - last_newline

        return line, column