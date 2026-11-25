"""
Risk assessment engine for SecurityGraphRAG.

Aggregates security findings and determines the overall risk level
and recommended security action.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .models import SecurityFinding, Severity


class RiskAction:
    """Actions that can be taken based on the assessed risk."""

    ALLOW = "ALLOW"
    LOG = "LOG"
    SANITIZE = "SANITIZE"
    BLOCK = "BLOCK"


@dataclass
class RiskAssessment:
    """
    Result produced by the risk assessment engine.
    """

    risk_level: Severity
    action: str
    finding_count: int
    critical_count: int
    high_count: int
    medium_count: int
    low_count: int
    risk_score: int


class RiskAssessmentEngine:
    """
    Aggregates security findings into an overall risk assessment.

    The highest-severity finding establishes the baseline risk,
    while the total number and severity of findings contribute
    to the overall risk score.
    """

    SEVERITY_WEIGHTS = {
        Severity.LOW: 1,
        Severity.MEDIUM: 3,
        Severity.HIGH: 7,
        Severity.CRITICAL: 10,
    }

    ACTIONS = {
        Severity.LOW: RiskAction.ALLOW,
        Severity.MEDIUM: RiskAction.LOG,
        Severity.HIGH: RiskAction.SANITIZE,
        Severity.CRITICAL: RiskAction.BLOCK,
    }

    def assess(
        self,
        findings: List[SecurityFinding],
    ) -> RiskAssessment:
        """
        Assess the overall risk represented by a collection
        of security findings.
        """

        if not isinstance(findings, list):
            raise TypeError("findings must be a list")

        if not findings:
            return RiskAssessment(
                risk_level=Severity.LOW,
                action=RiskAction.ALLOW,
                finding_count=0,
                critical_count=0,
                high_count=0,
                medium_count=0,
                low_count=0,
                risk_score=0,
            )

        critical_count = sum(
            finding.severity == Severity.CRITICAL
            for finding in findings
        )

        high_count = sum(
            finding.severity == Severity.HIGH
            for finding in findings
        )

        medium_count = sum(
            finding.severity == Severity.MEDIUM
            for finding in findings
        )

        low_count = sum(
            finding.severity == Severity.LOW
            for finding in findings
        )

        risk_score = sum(
            self.SEVERITY_WEIGHTS.get(
                finding.severity,
                0,
            )
            for finding in findings
        )

        highest_severity = max(
            (
                finding.severity
                for finding in findings
            ),
            key=self._severity_rank,
        )

        return RiskAssessment(
            risk_level=highest_severity,
            action=self.ACTIONS[highest_severity],
            finding_count=len(findings),
            critical_count=critical_count,
            high_count=high_count,
            medium_count=medium_count,
            low_count=low_count,
            risk_score=risk_score,
        )

    @staticmethod
    def _severity_rank(severity: Severity) -> int:
        """Return a numeric ranking for severity levels."""

        ranking = {
            Severity.LOW: 1,
            Severity.MEDIUM: 2,
            Severity.HIGH: 3,
            Severity.CRITICAL: 4,
        }

        return ranking.get(severity, 0)