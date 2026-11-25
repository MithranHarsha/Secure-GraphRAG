"""
Central security pipeline for SecurityGraphRAG.

The SecurityPipeline orchestrates the text-based security detectors,
aggregates their findings, and produces a unified risk assessment.

Graph entity and relationship filtering are intentionally handled
separately because they operate on graph structures rather than raw
document text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from .config import SecurityConfig
from .models import SecurityFinding, SecurityReport
from .pii_detector import PIIDetector
from .prompt_injection_detector import PromptInjectionDetector
from .risk_engine import RiskAssessment, RiskAssessmentEngine
from .secret_detector import SecretDetector
from .document_guard import DocumentSecurityGuard


@dataclass
class SecurityPipelineResult:
    """
    Result returned by the SecurityPipeline.

    Attributes
    ----------
    report:
        Aggregated security findings.
    assessment:
        Overall risk assessment and recommended action.
    """

    report: SecurityReport
    assessment: RiskAssessment

    @property
    def findings(self) -> List[SecurityFinding]:
        """Return all findings produced by the pipeline."""
        return self.report.findings

    @property
    def action(self) -> str:
        """Return the recommended security action."""
        return self.assessment.action

    @property
    def risk_level(self):
        """Return the overall risk level."""
        return self.assessment.risk_level


class SecurityPipeline:
    """
    Central orchestration layer for SecurityGraphRAG text security.

    Enabled detectors are executed against the input document.
    Their findings are aggregated and passed to the risk assessment
    engine to produce a unified security decision.

    The pipeline currently performs detection and risk assessment.
    Actual sanitization, document ingestion blocking, and graph
    filtering are integrated in later Phase 4 stages.
    """

    def __init__(
        self,
        config: Optional[SecurityConfig] = None,
    ):
        self.config = config or SecurityConfig()

        self.document_guard = DocumentSecurityGuard(
            config=self.config,
        )

        self.pii_detector = (
            PIIDetector()
            if self.config.enable_pii_detection
            else None
        )

        self.secret_detector = (
            SecretDetector()
            if self.config.enable_secret_detection
            else None
        )

        self.prompt_injection_detector = (
            PromptInjectionDetector()
            if self.config.enable_prompt_injection_detection
            else None
        )

        self.risk_engine = RiskAssessmentEngine()

    def scan(
        self,
        text: str,
        document_name: str = "unknown",
    ) -> SecurityPipelineResult:
        """
        Scan a document and produce a unified security assessment.

        Parameters
        ----------
        text:
            Document text to inspect.
        document_name:
            Optional document identifier for the security report.

        Returns
        -------
        SecurityPipelineResult
            Aggregated findings and risk assessment.

        Raises
        ------
        TypeError
            If text is not a string.
        DocumentTooLargeError
            If the document exceeds the configured size limit.
        """

        document = self.document_guard.validate(
            text=text,
            document_name=document_name,
        )

        findings: List[SecurityFinding] = []

        if self.pii_detector is not None:
            findings.extend(
                self.pii_detector.scan(document.text)
            )

        if self.secret_detector is not None:
            findings.extend(
                self.secret_detector.scan(document.text)
            )

        if self.prompt_injection_detector is not None:
            findings.extend(
                self.prompt_injection_detector.scan(document.text)
            )

        if len(findings) > self.config.max_findings_per_document:
            findings = findings[
                : self.config.max_findings_per_document
            ]

        report = SecurityReport(
            document_name=document.document_name,
            findings=findings,
        )

        assessment = self.risk_engine.assess(
            findings
        )

        return SecurityPipelineResult(
            report=report,
            assessment=assessment,
        )


def sanitize_text(text: str, findings: List[SecurityFinding]) -> str:
    """
    Redact flagged spans out of text.

    Each finding with a known ``start``/``end`` offset is replaced by a
    fixed placeholder. Findings are applied back-to-front so that
    earlier offsets stay valid as later spans are replaced.
    """

    spans = sorted(
        (
            finding
            for finding in findings
            if finding.start is not None and finding.end is not None
        ),
        key=lambda finding: finding.start,
        reverse=True,
    )

    for finding in spans:
        text = text[: finding.start] + "[REDACTED]" + text[finding.end :]

    return text