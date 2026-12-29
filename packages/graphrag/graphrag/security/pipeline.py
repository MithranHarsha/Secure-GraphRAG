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

from .config import SecurityConfig
from .document_guard import DocumentSecurityGuard
from .models import SecurityFinding, SecurityReport
from .pii_detector import PIIDetector
from .prompt_injection_detector import PromptInjectionDetector
from .risk_engine import RiskAssessment, RiskAssessmentEngine
from .secret_detector import SecretDetector


@dataclass
class SecurityPipelineResult:
    """
    Result returned by the SecurityPipeline.

    Attributes
    ----------
    report:
        Findings for reporting, most severe first, capped at
        ``max_findings_per_document``.
    assessment:
        Overall risk assessment and recommended action.
    findings:
        Every finding, uncapped. Use these for redaction.
    """

    report: SecurityReport
    assessment: RiskAssessment

    findings: list[SecurityFinding]

    @property
    def action(self) -> str:
        """The recommended security action."""
        return self.assessment.action

    @property
    def risk_level(self):
        """The overall risk level."""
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
        config: SecurityConfig | None = None,
    ):
        self.config = config or SecurityConfig()

        self.document_guard = DocumentSecurityGuard(
            config=self.config,
        )

        self.pii_detector = PIIDetector() if self.config.enable_pii_detection else None

        self.secret_detector = (
            SecretDetector() if self.config.enable_secret_detection else None
        )

        self.prompt_injection_detector = (
            PromptInjectionDetector(self.config.prompt_injection_threshold)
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
        # Only the text is checked here. Titles are free-form (a CSV row is
        # titled "file.csv (0)"), and empty text is simply free of findings.
        self.document_guard.validate_text(text)

        findings: list[SecurityFinding] = []

        if self.pii_detector is not None:
            findings.extend(self.pii_detector.scan(text))

        if self.secret_detector is not None:
            findings.extend(self.secret_detector.scan(text))

        if self.prompt_injection_detector is not None:
            findings.extend(self.prompt_injection_detector.scan(text))

        assessment = self.risk_engine.assess(findings)

        # Cap only the report. Dropping findings before redaction would let
        # the secrets past the cap through.
        reported = sorted(
            findings,
            key=lambda finding: self.risk_engine.SEVERITY_WEIGHTS[finding.severity],
            reverse=True,
        )[: self.config.max_findings_per_document]
        report = SecurityReport(document_name=document_name, findings=reported)

        return SecurityPipelineResult(
            report=report,
            assessment=assessment,
            findings=findings,
        )


def merged_spans(findings: list[SecurityFinding]) -> list[tuple[int, int]]:
    """Return the text spans covered by findings, with overlaps merged."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(
        (finding.start, finding.end)
        for finding in findings
        if finding.start is not None and finding.end is not None
    ):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def sanitize_text(text: str, findings: list[SecurityFinding]) -> str:
    """
    Redact flagged spans out of text.

    Each span is replaced by a fixed placeholder. Overlapping spans are
    merged first, and spans are applied back-to-front so that earlier
    offsets stay valid as later spans are replaced.
    """
    for start, end in reversed(merged_spans(findings)):
        text = text[:start] + "[REDACTED]" + text[end:]

    return text
