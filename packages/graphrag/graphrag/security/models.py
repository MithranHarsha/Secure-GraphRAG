"""
Core data models for the SecurityGraphRAG framework.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class Severity(str, Enum):
    """Severity level of a security finding."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class FindingType(str, Enum):
    """Category of security finding."""

    PII = "PII"
    SECRET = "SECRET"
    PROMPT_INJECTION = "PROMPT_INJECTION"
    ENTITY = "ENTITY"


@dataclass
class SecurityFinding:
    """
    Represents a single security issue found in a document.
    """

    finding_type: FindingType
    severity: Severity
    label: str
    value: str

    line: Optional[int] = None
    column: Optional[int] = None
    start: Optional[int] = None
    end: Optional[int] = None

    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert finding into a serializable dictionary."""
        return {
            "finding_type": self.finding_type.value,
            "severity": self.severity.value,
            "label": self.label,
            "value": self.value,
            "line": self.line,
            "column": self.column,
            "start": self.start,
            "end": self.end,
            "reason": self.reason,
            "metadata": self.metadata,
        }


@dataclass
class SecurityReport:
    """
    Aggregated security findings for a document.
    """

    document_name: str
    findings: List[SecurityFinding] = field(default_factory=list)

    def add(self, finding: SecurityFinding) -> None:
        self.findings.append(finding)

    @property
    def total_findings(self) -> int:
        return len(self.findings)

    def findings_by_severity(self, severity: Severity) -> List[SecurityFinding]:
        return [
            finding
            for finding in self.findings
            if finding.severity == severity
        ]

    def findings_by_type(self, finding_type: FindingType) -> List[SecurityFinding]:
        return [
            finding
            for finding in self.findings
            if finding.finding_type == finding_type
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "document_name": self.document_name,
            "total_findings": self.total_findings,
            "findings": [finding.to_dict() for finding in self.findings],
        }