"""Core data models for the SecurityGraphRAG framework."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """Severity level of a security finding."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class FindingType(str, Enum):
    """Category of security finding."""

    PII = "PII"
    SECRET = "SECRET"  # noqa: S105
    PROMPT_INJECTION = "PROMPT_INJECTION"
    ENTITY = "ENTITY"


@dataclass
class SecurityFinding:
    """Represents a single security issue found in a document."""

    finding_type: FindingType
    severity: Severity
    label: str
    value: str

    line: int | None = None
    column: int | None = None
    start: int | None = None
    end: int | None = None

    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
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
    """Aggregated security findings for a document."""

    document_name: str
    findings: list[SecurityFinding] = field(default_factory=list)

    def add(self, finding: SecurityFinding) -> None:
        """Add a finding to the report."""
        self.findings.append(finding)

    @property
    def total_findings(self) -> int:
        """Number of findings in the report."""
        return len(self.findings)

    def findings_by_severity(self, severity: Severity) -> list[SecurityFinding]:
        """Return the findings with the given severity."""
        return [finding for finding in self.findings if finding.severity == severity]

    def findings_by_type(self, finding_type: FindingType) -> list[SecurityFinding]:
        """Return the findings of the given type."""
        return [
            finding for finding in self.findings if finding.finding_type == finding_type
        ]

    def to_dict(self) -> dict[str, Any]:
        """Convert the report into a serializable dictionary."""
        return {
            "document_name": self.document_name,
            "total_findings": self.total_findings,
            "findings": [finding.to_dict() for finding in self.findings],
        }
