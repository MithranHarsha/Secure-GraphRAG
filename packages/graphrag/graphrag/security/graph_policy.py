"""Decides which extracted entities and relationships may enter the graph."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .config import SecurityConfig
from .entity_filter import EntitySecurityFilter
from .pii_detector import PIIDetector
from .pipeline import sanitize_text
from .secret_detector import SecretDetector

if TYPE_CHECKING:
    from .models import SecurityFinding


class GraphSecurityPolicy:
    """
    Screen graph rows by entity type and by content.

    Entities are blocked when their type is blocked, or when their title or
    description contains PII or a secret. Relationships are blocked when they
    touch a blocked entity, name PII or a secret as an endpoint, or expose a
    secret in their description. Without the endpoint checks, a blocked
    entity's title would survive as a relationship's source or target.
    """

    def __init__(self, config: SecurityConfig | None = None):
        self.config = config or SecurityConfig()
        self.enabled = self.config.enable_entity_filtering
        self.blocked_titles: set[str] = set()
        self._entity_filter = EntitySecurityFilter(self.config.blocked_entity_labels)
        self._pii_detector = PIIDetector() if self.config.enable_pii_detection else None
        self._secret_detector = (
            SecretDetector() if self.config.enable_secret_detection else None
        )

    def is_blocked_type(self, entity: dict[str, Any]) -> bool:
        """Whether the entity's type is blocked."""
        return self.enabled and not self._entity_filter.evaluate(entity).allowed

    def entity_content_labels(self, entity: dict[str, Any]) -> list[str]:
        """Labels of the PII and secrets in the entity's title and description."""
        if not self.enabled:
            return []
        content = f"{entity.get('title') or ''} {entity.get('description') or ''}"
        return _labels(self._scan_pii(content) + self._scan_secrets(content))

    def relationship_block_reason(self, relationship: dict[str, Any]) -> str | None:
        """Explain why a relationship is blocked, or return None to allow it."""
        if not self.enabled:
            return None

        endpoints = [
            str(relationship.get("source") or ""),
            str(relationship.get("target") or ""),
        ]
        if any(endpoint in self.blocked_titles for endpoint in endpoints):
            return "it is connected to a blocked entity"

        for endpoint in endpoints:
            labels = _labels(self._scan_pii(endpoint) + self._scan_secrets(endpoint))
            if labels:
                return f"an endpoint contains {', '.join(labels)}"

        if self._scan_secrets(str(relationship.get("description") or "")):
            return "description exposes a secret"
        return None

    def redact(self, text: str) -> str:
        """Redact PII and secrets so that text is safe to log."""
        return sanitize_text(text, self._scan_pii(text) + self._scan_secrets(text))

    def _scan_pii(self, text: str) -> list[SecurityFinding]:
        return self._pii_detector.scan(text) if self._pii_detector else []

    def _scan_secrets(self, text: str) -> list[SecurityFinding]:
        return self._secret_detector.scan(text) if self._secret_detector else []


def _labels(findings: list[SecurityFinding]) -> list[str]:
    return sorted({finding.label for finding in findings})
