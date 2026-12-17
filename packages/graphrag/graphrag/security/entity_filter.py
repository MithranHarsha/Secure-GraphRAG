"""
Entity security filtering for SecurityGraphRAG.

Filters entities extracted from documents before they are stored
in the GraphRAG knowledge graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar


@dataclass
class EntityFilterResult:
    """Result of evaluating an entity."""

    entity: dict[str, Any]
    allowed: bool
    reason: str = ""


class EntitySecurityFilter:
    """
    Security filter for GraphRAG entities.

    Entities with sensitive labels such as PASSWORD, SECRET, TOKEN,
    API_KEY, or PRIVATE_KEY can be blocked before entering the graph.
    """

    DEFAULT_BLOCKED_LABELS: ClassVar[set[str]] = {
        "PASSWORD",
        "SECRET",
        "TOKEN",
        "API_KEY",
        "JWT",
        "PRIVATE_KEY",
        "SESSION_ID",
        "ACCESS_KEY",
    }

    def __init__(self, blocked_labels: list[str] | None = None):
        """
        Initialize the entity security filter.

        Parameters
        ----------
        blocked_labels : List[str] | None
            Entity labels that should be blocked.
            If omitted, the default sensitive labels are used.
        """
        if blocked_labels is None:
            self.blocked_labels = self.DEFAULT_BLOCKED_LABELS.copy()
        else:
            self.blocked_labels = {label.upper() for label in blocked_labels}

    def evaluate(self, entity: dict[str, Any]) -> EntityFilterResult:
        """
        Evaluate a single entity.

        Expected entity structure:

        {
            "name": "example",
            "type": "PERSON"
        }
        """
        if not isinstance(entity, dict):
            msg = "entity must be a dictionary"
            raise TypeError(msg)

        entity_type = str(entity.get("type", "")).upper()

        if entity_type in self.blocked_labels:
            return EntityFilterResult(
                entity=entity,
                allowed=False,
                reason=(
                    f"Entity type '{entity_type}' is blocked by the security policy."
                ),
            )

        return EntityFilterResult(
            entity=entity,
            allowed=True,
            reason="Entity passed the security policy.",
        )

    def filter_entities(
        self,
        entities: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return only entities that pass the security policy."""
        if not isinstance(entities, list):
            msg = "entities must be a list"
            raise TypeError(msg)

        allowed_entities = []

        for entity in entities:
            result = self.evaluate(entity)

            if result.allowed:
                allowed_entities.append(result.entity)

        return allowed_entities

    def get_blocked_entities(
        self,
        entities: list[dict[str, Any]],
    ) -> list[EntityFilterResult]:
        """Return detailed results for entities blocked by the policy."""
        if not isinstance(entities, list):
            msg = "entities must be a list"
            raise TypeError(msg)

        blocked_entities = []

        for entity in entities:
            result = self.evaluate(entity)

            if not result.allowed:
                blocked_entities.append(result)

        return blocked_entities
