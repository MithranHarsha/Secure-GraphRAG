"""
Entity security filtering for SecurityGraphRAG.

Filters entities extracted from documents before they are stored
in the GraphRAG knowledge graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class EntityFilterResult:
    """
    Result of evaluating an entity.
    """

    entity: Dict[str, Any]
    allowed: bool
    reason: str = ""


class EntitySecurityFilter:
    """
    Security filter for GraphRAG entities.

    Entities with sensitive labels such as PASSWORD, SECRET, TOKEN,
    API_KEY, or PRIVATE_KEY can be blocked before entering the graph.
    """

    DEFAULT_BLOCKED_LABELS = {
        "PASSWORD",
        "SECRET",
        "TOKEN",
        "API_KEY",
        "JWT",
        "PRIVATE_KEY",
        "SESSION_ID",
        "ACCESS_KEY",
    }

    def __init__(self, blocked_labels: List[str] | None = None):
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
            self.blocked_labels = {
                label.upper()
                for label in blocked_labels
            }

    def evaluate(self, entity: Dict[str, Any]) -> EntityFilterResult:
        """
        Evaluate a single entity.

        Expected entity structure:

        {
            "name": "example",
            "type": "PERSON"
        }
        """

        if not isinstance(entity, dict):
            raise TypeError("entity must be a dictionary")

        entity_type = str(
            entity.get("type", "")
        ).upper()

        entity_name = str(
            entity.get("name", "")
        )

        if entity_type in self.blocked_labels:
            return EntityFilterResult(
                entity=entity,
                allowed=False,
                reason=(
                    f"Entity type '{entity_type}' is blocked "
                    "by the security policy."
                ),
            )

        return EntityFilterResult(
            entity=entity,
            allowed=True,
            reason="Entity passed the security policy.",
        )

    def filter_entities(
        self,
        entities: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Return only entities that pass the security policy.
        """

        if not isinstance(entities, list):
            raise TypeError("entities must be a list")

        allowed_entities = []

        for entity in entities:
            result = self.evaluate(entity)

            if result.allowed:
                allowed_entities.append(result.entity)

        return allowed_entities

    def get_blocked_entities(
        self,
        entities: List[Dict[str, Any]],
    ) -> List[EntityFilterResult]:
        """
        Return detailed results for entities blocked by the policy.
        """

        if not isinstance(entities, list):
            raise TypeError("entities must be a list")

        blocked_entities = []

        for entity in entities:
            result = self.evaluate(entity)

            if not result.allowed:
                blocked_entities.append(result)

        return blocked_entities