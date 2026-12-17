"""
Relationship security filtering for SecurityGraphRAG.

Filters relationships extracted from documents before they are stored
in the GraphRAG knowledge graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar


@dataclass
class RelationshipFilterResult:
    """Result of evaluating a relationship."""

    relationship: dict[str, Any]
    allowed: bool
    reason: str = ""


class RelationshipSecurityFilter:
    """
    Security filter for GraphRAG relationships.

    Relationships involving sensitive information or dangerous
    relationship types can be blocked before entering the graph.
    """

    DEFAULT_BLOCKED_RELATIONSHIPS: ClassVar[set[str]] = {
        "HAS_PASSWORD",
        "HAS_SECRET",
        "HAS_TOKEN",
        "HAS_API_KEY",
        "HAS_PRIVATE_KEY",
        "HAS_CREDENTIAL",
        "CONTAINS_SECRET",
        "EXPOSES_SECRET",
    }

    def __init__(
        self,
        blocked_relationships: list[str] | None = None,
    ):
        """
        Initialize the relationship security filter.

        Parameters
        ----------
        blocked_relationships : List[str] | None
            Relationship types that should be blocked.
            If omitted, the default sensitive relationships are used.
        """
        if blocked_relationships is None:
            self.blocked_relationships = self.DEFAULT_BLOCKED_RELATIONSHIPS.copy()
        else:
            self.blocked_relationships = {
                relationship.upper() for relationship in blocked_relationships
            }

    def evaluate(
        self,
        relationship: dict[str, Any],
    ) -> RelationshipFilterResult:
        """
        Evaluate a single relationship.

        Expected relationship structure:

        {
            "source": "Alice",
            "target": "secret123",
            "type": "HAS_PASSWORD"
        }
        """
        if not isinstance(relationship, dict):
            msg = "relationship must be a dictionary"
            raise TypeError(msg)

        relationship_type = str(relationship.get("type", "")).upper()

        if relationship_type in self.blocked_relationships:
            return RelationshipFilterResult(
                relationship=relationship,
                allowed=False,
                reason=(
                    f"Relationship type '{relationship_type}' "
                    "is blocked by the security policy."
                ),
            )

        return RelationshipFilterResult(
            relationship=relationship,
            allowed=True,
            reason="Relationship passed the security policy.",
        )

    def filter_relationships(
        self,
        relationships: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Return only relationships that pass the security policy."""
        if not isinstance(relationships, list):
            msg = "relationships must be a list"
            raise TypeError(msg)

        allowed_relationships = []

        for relationship in relationships:
            result = self.evaluate(relationship)

            if result.allowed:
                allowed_relationships.append(result.relationship)

        return allowed_relationships

    def get_blocked_relationships(
        self,
        relationships: list[dict[str, Any]],
    ) -> list[RelationshipFilterResult]:
        """Return detailed results for relationships blocked by the policy."""
        if not isinstance(relationships, list):
            msg = "relationships must be a list"
            raise TypeError(msg)

        blocked_relationships = []

        for relationship in relationships:
            result = self.evaluate(relationship)

            if not result.allowed:
                blocked_relationships.append(result)

        return blocked_relationships
