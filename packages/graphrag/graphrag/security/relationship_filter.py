"""
Relationship security filtering for SecurityGraphRAG.

Filters relationships extracted from documents before they are stored
in the GraphRAG knowledge graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class RelationshipFilterResult:
    """
    Result of evaluating a relationship.
    """

    relationship: Dict[str, Any]
    allowed: bool
    reason: str = ""


class RelationshipSecurityFilter:
    """
    Security filter for GraphRAG relationships.

    Relationships involving sensitive information or dangerous
    relationship types can be blocked before entering the graph.
    """

    DEFAULT_BLOCKED_RELATIONSHIPS = {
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
        blocked_relationships: List[str] | None = None,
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
            self.blocked_relationships = (
                self.DEFAULT_BLOCKED_RELATIONSHIPS.copy()
            )
        else:
            self.blocked_relationships = {
                relationship.upper()
                for relationship in blocked_relationships
            }

    def evaluate(
        self,
        relationship: Dict[str, Any],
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
            raise TypeError("relationship must be a dictionary")

        relationship_type = str(
            relationship.get("type", "")
        ).upper()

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
        relationships: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Return only relationships that pass the security policy.
        """

        if not isinstance(relationships, list):
            raise TypeError("relationships must be a list")

        allowed_relationships = []

        for relationship in relationships:
            result = self.evaluate(relationship)

            if result.allowed:
                allowed_relationships.append(result.relationship)

        return allowed_relationships

    def get_blocked_relationships(
        self,
        relationships: List[Dict[str, Any]],
    ) -> List[RelationshipFilterResult]:
        """
        Return detailed results for relationships blocked
        by the security policy.
        """

        if not isinstance(relationships, list):
            raise TypeError("relationships must be a list")

        blocked_relationships = []

        for relationship in relationships:
            result = self.evaluate(relationship)

            if not result.allowed:
                blocked_relationships.append(result)

        return blocked_relationships