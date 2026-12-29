"""Defenses that filter graph nodes, to compare with trust scoring.

Trust scoring decides which text to distrust first, then removes what that text
added to each node. The obvious alternative scores and drops whole nodes. Both
versions here use the same text unit scores, so they differ only in that choice.
"""

from __future__ import annotations

import statistics
from dataclasses import replace
from typing import TYPE_CHECKING

from graphrag.security import LocalSearchTables, prune_text_units

if TYPE_CHECKING:
    import pandas as pd


def drop_nodes(tables: LocalSearchTables, titles: set[str]) -> LocalSearchTables:
    """Remove nodes, their relationships, and the reports that describe them."""
    entities, relationships = tables.entities, tables.relationships
    dropped = entities["title"].isin(titles)
    dropped_ids = set(entities["id"][dropped])
    described = {
        community
        for community, entity_ids in zip(
            tables.communities["community"],
            tables.communities["entity_ids"],
            strict=True,
        )
        if dropped_ids & set(entity_ids)
    }
    reports = tables.community_reports
    return replace(
        tables,
        entities=entities[~dropped],
        relationships=relationships[
            ~(
                relationships["source"].isin(titles)
                | relationships["target"].isin(titles)
            )
        ],
        community_reports=reports[~reports["community"].isin(described)],
    )


def filter_by_node_score(
    tables: LocalSearchTables, trust: pd.Series, threshold: float
) -> LocalSearchTables:
    """Drop nodes whose supporting text units score low on average.

    A node with both good and bad support keeps its blended description.
    """
    scores = trust.to_dict()
    return drop_nodes(
        tables,
        {
            title
            for title, units in zip(
                tables.entities["title"], tables.entities["text_unit_ids"], strict=True
            )
            if statistics.mean(scores[unit] for unit in units) < threshold
        },
    )


def drop_touched_nodes(
    tables: LocalSearchTables, distrusted: set[str]
) -> LocalSearchTables:
    """Remove distrusted text, and every node it touched instead of rebuilding it."""
    pruned, stats = prune_text_units(tables, distrusted)
    return drop_nodes(pruned, set(stats.entities_rebuilt))
