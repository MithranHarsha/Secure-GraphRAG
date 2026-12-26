# Copyright (C) 2026 Microsoft
# Licensed under the MIT License

"""A module containing run_workflow method definition."""

import logging
from collections import Counter
from typing import Any

import pandas as pd
from graphrag_storage.tables.table import Table

from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.data_model.row_transformers import (
    transform_entity_row,
    transform_relationship_row,
)
from graphrag.data_model.schemas import (
    ENTITIES_FINAL_COLUMNS,
    RELATIONSHIPS_FINAL_COLUMNS,
)
from graphrag.index.operations.finalize_entities import finalize_entities
from graphrag.index.operations.finalize_relationships import (
    finalize_relationships,
)
from graphrag.index.operations.snapshot_graphml import snapshot_graphml
from graphrag.index.typing.context import PipelineRunContext
from graphrag.index.typing.workflow import WorkflowFunctionOutput
from graphrag.security import GraphSecurityPolicy

logger = logging.getLogger(__name__)


async def run_workflow(
    config: GraphRagConfig,
    context: PipelineRunContext,
) -> WorkflowFunctionOutput:
    """All the steps to create the base entity graph."""
    logger.info("Workflow started: finalize_graph")

    async with (
        context.output_table_provider.open(
            "entities",
            transformer=transform_entity_row,
        ) as entities_table,
        context.output_table_provider.open(
            "relationships",
            transformer=transform_relationship_row,
        ) as relationships_table,
    ):
        result = await finalize_graph(
            entities_table,
            relationships_table,
            context.callbacks,
            GraphSecurityPolicy(config.security),
        )

    # Tables are only rewritten when at least one row is written. If every row
    # was blocked, replace the unfiltered table with an empty one.
    for name, columns in (
        ("entities", ENTITIES_FINAL_COLUMNS),
        ("relationships", RELATIONSHIPS_FINAL_COLUMNS),
    ):
        if not result[name]:
            await context.output_table_provider.write_dataframe(
                name, pd.DataFrame(columns=pd.Index(columns))
            )

    if config.snapshots.graphml:
        rels = await context.output_table_provider.read_dataframe("relationships")
        await snapshot_graphml(
            rels,
            name="graph",
            storage=context.output_storage,
        )

    logger.info("Workflow completed: finalize_graph")
    return WorkflowFunctionOutput(result=result)


async def finalize_graph(
    entities_table: Table,
    relationships_table: Table,
    callbacks=None,
    policy: GraphSecurityPolicy | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Compute degrees and finalize entities and relationships.

    Streams relationship rows to build a degree map without
    materializing a DataFrame, then delegates to the individual
    finalize operations for streaming row-by-row enrichment and
    writing.

    Args
    ----
        entities_table: Table
            Opened table for reading and writing entity rows.
        relationships_table: Table
            Opened table for reading relationships into a DataFrame
            and writing finalized relationship rows.
        policy: GraphSecurityPolicy | None
            The policy that decides which rows are blocked.

    Returns
    -------
        dict[str, list[dict[str, Any]]]
            Sample rows keyed by ``"entities"`` and
            ``"relationships"``, up to 5 each.
    """
    policy = policy or GraphSecurityPolicy()
    await _find_blocked_titles(entities_table, policy)
    degree_map = await _build_degree_map(relationships_table, policy)

    entity_samples = await finalize_entities(
        entities_table,
        degree_map,
        callbacks,
        policy,
    )

    relationship_samples = await finalize_relationships(
        relationships_table,
        degree_map,
        callbacks,
        policy,
    )

    return {
        "entities": entity_samples,
        "relationships": relationship_samples,
    }


async def _find_blocked_titles(
    entities_table: Table, policy: GraphSecurityPolicy
) -> None:
    """Record the titles of blocked entities before any degree is computed."""
    seen: set[str] = set()
    async for row in entities_table:
        title = row.get("title")
        if not title or title in seen:
            continue
        seen.add(title)
        if policy.is_blocked_type(row) or policy.entity_content_labels(row):
            policy.blocked_titles.add(title)


async def _build_degree_map(
    relationships_table: Table,
    policy: GraphSecurityPolicy | None = None,
) -> dict[str, int]:
    """Stream relationship rows to compute node degrees.

    Normalizes each edge to an undirected pair and deduplicates on the
    fly. Relationships the policy blocks are not counted.
    """
    seen: set[tuple[str, str]] = set()
    degree: Counter[str] = Counter()

    async for row in relationships_table:
        if policy is not None and policy.relationship_block_reason(row):
            continue

        lo, hi = sorted((row["source"], row["target"]))

        if (lo, hi) not in seen:
            seen.add((lo, hi))
            degree[lo] += 1
            degree[hi] += 1

    return dict(degree)
