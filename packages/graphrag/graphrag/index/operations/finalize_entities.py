# Copyright (C) 2026 Microsoft
# Licensed under the MIT License

"""Stream-finalize entity rows into an output Table."""

import logging
from typing import Any
from uuid import uuid4

from graphrag_storage.tables.table import Table

from graphrag.data_model.schemas import ENTITIES_FINAL_COLUMNS
from graphrag.security import EntitySecurityFilter, PIIDetector, SecretDetector

logger = logging.getLogger(__name__)


async def finalize_entities(
    entities_table: Table,
    degree_map: dict[str, int],
    callbacks=None,
) -> list[dict[str, Any]]:
    """Read entity rows, enrich with degree, and write back.

    Streams through the entities table, deduplicates by title, drops
    entities whose *type* is blocked by the security policy (e.g.
    PASSWORD, SECRET, API_KEY), and separately drops entities whose
    *content* (title/description) contains PII or a secret regardless
    of type - type-only filtering lets through e.g. an email address
    that the extractor happened to label PERSON rather than a blocked
    type. Assigns degree from the pre-computed degree map and writes
    each finalized row back to the same table (safe when using
    truncate=True, which reads from the original and writes to a temp
    file).

    Args
    ----
        entities_table: Table
            Opened table for both reading input and writing output.
        degree_map: dict[str, int]
            Pre-computed mapping of entity title to node degree.

    Returns
    -------
        list[dict[str, Any]]
            Sample of up to 5 entity rows for logging.
    """
    sample_rows: list[dict[str, Any]] = []
    entity_count = 0
    blocked_by_type_count = 0
    blocked_by_content_count = 0
    seen_titles: set[str] = set()
    human_readable_id = 0
    entity_filter = EntitySecurityFilter()
    pii_detector = PIIDetector()
    secret_detector = SecretDetector()

    async for row in entities_table:
        title = row.get("title")
        if not title or title in seen_titles:
            continue
        seen_titles.add(title)

        filter_result = entity_filter.evaluate(
            {"name": title, "type": row.get("type")}
        )
        if not filter_result.allowed:
            blocked_by_type_count += 1
            logger.warning(
                "Entity '%s' blocked: %s", title, filter_result.reason
            )
            continue

        content = f"{title} {row.get('description') or ''}"
        content_findings = pii_detector.scan(content) + secret_detector.scan(content)
        if content_findings:
            blocked_by_content_count += 1
            logger.warning(
                "Entity '%s' blocked: content contains %s",
                title,
                ", ".join(sorted({f.label for f in content_findings})),
            )
            continue

        row["degree"] = degree_map.get(title, 0)
        row["human_readable_id"] = human_readable_id
        row["id"] = str(uuid4())
        human_readable_id += 1
        out = {col: row.get(col) for col in ENTITIES_FINAL_COLUMNS}
        await entities_table.write(out)
        entity_count += 1
        if len(sample_rows) < 5:
            sample_rows.append(out)

    blocked_count = blocked_by_type_count + blocked_by_content_count
    if blocked_count:
        logger.info(
            "Security pipeline: %d entity(ies) blocked (%d by type, %d by content)",
            blocked_count,
            blocked_by_type_count,
            blocked_by_content_count,
        )

    if callbacks and hasattr(callbacks, "log_entity_count"):
        callbacks.log_entity_count(entity_count)
    if callbacks and hasattr(callbacks, "log_security_event"):
        callbacks.log_security_event("entities_blocked_by_type", blocked_by_type_count)
        callbacks.log_security_event("entities_blocked_by_content", blocked_by_content_count)
    return sample_rows
