# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A module containing run_workflow method definition."""

import logging
from dataclasses import asdict

import pandas as pd
from graphrag_input import InputReader, create_input_reader
from graphrag_storage.tables.table import Table

from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.index.typing.context import PipelineRunContext
from graphrag.index.typing.workflow import WorkflowFunctionOutput
from graphrag.security import RiskAction, SecurityPipeline, sanitize_text

logger = logging.getLogger(__name__)

# If redacting every flagged span would strip more than this fraction of a
# document's characters, the document is dropped outright instead of kept
# in a mostly-blanked-out state. Below this threshold the document is
# always kept with only the flagged spans redacted ("filter-and-refill"),
# rather than the whole document being dropped over one embedded secret -
# see the module docstring update below for why this replaced a coarser
# document-level BLOCK.
MAX_REDACTED_FRACTION_BEFORE_DROP = 0.6


async def run_workflow(
    config: GraphRagConfig,
    context: PipelineRunContext,
) -> WorkflowFunctionOutput:
    """Load and parse input documents into a standard format."""
    input_reader = create_input_reader(config.input, context.input_storage)
    security_pipeline = SecurityPipeline()

    async with (
        context.output_table_provider.open("documents") as documents_table,
    ):
        sample, total_count = await load_input_documents(
            input_reader,
            documents_table,
            security_pipeline=security_pipeline,
            callbacks=context.callbacks,
        )

        if total_count == 0:
            msg = "Error reading documents, please see logs."
            logger.error(msg)
            raise ValueError(msg)

        logger.info("Final # of rows loaded: %s", total_count)
        context.stats.num_documents = total_count

    return WorkflowFunctionOutput(result=sample)


async def load_input_documents(
    input_reader: InputReader,
    documents_table: Table,
    sample_size: int = 5,
    security_pipeline: SecurityPipeline | None = None,
    callbacks=None,
) -> tuple[pd.DataFrame, int]:
    """Load and parse input documents into a standard format.

    Each document is screened by the security pipeline before being
    written to the table. A BLOCK or SANITIZE finding (e.g. an exposed
    secret or a prompt-injection attempt) redacts the flagged spans in
    place ("filter-and-refill") rather than dropping the whole document:
    an embedded secret in an otherwise-legitimate document used to cost
    all of that document's content, not just the secret. The document is
    only dropped outright when redaction would blank out most of it -
    see MAX_REDACTED_FRACTION_BEFORE_DROP.
    """
    sample: list[dict] = []
    idx = 0
    blocked_count = 0
    sanitized_count = 0

    async for doc in input_reader:
        if security_pipeline is not None:
            result = security_pipeline.scan(doc.text, document_name=doc.title or doc.id)

            if result.action in (RiskAction.BLOCK, RiskAction.SANITIZE):
                redacted_text = sanitize_text(doc.text, result.findings)
                flagged_chars = sum(
                    finding.end - finding.start
                    for finding in result.findings
                    if finding.start is not None and finding.end is not None
                )
                # Measured against the original text's flagged-span
                # coverage, not post-redaction string length: the
                # "[REDACTED]" placeholder's own length would otherwise
                # distort the ratio for short documents.
                redacted_fraction = (
                    flagged_chars / len(doc.text) if doc.text else 1.0
                )

                if (
                    not redacted_text.strip()
                    or redacted_fraction > MAX_REDACTED_FRACTION_BEFORE_DROP
                ):
                    blocked_count += 1
                    logger.warning(
                        "Document '%s' blocked by security pipeline "
                        "(risk=%s, findings=%d, redaction would strip "
                        "%.0f%% of the document)",
                        doc.title,
                        result.risk_level,
                        len(result.findings),
                        redacted_fraction * 100,
                    )
                    continue

                sanitized_count += 1
                doc.text = redacted_text
                logger.info(
                    "Document '%s' redacted by security pipeline "
                    "(risk=%s, %d finding(s) redacted, document kept)",
                    doc.title,
                    result.risk_level,
                    len(result.findings),
                )

        row = asdict(doc)
        row["human_readable_id"] = idx
        if "raw_data" not in row:
            row["raw_data"] = None
        await documents_table.write(row)
        if len(sample) < sample_size:
            sample.append(row)
        idx += 1

    if blocked_count or sanitized_count:
        logger.info(
            "Security pipeline: %d document(s) blocked, %d sanitized",
            blocked_count,
            sanitized_count,
        )

    if callbacks and hasattr(callbacks, "log_security_event"):
        callbacks.log_security_event("documents_blocked", blocked_count)
        callbacks.log_security_event("documents_sanitized", sanitized_count)

    return pd.DataFrame(sample), idx
