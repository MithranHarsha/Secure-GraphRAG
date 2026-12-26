# Copyright (c) 2024 Microsoft Corporation.
# Licensed under the MIT License

"""A module containing run_workflow method definition."""

import logging
from dataclasses import asdict, fields

import pandas as pd
from graphrag_input.input_reader import InputReader
from graphrag_input.input_reader_factory import create_input_reader
from graphrag_input.text_document import TextDocument
from graphrag_storage.tables.table_provider import TableProvider

from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.data_model.schemas import SECURITY_FINDINGS
from graphrag.index.typing.context import PipelineRunContext
from graphrag.index.typing.workflow import WorkflowFunctionOutput
from graphrag.index.update.incremental_index import get_delta_docs
from graphrag.security import DocumentScreener, SecurityPipeline

logger = logging.getLogger(__name__)


async def run_workflow(
    config: GraphRagConfig,
    context: PipelineRunContext,
) -> WorkflowFunctionOutput:
    """Load and parse update-only input documents into a standard format."""
    if context.previous_table_provider is None:
        msg = "previous_table_provider is required for update workflows"
        raise ValueError(msg)

    input_reader = create_input_reader(config.input, context.input_storage)
    output = await load_update_documents(
        input_reader,
        context.previous_table_provider,
        security_pipeline=SecurityPipeline(config.security),
        callbacks=context.callbacks,
    )

    logger.info("Final # of update rows loaded: %s", len(output))
    context.stats.update_documents = len(output)

    if len(output) == 0:
        logger.warning("No new update documents found.")
        return WorkflowFunctionOutput(result=None, stop=True)

    await context.output_table_provider.write_dataframe("documents", output)

    return WorkflowFunctionOutput(result=output)


async def load_update_documents(
    input_reader: InputReader,
    previous_table_provider: TableProvider,
    security_pipeline: SecurityPipeline | None = None,
    callbacks=None,
) -> pd.DataFrame:
    """Load and parse update-only input documents into a standard format.

    Documents are screened before the comparison with the previous run,
    because that run stored screened titles.
    """
    rows = [asdict(doc) async for doc in input_reader]
    if security_pipeline is not None:
        screener = DocumentScreener(security_pipeline)
        rows = [row for row in map(screener.screen, rows) if row is not None]
        screener.report(callbacks)

    # Naming the columns keeps the frame usable when no documents are left.
    input_documents = pd.DataFrame(
        rows,
        columns=pd.Index([
            *(field.name for field in fields(TextDocument)),
            SECURITY_FINDINGS,
        ]),
    )
    input_documents["human_readable_id"] = input_documents.index
    if "raw_data" not in input_documents.columns:
        input_documents["raw_data"] = pd.Series(dtype="object")
    # previous table provider has the output of the previous run
    # we'll use this to diff the input from the prior
    delta_documents = await get_delta_docs(input_documents, previous_table_provider)
    return delta_documents.new_inputs
