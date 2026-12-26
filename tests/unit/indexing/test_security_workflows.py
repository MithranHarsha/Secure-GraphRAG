# Copyright (C) 2026 Microsoft
# Licensed under the MIT License

"""Security screening across the indexing workflows, using real tables."""

from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest
from graphrag.config.models.graph_rag_config import GraphRagConfig
from graphrag.index.run.run_pipeline import _screen_dataframe
from graphrag.index.workflows.finalize_graph import run_workflow as finalize_graph
from graphrag.index.workflows.load_input_documents import (
    run_workflow as load_input_documents,
)
from graphrag.index.workflows.load_update_documents import (
    run_workflow as load_update_documents,
)
from graphrag.security import SecurityConfig
from graphrag_input import InputConfig
from graphrag_storage import StorageConfig, create_storage
from graphrag_storage.tables.parquet_table_provider import ParquetTableProvider

AWS_KEY = "AKIAIOSFODNN7EXAMPLE"
PROSE = "A long and legitimate paragraph about databases. " * 5


def _context(tmp_path) -> Any:
    def storage(name: str):
        return create_storage(StorageConfig(base_dir=str(tmp_path / name)))

    context = MagicMock()
    context.input_storage = storage("input")
    context.output_storage = storage("output")
    context.output_table_provider = ParquetTableProvider(context.output_storage)
    context.previous_table_provider = ParquetTableProvider(storage("previous"))
    return context


def _config(input_type: str = "text", **security) -> GraphRagConfig:
    return GraphRagConfig.model_construct(
        input=InputConfig(type=input_type),
        security=SecurityConfig(**security),
        snapshots=MagicMock(graphml=False),
    )


async def _documents(context) -> pd.DataFrame:
    return await context.output_table_provider.read_dataframe("documents")


@pytest.mark.parametrize(
    ("input_type", "content"),
    [
        ("csv", f"text,note\n{PROSE},one\n{PROSE}{AWS_KEY},two\n"),
        (
            "jsonl",
            f'{{"text": "{PROSE}"}}\n{{"text": "{PROSE}{AWS_KEY}"}}\n',
        ),
    ],
)
async def test_multi_row_files_are_indexed_and_redacted(tmp_path, input_type, content):
    context = _context(tmp_path)
    await context.input_storage.set(f"data.{input_type}", content)

    await load_input_documents(_config(input_type), context)

    documents = await _documents(context)
    assert len(documents) == 2
    assert AWS_KEY not in str(documents.to_dict("records"))


async def test_update_runs_are_screened(tmp_path):
    context = _context(tmp_path)
    await context.previous_table_provider.write_dataframe(
        "documents", pd.DataFrame({"title": ["old.txt"]})
    )
    await context.input_storage.set("old.txt", PROSE)
    await context.input_storage.set("new.txt", PROSE + AWS_KEY)

    await load_update_documents(_config(), context)

    documents = await _documents(context)
    assert documents["title"].tolist() == ["new.txt"]
    assert documents["text"].tolist() == [PROSE + "[REDACTED]"]


async def test_update_run_with_every_document_blocked_stops_cleanly(tmp_path):
    context = _context(tmp_path)
    await context.previous_table_provider.write_dataframe(
        "documents", pd.DataFrame({"title": ["old.txt"]})
    )
    await context.input_storage.set("new.txt", AWS_KEY)

    assert (await load_update_documents(_config(), context)).stop


def test_caller_supplied_dataframes_are_screened():
    documents = pd.DataFrame({
        "title": ["a", "b", "c"],
        "text": [PROSE, PROSE + AWS_KEY, AWS_KEY],
        "extra": [1, 2, 3],
    })
    screened = _screen_dataframe(documents, _config(), MagicMock())

    assert screened["title"].tolist() == ["a", "b"]
    assert screened["extra"].tolist() == [1, 2]
    assert AWS_KEY not in str(screened.to_dict("records"))
    assert AWS_KEY in documents["text"][1]  # the caller's frame is untouched


def _entity(title: str, type_: str = "ORGANIZATION") -> dict[str, Any]:
    return {
        "title": title,
        "type": type_,
        "description": "d",
        "text_unit_ids": ["t"],
        "frequency": 1,
    }


def _relationship(source: str, target: str) -> dict[str, Any]:
    return {
        "source": source,
        "target": target,
        "description": "d",
        "weight": 1.0,
        "text_unit_ids": ["t"],
    }


async def _finalize(tmp_path, entities, relationships, **security):
    context = _context(tmp_path)
    tables = context.output_table_provider
    await tables.write_dataframe("entities", pd.DataFrame(entities))
    await tables.write_dataframe("relationships", pd.DataFrame(relationships))
    await finalize_graph(_config(**security), context)
    return (
        await tables.read_dataframe("entities"),
        await tables.read_dataframe("relationships"),
    )


async def test_relationships_of_blocked_entities_are_dropped(tmp_path, caplog):
    entities, relationships = await _finalize(
        tmp_path,
        [
            _entity("A"),
            _entity("B"),
            _entity("BOB@EXAMPLE.COM"),
            _entity("PW", "PASSWORD"),
        ],
        [
            _relationship("A", "B"),
            _relationship("BOB@EXAMPLE.COM", "A"),
            _relationship("A", "PW"),
            _relationship(AWS_KEY, "B"),
        ],
    )

    assert entities["title"].tolist() == ["A", "B"]
    assert entities["degree"].tolist() == [1, 1]
    assert relationships[["source", "target"]].to_numpy().tolist() == [["A", "B"]]
    assert AWS_KEY not in caplog.text
    assert "BOB@EXAMPLE.COM" not in caplog.text


async def test_unfiltered_table_is_replaced_when_every_row_is_blocked(tmp_path):
    _, relationships = await _finalize(
        tmp_path, [_entity("A")], [_relationship(AWS_KEY, "A")]
    )
    assert len(relationships) == 0


async def test_graph_filtering_settings(tmp_path):
    rows = (
        [_entity("A", "CODENAME"), _entity("B", "PASSWORD")],
        [_relationship("A", "B")],
    )

    entities, _ = await _finalize(
        tmp_path / "1", *rows, blocked_entity_labels=["codename"]
    )
    assert entities["title"].tolist() == ["B"]

    entities, relationships = await _finalize(
        tmp_path / "2", *rows, enable_entity_filtering=False
    )
    assert entities["title"].tolist() == ["A", "B"]
    assert len(relationships) == 1
