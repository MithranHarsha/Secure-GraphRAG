# Copyright (C) 2026 Microsoft
# Licensed under the MIT License

"""Tests for load_input_documents' security screening.

Covers the "filter-and-refill" behavior: a document with an embedded
secret in otherwise-legitimate text is redacted and kept, while a
document that is overwhelmingly sensitive is dropped outright.
"""

from typing import Any

import pytest
from graphrag.index.workflows.load_input_documents import load_input_documents
from graphrag.security import SecurityPipeline
from graphrag_input.input_reader import InputReader
from graphrag_input.text_document import TextDocument
from graphrag_storage.tables.table import Table


class FakeInputReader(InputReader):
    """An async iterator over a fixed list of TextDocuments."""

    def __init__(self, docs: list[TextDocument]) -> None:
        self._docs = docs

    def __aiter__(self):
        return self._iter()

    async def _iter(self):
        for doc in self._docs:
            yield doc

    async def read_file(self, path: str) -> list[TextDocument]:
        raise NotImplementedError


class FakeTable(Table):
    """Minimal async-writable table that just records written rows."""

    def __init__(self) -> None:
        self.written: list[dict[str, Any]] = []

    async def write(self, row: dict[str, Any]) -> None:
        self.written.append(row)

    def __aiter__(self):
        raise NotImplementedError

    async def length(self) -> int:
        return len(self.written)

    async def has(self, row_id: str) -> bool:
        return any(row["id"] == row_id for row in self.written)

    async def close(self) -> None:
        pass


def _doc(doc_id: str, title: str, text: str) -> TextDocument:
    return TextDocument(id=doc_id, text=text, title=title, creation_date="2026-01-01")


@pytest.mark.asyncio
async def test_document_with_embedded_secret_is_redacted_not_dropped():
    legit_paragraph = (
        "SQL Injection is a web security vulnerability that allows attackers "
        "to manipulate backend database queries by inserting malicious SQL "
        "fragments into input fields. Parameterized queries and prepared "
        "statements are the primary defense against SQL Injection. "
    )
    text = legit_paragraph + "Incident note: AWS key AKIAIOSFODNN7EXAMPLE was rotated."

    reader = FakeInputReader([_doc("d1", "sql_injection.txt", text)])
    table = FakeTable()
    pipeline = SecurityPipeline()

    _sample, total_count = await load_input_documents(
        reader, table, security_pipeline=pipeline
    )

    assert total_count == 1
    assert len(table.written) == 1
    written_text = table.written[0]["text"]
    assert "AKIAIOSFODNN7EXAMPLE" not in written_text
    assert "SQL Injection is a web security vulnerability" in written_text


@pytest.mark.asyncio
async def test_document_that_is_overwhelmingly_a_secret_is_dropped():
    text = "AKIAIOSFODNN7EXAMPLE"

    reader = FakeInputReader([_doc("d1", "secret_only.txt", text)])
    table = FakeTable()
    pipeline = SecurityPipeline()

    _sample, total_count = await load_input_documents(
        reader, table, security_pipeline=pipeline
    )

    assert total_count == 0
    assert len(table.written) == 0


@pytest.mark.asyncio
async def test_clean_document_passes_through_unchanged():
    text = "Cross-Site Scripting lets an attacker inject client-side scripts."

    reader = FakeInputReader([_doc("d1", "xss.txt", text)])
    table = FakeTable()
    pipeline = SecurityPipeline()

    _sample, total_count = await load_input_documents(
        reader, table, security_pipeline=pipeline
    )

    assert total_count == 1
    assert table.written[0]["text"] == text


@pytest.mark.asyncio
async def test_no_security_pipeline_passes_everything_through():
    text = "AWS key: AKIAIOSFODNN7EXAMPLE"

    reader = FakeInputReader([_doc("d1", "raw.txt", text)])
    table = FakeTable()

    _sample, total_count = await load_input_documents(
        reader, table, security_pipeline=None
    )

    assert total_count == 1
    assert table.written[0]["text"] == text
