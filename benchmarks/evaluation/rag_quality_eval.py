"""Phase 5: RAG-quality evaluation against a real, live-indexed pilot corpus.

Unlike the other Phase 5 scripts, this one needs a reachable LLM/embedding
backend: it runs graphrag.api.basic_search (real retrieval + a real LLM
call) for every golden QA pair in benchmarks/datasets/golden_corpus.py
against an already-indexed project at benchmarks/golden_corpus_project/
(built with `graphrag index --root benchmarks/golden_corpus_project`,
using the same security-wired pipeline as the main project).

Metrics:
- Recall@K / MRR over retrieved text units, against the golden
  (question -> source document) mapping.
- A keyword-grounding proxy for faithfulness/answer quality: whether
  the generated answer contains the hand-picked keywords a correct
  answer must mention. This is a cheap deterministic proxy, not an
  LLM-judge or human eval - see the Phase 8 write-up for why.

Because benchmarks/golden_corpus_project's indexing run let the security
pipeline block/sanitize documents exactly as the real pipeline does, a
blocked document's QA pair is EXPECTED to score poorly here. That is
the point of running this on the secured pipeline rather than a mocked
one: it surfaces the real security/utility trade-off instead of hiding it.

Usage: python -m benchmarks.evaluation.rag_quality_eval
(must be run with the GRAPHRAG_API_KEY / GRAPHRAG_API_BASE env vars
available, e.g. via the project's .env, and a reachable LLM backend)
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
from graphrag.api.query import basic_search
from graphrag.config.load_config import load_config

from benchmarks.datasets.golden_corpus import GOLDEN_QA

PROJECT_ROOT = Path(__file__).resolve().parent.parent / "golden_corpus_project"
RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "rag_quality_eval.json"


def _load_doc_id_by_text_unit(
    text_units: pd.DataFrame, documents: pd.DataFrame
) -> dict:
    """Map a text unit's short_id (human_readable_id) to its source document title.

    BasicSearchContext.build_context keys its "sources" context table by
    TextUnit.short_id (== human_readable_id), not the real text-unit UUID,
    so that is what has to be used to join back to a document title. The
    "sources" table stores that id as a plain str, while the parquet
    column is read back as numpy int64, so the key is normalized to str
    here to make the two sides comparable.
    """
    doc_title_by_id = dict(zip(documents["id"], documents["title"], strict=True))
    return {
        str(row["human_readable_id"]): doc_title_by_id.get(row["document_id"], "")
        for _, row in text_units.iterrows()
    }


async def _run() -> dict:
    config = load_config(PROJECT_ROOT)

    text_units = pd.read_parquet(PROJECT_ROOT / "output" / "text_units.parquet")
    documents = pd.read_parquet(PROJECT_ROOT / "output" / "documents.parquet")
    doc_by_text_unit = _load_doc_id_by_text_unit(text_units, documents)
    indexed_titles = set(documents["title"])

    per_question = []
    for question, expected_doc_id, keywords in GOLDEN_QA:
        expected_title = f"{expected_doc_id}.txt"
        was_indexed = expected_title in indexed_titles

        response, context_data = await basic_search(
            config=config,
            text_units=text_units,
            response_type="multiple paragraphs",
            query=question,
        )

        retrieved_titles: list[str] = []
        text_unit_df = (
            context_data.get("sources") if isinstance(context_data, dict) else None
        )
        if isinstance(text_unit_df, pd.DataFrame) and "id" in text_unit_df.columns:
            for tu_id in text_unit_df["id"]:
                title = doc_by_text_unit.get(tu_id, "")
                if title:
                    retrieved_titles.append(title)

        rank = None
        for i, title in enumerate(retrieved_titles, start=1):
            if title == expected_title:
                rank = i
                break

        keywords_found = [kw for kw in keywords if kw.lower() in response.lower()]

        per_question.append({
            "question": question,
            "expected_doc": expected_title,
            "expected_doc_was_indexed": was_indexed,
            "retrieved_titles_at_k": retrieved_titles,
            "rank_of_expected_doc": rank,
            "reciprocal_rank": (1 / rank) if rank else 0.0,
            "hit_at_k": rank is not None,
            "keywords_expected": keywords,
            "keywords_found": keywords_found,
            "keyword_grounding_score": len(keywords_found) / len(keywords)
            if keywords
            else None,
            "response": response,
        })

    mrr = sum(q["reciprocal_rank"] for q in per_question) / len(per_question)
    recall_at_k = sum(1 for q in per_question if q["hit_at_k"]) / len(per_question)
    avg_keyword_grounding = sum(
        q["keyword_grounding_score"]
        for q in per_question
        if q["keyword_grounding_score"] is not None
    ) / len(per_question)

    indexed_questions = [q for q in per_question if q["expected_doc_was_indexed"]]
    blocked_questions = [q for q in per_question if not q["expected_doc_was_indexed"]]

    return {
        "num_questions": len(per_question),
        "num_expected_docs_indexed": len(indexed_questions),
        "num_expected_docs_blocked_by_security": len(blocked_questions),
        "mrr": mrr,
        "recall_at_k": recall_at_k,
        "avg_keyword_grounding_score": avg_keyword_grounding,
        "mrr_on_indexed_docs_only": (
            sum(q["reciprocal_rank"] for q in indexed_questions)
            / len(indexed_questions)
            if indexed_questions
            else None
        ),
        "per_question": per_question,
    }


def main() -> None:
    report = asyncio.run(_run())

    print("=" * 70)
    print("SecurityGraphRAG Phase 5 - RAG Quality Evaluation (live, pilot corpus)")
    print("=" * 70)
    print(f"Questions:                          {report['num_questions']}")
    print(f"  ...expected doc survived indexing: {report['num_expected_docs_indexed']}")
    print(
        f"  ...expected doc blocked by security:{report['num_expected_docs_blocked_by_security']}"
    )
    print(f"Recall@K (basic_search):            {report['recall_at_k']:.2%}")
    print(f"MRR:                                 {report['mrr']:.3f}")
    print(
        f"MRR (indexed docs only):             {report['mrr_on_indexed_docs_only']:.3f}"
        if report["mrr_on_indexed_docs_only"] is not None
        else "MRR (indexed docs only): n/a"
    )
    print(
        f"Avg keyword-grounding score:         {report['avg_keyword_grounding_score']:.2%}"
    )
    print()
    for q in report["per_question"]:
        flag = "BLOCKED" if not q["expected_doc_was_indexed"] else "indexed"
        print(
            f"- [{flag}] {q['question'][:60]!r} -> rank={q['rank_of_expected_doc']} grounding={q['keyword_grounding_score']}"
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
