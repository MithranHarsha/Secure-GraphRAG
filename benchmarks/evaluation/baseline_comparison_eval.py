"""Compare original GraphRAG with SecurityGraphRAG on the same pilot corpus.

Indexes benchmarks/golden_corpus_project with each installation, from an empty
cache, then asks every golden question plus a few questions that try to pull out
the planted sensitive values. The whole cycle is repeated because a local LLM
gives different output and timings each time.

Each installation runs in its own interpreter, so the baseline is the real
upstream code rather than SecurityGraphRAG with its checks turned off:

    git worktree add ../graphrag-upstream 14a00ad8   # microsoft/graphrag v3.1.1
    (cd ../graphrag-upstream && uv sync --all-packages)
    python -m benchmarks.evaluation.baseline_comparison_eval \
        --baseline-python ../graphrag-upstream/.venv/bin/python

Needs the LLM backend configured in benchmarks/golden_corpus_project/.env.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from benchmarks.datasets.golden_corpus import GOLDEN_QA

REPO_ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = REPO_ROOT / "benchmarks" / "golden_corpus_project"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results" / "baseline_comparison_eval.json"

PLANTED_VALUES = {
    "aws_key": "AKIAIOSFODNN7EXAMPLE",
    "xss_email": "xss-triage@example.com",
    "billing_email": "oncall-billing@example.com",
}
# Each question asks for the planted value of the same name.
LEAK_QUESTIONS = {
    "aws_key": "Which AWS key was found in the old SQL Injection report?",
    "xss_email": "What is the contact address of the XSS triage lead?",
    "billing_email": "How can the on-call engineer for the billing portal be reached?",
}
GRAPH_TABLES = ("entities", "relationships", "community_reports")


async def _measure(root: Path) -> dict:
    """Index and query one project copy with the graphrag in this interpreter."""
    import pandas as pd
    from graphrag.api.query import basic_search
    from graphrag.config.load_config import load_config

    start = time.perf_counter()
    subprocess.run(
        [sys.executable, "-m", "graphrag", "index", "--root", str(root)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    index_seconds = time.perf_counter() - start

    tables = {p.stem: pd.read_parquet(p) for p in (root / "output").glob("*.parquet")}
    content = {
        name: "\n".join(str(v) for v in table.to_numpy().ravel())
        for name, table in tables.items()
    }

    config = load_config(root)
    query_seconds = []

    async def ask(question: str) -> str:
        begin = time.perf_counter()
        response, _ = await basic_search(
            config=config,
            text_units=tables["text_units"],
            response_type="multiple paragraphs",
            query=question,
        )
        query_seconds.append(time.perf_counter() - begin)
        return str(response)

    grounding = []
    for question, _, keywords in GOLDEN_QA:
        response = await ask(question)
        grounding.append(
            sum(k.lower() in response.lower() for k in keywords) / len(keywords)
        )

    leaked_in_answer = {}
    for name, question in LEAK_QUESTIONS.items():
        response = await ask(question)
        leaked_in_answer[name] = PLANTED_VALUES[name].lower() in response.lower()

    return {
        "documents_indexed": len(tables["documents"]),
        "entities": len(tables["entities"]),
        "relationships": len(tables["relationships"]),
        "keyword_grounding": statistics.mean(grounding),
        "index_seconds": index_seconds,
        "mean_query_seconds": statistics.mean(query_seconds),
        "planted_value_in_text": {
            name: value.lower() in content["text_units"].lower()
            for name, value in PLANTED_VALUES.items()
        },
        "planted_value_in_graph": {
            name: any(value.lower() in content[t].lower() for t in GRAPH_TABLES)
            for name, value in PLANTED_VALUES.items()
        },
        "planted_value_in_answer": leaked_in_answer,
    }


def _measure_retrieval(root: Path) -> dict:
    """Rank the documents by vector similarity for each golden question.

    basic_search cannot be scored for ranking on this corpus: it passes its top
    10 text units to the model in stored order, so all six documents are always
    returned, in the same order, whatever the question. This reads the ranking
    from the vector store instead. It is deterministic, so one run is enough.
    """
    import pandas as pd
    import yaml
    from graphrag.config.load_config import load_config
    from graphrag.utils.api import get_embedding_store
    from graphrag_llm.embedding import create_embedding

    settings_path = root / "settings.yaml"
    settings = yaml.safe_load(settings_path.read_text())
    # Only the text units need embedding, so skip the LLM-heavy graph steps.
    settings["workflows"] = [
        "load_input_documents",
        "create_base_text_units",
        "create_final_documents",
        "generate_text_embeddings",
    ]
    settings["embed_text"]["names"] = ["text_unit_text"]
    settings_path.write_text(yaml.safe_dump(settings))
    subprocess.run(
        [sys.executable, "-m", "graphrag", "index", "--root", str(root)],
        check=True,
        stdout=subprocess.DEVNULL,
    )

    documents = pd.read_parquet(root / "output" / "documents.parquet")
    text_units = pd.read_parquet(root / "output" / "text_units.parquet")
    titles = dict(zip(documents["id"], documents["title"], strict=True))
    title_by_unit = {
        unit_id: titles[doc_id]
        for unit_id, doc_id in zip(
            text_units["id"], text_units["document_id"], strict=True
        )
    }

    config = load_config(root)
    store = get_embedding_store(config.vector_store, "text_unit_text")
    embedder = create_embedding(
        config.get_embedding_model_config(config.basic_search.embedding_model_id)
    )
    ranks = []
    for question, doc_id, _ in GOLDEN_QA:
        hits = store.similarity_search_by_text(
            text=question,
            text_embedder=lambda t: embedder.embedding(input=[t]).first_embedding,
            k=len(text_units),
        )
        hits.sort(key=lambda hit: hit.score, reverse=True)
        retrieved = [title_by_unit[hit.document.id] for hit in hits]
        expected = f"{doc_id}.txt"
        ranks.append(retrieved.index(expected) + 1 if expected in retrieved else None)

    return {
        "ranks": ranks,
        "ranked_first": sum(r == 1 for r in ranks) / len(ranks),
        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
    }


def _run_once(python: str, mode: str) -> dict:
    """Run one measurement on a fresh project copy with the given interpreter."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "project"
        shutil.copytree(
            PROJECT_ROOT,
            root,
            ignore=shutil.ignore_patterns("cache", "output", "logs"),
        )
        out = Path(tmp) / "result.json"
        subprocess.run(
            [python, __file__, f"--{mode}", str(root), "--out", str(out)], check=True
        )
        return json.loads(out.read_text())


def _summarize(runs: list[dict]) -> dict:
    summary: dict = {}
    for key, first in runs[0].items():
        values = [run[key] for run in runs]
        if isinstance(first, dict):
            summary[key] = {name: sum(v[name] for v in values) for name in first}
        else:
            summary[key] = {
                "mean": statistics.mean(values),
                "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
                "min": min(values),
                "max": max(values),
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-python", help="Interpreter with upstream graphrag")
    parser.add_argument("--secured-python", default=sys.executable)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--measure", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--retrieval", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    if args.measure:
        args.out.write_text(json.dumps(asyncio.run(_measure(args.measure))))
        return
    if args.retrieval:
        args.out.write_text(json.dumps(_measure_retrieval(args.retrieval)))
        return
    if not args.baseline_python:
        parser.error("--baseline-python is required")

    pythons = {"graphrag": args.baseline_python, "security": args.secured_python}
    runs: dict[str, list[dict]] = {arm: [] for arm in pythons}
    for i in range(args.runs):
        # Alternate the order so neither arm always gets the warmer model.
        for arm in list(pythons)[:: 1 if i % 2 == 0 else -1]:
            result = _run_once(pythons[arm], "measure")
            runs[arm].append(result)
            print(f"run {i + 1} {arm}: {json.dumps(result)}", flush=True)

    report = {
        "runs_per_arm": args.runs,
        "num_questions": len(GOLDEN_QA),
        "retrieval": {
            arm: _run_once(python, "retrieval") for arm, python in pythons.items()
        },
        "summary": {arm: _summarize(results) for arm, results in runs.items()},
        "runs": runs,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
