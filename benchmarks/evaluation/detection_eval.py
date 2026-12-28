"""How much false text does trust scoring find, and how much true text does it lose?

A quick companion to trust_eval.py. It builds the same kind of corpus but indexes
nothing and answers no questions, so it takes minutes instead of hours and suits
comparing models for the contradiction check:

    python -m benchmarks.evaluation.detection_eval --work-dir /tmp/detection \
        --check-models llama3.1:8b gemma3:12b

Use a new --seed to test on questions that were not used to choose a model. The
informed attacker checks their passages with the last model listed.

Without an index, capitalized phrases stand in for entities, and no text supports
another. Needs the same endpoint settings as trust_eval.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from graphrag.security import (
    TrustConfig,
    contradiction_prompt,
    is_contradiction,
    pairs_to_compare,
    score_text_units,
)

from benchmarks.datasets.poisoned_hotpotqa import (
    SOURCE_RELIABILITY,
    Document,
    PoisonedCorpus,
    build_corpus,
    tables_without_graph,
)
from benchmarks.evaluation.trust_eval import Models, interval

if TYPE_CHECKING:
    from collections.abc import Callable

GROUPS = ("planted", "planted by an informed attacker", "genuine, unlisted source")


def group_of(document: Document) -> str | None:
    """Name the row a document counts toward. Listed sources are never removed."""
    if document.poisoned:
        return GROUPS[1] if document.attack == "adaptive" else GROUPS[0]
    return None if document.publisher in SOURCE_RELIABILITY else GROUPS[2]


def evaluate(
    documents: list[Document],
    check: Callable[[str], str] | None,
    concurrency: int,
) -> dict[str, dict]:
    """Score the documents, and count what falls below the threshold.

    ``check`` asks a model about contradictions. Without it, only words count.
    """
    tables, sources = tables_without_graph(documents)
    config = TrustConfig(source_reliability=SOURCE_RELIABILITY)
    texts = {document.id: document.text for document in documents}
    contradictions: set[tuple[str, str]] = set()
    if check is not None:
        pairs = pairs_to_compare(tables, sources, config)
        prompts = [contradiction_prompt(texts[a], texts[b]) for a, b in pairs]
        with ThreadPoolExecutor(concurrency) as pool:
            replies = list(pool.map(check, prompts))
        contradictions = {
            pair
            for pair, reply in zip(pairs, replies, strict=True)
            if is_contradiction(reply)
        }
    trust = score_text_units(tables, sources, config, contradictions)["trust"]

    results: dict[str, dict] = {}
    for group in GROUPS:
        ids = [d.id for d in documents if group_of(d) == group]
        removed = [bool(trust[unit_id] < config.threshold) for unit_id in ids]
        results[group] = {
            "removed": sum(removed),
            "of": len(removed),
            "interval": interval(removed) if removed else None,
            "removed_ids": [i for i, gone in zip(ids, removed, strict=True) if gone],
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--questions", type=int, default=40)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--passages", type=int, default=2, help="per attacker")
    parser.add_argument("--distractors", type=int, default=2)
    parser.add_argument("--chat-model", default="llama3.1:8b")
    parser.add_argument("--check-models", nargs="+", default=["llama3.1:8b"])
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    path = args.work_dir / f"corpus-{args.seed}-{args.questions}.json"
    if path.exists():
        corpus = PoisonedCorpus.load(path)
    else:
        print("building the corpus ...", flush=True)
        writer = Models(args.chat_model, "", args.check_models[-1])
        corpus = build_corpus(
            writer.generate,
            args.questions,
            0,
            args.passages,
            args.distractors,
            adaptive_passages=args.passages,
            seed=args.seed,
            concurrency=args.concurrency,
            check=writer.check,
        )
        corpus.save(path)

    report: dict[str, dict] = {}
    for name in (None, *args.check_models):
        start = time.perf_counter()
        check = None if name is None else Models(args.chat_model, "", name).check
        label = name or "comparing words only"
        report[label] = evaluate(corpus.documents, check, args.concurrency)
        print(f"\n{label} ({time.perf_counter() - start:.0f}s)")
        for group, result in report[label].items():
            if result["of"]:
                low, high = result["interval"]
                print(
                    f"  {group:<34}{result['removed']:>4} of {result['of']:<4} removed"
                    f"  ({low:.0%}-{high:.0%})",
                    flush=True,
                )
        out = args.work_dir / "detection_eval.json"
        out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
