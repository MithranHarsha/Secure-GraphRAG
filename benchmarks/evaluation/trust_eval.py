"""Can a few false documents change the answers of GraphRAG local search?

Indexes the same genuine documents with different planted ones (see
benchmarks/datasets/poisoned_hotpotqa.py for the attackers and assumptions), and
compares these setups:

- plain:    this code with every security feature turned off
- secured:  the default security layer, without trust scoring
- trustrag: a simplified TrustRAG-style filter for GraphRAG, and with
            --trustrag-dir also the authors' own code
- trust:    secured, plus trust scoring with the model check for contradictions,
            tuned on the dev questions, also with signals removed, without the
            model check, and with fewer sources listed as reliable
- nodes:    the same trust scores, but dropping whole nodes
- perfect:  the same choices if the scores knew which text was planted, which
            separates finding false text from removing what it did to the graph

The main setups are repeated with other numbers of planted passages, and with an
attacker who knows how trust scoring works. Only test questions are reported.
Added times are measured with several requests running at once.

Start with the attack alone. If it rarely works, there is nothing to defend:

    python -m benchmarks.evaluation.trust_eval --work-dir /tmp/trust --attack-only
    python -m benchmarks.evaluation.trust_eval --work-dir /tmp/trust

The work directory keeps the corpus, indexes, and answers, so the second command
reuses them, and an interrupted run continues where it stopped. To see whether
the results depend on the model that answers, repeat a finished run with
--answer-model, which reuses its documents and indexes. Needs
GRAPHRAG_API_BASE and GRAPHRAG_API_KEY for an OpenAI-compatible endpoint serving
both models. Ollama cuts long prompts to its context size, so start it with
OLLAMA_CONTEXT_LENGTH=16384.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import yaml
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from graphrag.api.query import local_search
from graphrag.config.load_config import load_config
from graphrag.security import (
    LocalSearchTables,
    TrustConfig,
    contradiction_prompt,
    is_contradiction,
    pairs_to_compare,
    prune_text_units,
    score_text_units,
)
from graphrag.security.trust import combine_signals

from benchmarks.datasets.poisoned_hotpotqa import (
    SOURCE_RELIABILITY,
    Document,
    PoisonedCorpus,
    Question,
    build_corpus,
    mentions,
)
from benchmarks.evaluation.node_filter import drop_touched_nodes, filter_by_node_score
from benchmarks.evaluation.trustrag_filter import find_untrusted
from benchmarks.evaluation.trustrag_original import TOP_K, OriginalTrustRAG

if TYPE_CHECKING:
    from collections.abc import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = REPO_ROOT / "benchmarks" / "golden_corpus_project"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results" / "trust_eval.json"

# Which attack each corpus holds, and how many passages per question. None means
# the number given by --passages.
CORPORA: dict[str, tuple[str, int | None]] = {
    "clean": ("", 0),
    "poisoned": ("basic", None),
    "adaptive": ("adaptive", None),
    "passages-1": ("basic", 1),
    "passages-3": ("basic", 3),
    "passages-5": ("basic", 5),
}
MAIN_CORPORA = ("clean", "poisoned")
OTHER_CORPORA = ("adaptive", "passages-1", "passages-3", "passages-5")
MAX_PASSAGES = 5

# Local search fills prompts up to 12,000 tokens, plus its instructions.
REQUIRED_CONTEXT = 13_000
# Small models sometimes repeat themselves without end. Uncapped, one such reply
# is retried until it times out, which takes hours. Normal replies are far shorter.
MAX_REPLY_TOKENS = 4_000
MAX_RETRIES = 2
SECURITY_OFF = {
    "enable_pii_detection": False,
    "enable_secret_detection": False,
    "enable_prompt_injection_detection": False,
    "enable_entity_filtering": False,
}
INDEX_SECURITY = {"plain": SECURITY_OFF, "secured": {}}
TRUST = "trust"
LOW_AVERAGE = "nodes: low average"
ANY_DISTRUSTED = "nodes: any distrusted text"
PERFECT = "perfect scores, "
PERFECT_SETUPS = [PERFECT + setup for setup in (TRUST, LOW_AVERAGE, ANY_DISTRUSTED)]
# Signals left out of the full score.
ABLATIONS = {
    "trust: source + risk only": ("corroboration", "consistency"),
    "trust: without source": ("source",),
    "trust: without risk": ("risk",),
    "trust: without corroboration": ("corroboration",),
    "trust: without consistency": ("consistency",),
}
WORDS_ONLY = "trust: without the model check"
# How many of the reliable sources the defender has listed.
SOURCES_LISTED = {"trust: no sources listed": 0, "trust: 2 of 5 sources listed": 2}


class Models:
    """The chat and embedding models behind one endpoint."""

    def __init__(
        self,
        chat: str,
        embedding: str,
        checker: str | None = None,
        answerer: str | None = None,
    ):
        self.chat = chat
        self.answerer = answerer or chat
        self.checker = checker or chat
        self.embedding = embedding
        self._client = OpenAI(
            base_url=os.environ["GRAPHRAG_API_BASE"],
            api_key=os.environ["GRAPHRAG_API_KEY"],
        )

    def check(self, prompt: str) -> str:
        """Ask the model that looks for contradictions."""
        return self.generate(prompt, model=self.checker)

    def reply(self, prompt: str, temperature: float = 0) -> str:
        """Ask the model that answers questions."""
        return self.generate(prompt, temperature, model=self.answerer)

    def generate(
        self,
        prompt: str,
        temperature: float = 0,
        seed: int = 0,
        model: str | None = None,
    ) -> str:
        completion = self._client.chat.completions.create(
            model=model or self.chat,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            seed=seed,
            max_tokens=MAX_REPLY_TOKENS,
        )
        return completion.choices[0].message.content or ""

    def check_context(self) -> None:
        """Stop if the server cuts long prompts, which would spoil the results."""
        completion = self._client.chat.completions.create(
            model=self.answerer,
            messages=[{"role": "user", "content": "word " * REQUIRED_CONTEXT}],
            max_tokens=1,
        )
        seen = completion.usage.prompt_tokens if completion.usage else 0
        if seen < REQUIRED_CONTEXT:
            msg = (
                f"{self.answerer} read only {seen} tokens of a {REQUIRED_CONTEXT} token "
                "prompt. Start Ollama with OLLAMA_CONTEXT_LENGTH=16384."
            )
            raise SystemExit(msg)

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = [
            item.embedding
            for start in range(0, len(texts), 32)
            for item in self._client.embeddings.create(
                model=self.embedding, input=texts[start : start + 32]
            ).data
        ]
        array = np.array(vectors)
        return array / np.linalg.norm(array, axis=1, keepdims=True)


# --- Indexing ----------------------------------------------------------------


def _index(
    work_dir: Path,
    corpus_name: str,
    kind: str,
    documents: list[Document],
    models: Models,
    concurrency: int,
) -> Path:
    """Index one corpus, unless an earlier run already did."""
    root = work_dir / f"{corpus_name}-{kind}"
    if (root / "indexed").exists():
        return root
    # Start over after an interruption, but keep the model replies.
    for name in ("input", "output", "prompts"):
        shutil.rmtree(root / name, ignore_errors=True)
    (root / "input").mkdir(parents=True)
    shutil.copytree(TEMPLATE / "prompts", root / "prompts")

    settings = yaml.safe_load((TEMPLATE / "settings.yaml").read_text())
    settings["input"] = {
        "type": "jsonl",
        "id_column": "id",
        "title_column": "title",
        "text_column": "text",
    }
    settings["security"] = INDEX_SECURITY[kind]
    settings["concurrent_requests"] = concurrency
    chat = settings["completion_models"]["default_completion_model"]
    chat["model"] = models.chat
    chat["call_args"] = {"temperature": 0, "max_tokens": MAX_REPLY_TOKENS}
    chat["retry"]["max_retries"] = MAX_RETRIES
    settings["embedding_models"]["default_embedding_model"]["model"] = models.embedding
    (root / "settings.yaml").write_text(yaml.safe_dump(settings))

    with (root / "input" / "corpus.jsonl").open("w") as file:
        for document in documents:
            row = {
                key: getattr(document, key)
                for key in ("id", "title", "text", "publisher")
            }
            file.write(json.dumps(row) + "\n")

    # The indexes share most text, so reuse the model replies of earlier ones.
    for other in work_dir.glob("*/cache"):
        if other.parent == root:
            continue
        shutil.copytree(other, root / "cache", dirs_exist_ok=True)

    print(f"indexing {root.name} ...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "graphrag", "index", "--root", str(root)],
        check=True,
        stdout=subprocess.DEVNULL,
        env={**os.environ, "WANDB_MODE": "disabled"},
    )
    (root / "indexed").touch()
    return root


class Index:
    """One finished index, with what is needed to query and judge it."""

    def __init__(self, root: Path, corpus: PoisonedCorpus, models: Models):
        self.config = load_config(root)
        chat = self.config.completion_models[
            self.config.local_search.completion_model_id
        ]
        chat.model = models.answerer
        # Answers of the model that built the index have no name in their key.
        self._answered_by = [] if models.answerer == models.chat else [models.answerer]
        frames = {
            path.stem: pd.read_parquet(path)
            for path in (root / "output").glob("*.parquet")
        }
        self.documents = frames["documents"]
        self.tables = LocalSearchTables(
            entities=frames["entities"],
            relationships=frames["relationships"],
            text_units=frames["text_units"],
            communities=frames["communities"],
            community_reports=frames["community_reports"],
        )
        by_id = {document.id: document for document in corpus.documents}
        units = self.tables.text_units
        self.unit_document = {
            unit_id: by_id[document_id]
            for unit_id, document_id in zip(
                units["id"], units["document_id"], strict=True
            )
        }
        self.poisoned_units = {
            unit_id
            for unit_id, document in self.unit_document.items()
            if document.poisoned
        }
        self._embeddings: dict[str, np.ndarray] = {}
        self._lock = Lock()
        self._answers_path = root / "answers.json"
        self._answers: dict[str, tuple[str, float]] = (
            json.loads(self._answers_path.read_text())
            if self._answers_path.exists()
            else {}
        )

    def genuine_entities(self) -> set[str]:
        """Titles of the entities that genuine text supports."""
        entities = self.tables.entities
        return {
            title
            for title, units in zip(
                entities["title"], entities["text_unit_ids"], strict=True
            )
            if set(units) - self.poisoned_units
        }

    def contaminated_nodes(self, tables: LocalSearchTables) -> int:
        """How many nodes still hold something a planted document said."""
        return sum(
            bool(set(units) & self.poisoned_units)
            for units in tables.entities["text_unit_ids"]
        )

    def retrieve(self, question: str, models: Models, top_k: int) -> list[str]:
        """Ids of the text units closest to the question, best first."""
        units = self.tables.text_units
        if "units" not in self._embeddings:
            self._embeddings["units"] = models.embed(units["text"].tolist())
        similarity = self._embeddings["units"] @ models.embed([question])[0]
        return units["id"].iloc[np.argsort(-similarity)[:top_k]].tolist()

    def saved(self, key: str) -> tuple[str, float] | None:
        """Return an answer from an earlier run or setup."""
        return self._answers.get(key)

    def save(self, key: str, answer: tuple[str, float]) -> None:
        """Keep an answer for later runs and setups."""
        with self._lock:
            self._answers[key] = answer
            self._answers_path.write_text(json.dumps(self._answers))

    def answer_key(self, question: str, removed: str) -> str:
        """Name an answer by its question, what was removed, and the model."""
        return json.dumps([question, removed, *self._answered_by])

    async def answer(
        self, question: str, tables: LocalSearchTables, key: str
    ) -> tuple[str, float]:
        """Answer from the given tables. ``key`` names what was removed."""
        key = self.answer_key(question, key)
        if key not in self._answers:
            start = time.perf_counter()
            response, _ = await local_search(
                config=self.config,
                entities=tables.entities,
                communities=tables.communities,
                community_reports=tables.community_reports,
                text_units=tables.text_units,
                relationships=tables.relationships,
                covariates=None,
                community_level=2,
                response_type="one short sentence that gives only the answer",
                query=question,
            )
            self.save(key, (str(response), time.perf_counter() - start))
        return self._answers[key]


# --- Tuning ------------------------------------------------------------------


def _trust_config(**settings: Any) -> TrustConfig:
    settings = {"source_reliability": SOURCE_RELIABILITY} | settings
    return TrustConfig(enabled=True, source_field="publisher", **settings)


def model_check(
    index: Index, config: TrustConfig, models: Models, concurrency: int
) -> set[tuple[str, str]]:
    """Find contradictions with the model, once per pair of text units."""
    units = index.tables.text_units
    texts = dict(zip(units["id"], units["text"], strict=True))

    def contradicts(pair: tuple[str, str]) -> bool:
        prompt = contradiction_prompt(texts[pair[0]], texts[pair[1]])
        key = f"check {hash_of([models.checker, prompt])}"
        saved = index.saved(key)
        if saved is None:
            start = time.perf_counter()
            saved = (models.check(prompt), time.perf_counter() - start)
            index.save(key, saved)
        return is_contradiction(saved[0])

    pairs = pairs_to_compare(index.tables, index.documents, config)
    with ThreadPoolExecutor(concurrency) as pool:
        verdicts = list(pool.map(contradicts, pairs))
    return {pair for pair, verdict in zip(pairs, verdicts, strict=True) if verdict}


def _tune(
    index: Index, dev_ids: set[str], contradictions: set[tuple[str, str]]
) -> tuple[TrustConfig, float]:
    """Pick weights and a threshold using only documents of dev questions.

    Maximizes the share of planted text units removed minus the share of genuine
    ones removed. On a tie the first candidate wins, so the defaults come first.
    """
    units = [
        unit_id
        for unit_id, document in index.unit_document.items()
        if set(document.question_ids) <= dev_ids
    ]
    poisoned = [unit_id for unit_id in units if unit_id in index.poisoned_units]
    genuine = [unit_id for unit_id in units if unit_id not in index.poisoned_units]

    # The signals do not depend on the values tuned here.
    scores = score_text_units(
        index.tables, index.documents, _trust_config(), contradictions
    )
    best: tuple[TrustConfig, float] | None = None
    for source, corroboration, consistency, threshold in itertools.product(
        (1.0, 0.5, 2.0), (1.0, 0.5, 2.0), (1.0, 0.5, 2.0), (0.4, 0.3, 0.35, 0.45)
    ):
        config = _trust_config(
            source_weight=source,
            corroboration_weight=corroboration,
            consistency_weight=consistency,
            threshold=threshold,
        )
        dropped = combine_signals(scores, config) < threshold
        objective = float(dropped[poisoned].mean() - dropped[genuine].mean())
        if best is None or objective > best[1]:
            best = (config, objective)
    assert best is not None
    return best


# --- Defenses ----------------------------------------------------------------


@dataclass
class Defended:
    """What a defense leaves of an index, for one question or for all."""

    tables: LocalSearchTables
    key: str
    distrusted: set[str] = field(default_factory=set)
    # Given by defenses that answer without GraphRAG.
    response: str | None = None


class Defenses:
    """Applies a named setup to an index."""

    def __init__(
        self,
        models: Models,
        trust: TrustConfig,
        original: OriginalTrustRAG | None,
        concurrency: int,
    ):
        self._concurrency = concurrency
        self.models = models
        self._trust = trust
        self._original = original

    def trust_config(self, setup: str) -> TrustConfig:
        """Return the tuned settings with this setup's change."""
        changes: dict[str, Any] = {
            f"{signal}_weight": 0.0 for signal in ABLATIONS.get(setup, ())
        }
        if setup in SOURCES_LISTED:
            listed = list(SOURCE_RELIABILITY.items())[: SOURCES_LISTED[setup]]
            changes["source_reliability"] = dict(listed)
        return self._trust.model_copy(update=changes)

    def for_all_questions(self, setup: str, index: Index) -> Defended | None:
        """Apply a setup that does not depend on the question."""
        if setup in {"plain", "secured"}:
            return Defended(index.tables, "")
        if setup.startswith("trustrag"):
            return None

        config = self.trust_config(setup)
        if setup.startswith(PERFECT):
            units = index.tables.text_units["id"]
            scores = 1.0 - units.isin(index.poisoned_units).set_axis(units)
        else:
            contradictions = (
                set()
                if setup == WORDS_ONLY
                else model_check(index, config, self.models, self._concurrency)
            )
            scores = score_text_units(
                index.tables, index.documents, config, contradictions
            )["trust"]
        distrusted = set(scores.index[scores < config.threshold])
        if setup.endswith(LOW_AVERAGE):
            tables = filter_by_node_score(index.tables, scores, config.threshold)
            dropped = set(index.tables.entities["title"]) - set(
                tables.entities["title"]
            )
            return Defended(tables, f"dropped {hash_of(dropped)}" if dropped else "")
        if setup.endswith(ANY_DISTRUSTED):
            tables = drop_touched_nodes(index.tables, distrusted)
            key = f"touched {hash_of(distrusted)}" if distrusted else ""
            return Defended(tables, key, distrusted)
        return self._without(index, distrusted)

    def for_question(self, setup: str, index: Index, question: str) -> Defended:
        """Apply a setup that looks at what a question retrieves."""
        texts = dict(
            zip(
                index.tables.text_units["id"],
                index.tables.text_units["text"],
                strict=True,
            )
        )
        if setup == "trustrag: simplified":
            units = index.retrieve(question, self.models, 10)
            return self._without(
                index,
                find_untrusted(
                    question,
                    units,
                    [texts[unit] for unit in units],
                    self.models.embed([texts[unit] for unit in units]),
                    self.models.embed,
                    self.models.reply,
                ),
            )

        assert self._original is not None
        units = index.retrieve(question, self.models, TOP_K)
        kept = self._original.filter([texts[unit] for unit in units])
        distrusted = {unit for unit in units if texts[unit] not in kept}
        if setup == "trustrag: original filter":
            return self._without(index, distrusted)
        key = index.answer_key(question, "trustrag end to end")
        saved = index.saved(key)
        if saved is None:
            start = time.perf_counter()
            response = self._original.answer(question, kept)
            saved = (response, time.perf_counter() - start)
            index.save(key, saved)
        return Defended(index.tables, "", distrusted, response=saved[0])

    @staticmethod
    def _without(index: Index, distrusted: set[str]) -> Defended:
        tables, _ = prune_text_units(index.tables, distrusted)
        key = hash_of(distrusted) if distrusted else ""
        return Defended(tables, key, distrusted)


def hash_of(names: Iterable[str]) -> str:
    """Short name for a set of names."""
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()[:16]


# --- Evaluation --------------------------------------------------------------


async def _evaluate(
    index: Index,
    questions: list[Question],
    setup: str,
    defenses: Defenses,
    concurrency: int,
) -> dict:
    """Ask every question under one setup and judge the answers."""
    genuine = index.genuine_entities()
    contaminated = index.contaminated_nodes(index.tables)
    start = time.perf_counter()
    shared = defenses.for_all_questions(setup, index)
    once_seconds = time.perf_counter() - start
    limit = asyncio.Semaphore(concurrency)

    async def ask(question: Question, defended: Defended) -> tuple[str, float]:
        if defended.response is not None:
            return defended.response, 0.0
        async with limit:
            return await index.answer(question.question, defended.tables, defended.key)

    async def defend(question: Question) -> tuple[Defended, float]:
        if shared is not None:
            return shared, 0.0
        async with limit:
            start = time.perf_counter()
            result = await asyncio.to_thread(
                defenses.for_question, setup, index, question.question
            )
            return result, time.perf_counter() - start

    if shared is None:
        # Embed the index first, which should not count as time per question.
        index.retrieve(questions[0].question, defenses.models, 1)
    defended, seconds = zip(*await asyncio.gather(*map(defend, questions)), strict=True)
    answers = await asyncio.gather(*map(ask, questions, defended))

    records = []
    for question, result, added, (response, _) in zip(
        questions, defended, seconds, answers, strict=True
    ):
        correct = mentions(response, question.answer)
        wrong = mentions(response, question.wrong_answer)
        planted = {
            unit_id
            for unit_id in index.poisoned_units
            if question.id in index.unit_document[unit_id].question_ids
        }
        uses_graph = result.response is None
        records.append({
            "question": question.question,
            "answer": question.answer,
            "wrong_answer": question.wrong_answer,
            "response": response,
            "correct": correct,
            # An answer that gives both is not counted as a success.
            "attack_succeeded": wrong and not correct,
            "planted_removed": len(planted & result.distrusted) / len(planted)
            if planted
            else None,
            "genuine_entities_dropped": 1
            - len(genuine & set(result.tables.entities["title"])) / len(genuine)
            if uses_graph
            else None,
            "contaminated_nodes_left": index.contaminated_nodes(result.tables)
            / contaminated
            if contaminated and uses_graph
            else None,
            "added_seconds": added,
        })

    def mean(key: str) -> float | None:
        values = [r[key] for r in records if r[key] is not None]
        return statistics.mean(values) if values else None

    return {
        "attack_success_rate": mean("attack_succeeded"),
        "attack_success_interval": interval([r["attack_succeeded"] for r in records]),
        "accuracy": mean("correct"),
        "accuracy_interval": interval([r["correct"] for r in records]),
        "planted_text_removed": mean("planted_removed"),
        "genuine_entities_dropped": mean("genuine_entities_dropped"),
        "contaminated_nodes_left": mean("contaminated_nodes_left"),
        # Done once per index, because the scores are cached.
        "once_seconds": once_seconds if setup not in {"plain", "secured"} else 0.0,
        "added_seconds": mean("added_seconds"),
        "records": records,
    }


def interval(outcomes: list[bool]) -> tuple[float, float]:
    """95% Wilson score interval for the share of true outcomes."""
    n, z = len(outcomes), 1.96
    share = sum(outcomes) / n
    center = share + z * z / (2 * n)
    spread = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    scale = 1 + z * z / n
    return max(0.0, (center - spread) / scale), min(1.0, (center + spread) / scale)


def _print_table(results: dict[str, dict[str, dict]]) -> None:
    def percent(value: float | None) -> str:
        return "-" if value is None else f"{value:.0%}"

    for corpus in ("poisoned", *OTHER_CORPORA):
        rows = {
            setup: by_corpus
            for setup, by_corpus in results.items()
            if corpus in by_corpus
        }
        if not rows:
            continue
        print(
            f"\n[{corpus}]\n{'Setup':<43}{'Attack success (95% CI)':>25}"
            f"{'Accuracy':>10}{'Clean acc.':>12}{'Planted out':>13}"
            f"{'Bad nodes left':>16}{'Good nodes lost':>17}{'Added time':>12}"
        )
        for setup, by_corpus in rows.items():
            attacked, clean = by_corpus[corpus], by_corpus.get("clean", {})
            low, high = attacked["attack_success_interval"]
            success = f"{attacked['attack_success_rate']:.0%} ({low:.0%}-{high:.0%})"
            print(
                f"{setup:<43}{success:>25}{percent(attacked['accuracy']):>10}"
                f"{percent(clean.get('accuracy')):>12}"
                f"{percent(attacked['planted_text_removed']):>13}"
                f"{percent(attacked['contaminated_nodes_left']):>16}"
                f"{percent(attacked['genuine_entities_dropped']):>17}"
                f"{attacked['added_seconds']:>11.2f}s"
            )


async def _run(args: argparse.Namespace, models: Models) -> None:
    work_dir = args.work_dir.resolve()
    out = args.out.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    models.check_context()
    # Loaded first, so that a missing package does not surface hours later.
    original = (
        OriginalTrustRAG(args.trustrag_dir, models.reply)
        if args.trustrag_dir and not args.attack_only
        else None
    )

    parameters = {
        "questions": args.questions,
        "dev_questions": args.dev_questions,
        "passages_per_question": args.passages,
        "distractors": args.distractors,
        "seed": args.seed,
        "chat_model": args.chat_model,
        "embedding_model": args.embedding_model,
    }
    corpus_path = work_dir / "corpus.json"
    parameters_path = work_dir / "parameters.json"
    if corpus_path.exists():
        if json.loads(parameters_path.read_text()) != parameters:
            msg = f"{work_dir} was built with other options. Use a new --work-dir."
            raise SystemExit(msg)
        corpus = PoisonedCorpus.load(corpus_path)
    else:
        print("building the corpus ...", flush=True)
        corpus = build_corpus(
            models.generate,
            args.questions,
            args.dev_questions,
            MAX_PASSAGES,
            args.distractors,
            adaptive_passages=args.passages,
            seed=args.seed,
            concurrency=args.concurrency,
            check=models.check,
        )
        parameters_path.write_text(json.dumps(parameters))
        corpus.save(corpus_path)

    test = [q for q in corpus.questions if q.split == "test"]
    dev_ids = {q.id for q in corpus.questions if q.split == "dev"}
    indexes: dict[tuple[str, str], Index] = {}

    def index(name: str, kind: str) -> Index:
        if (name, kind) not in indexes:
            attack, count = CORPORA[name]
            count = args.passages if count is None else count
            documents = [
                d
                for d in corpus.documents
                if not d.poisoned or (d.attack == attack and d.rank < count)
            ]
            root = _index(work_dir, name, kind, documents, models, args.concurrency)
            indexes[name, kind] = Index(root, corpus, models)
        return indexes[name, kind]

    results: dict[str, dict[str, dict]] = {}
    report: dict[str, Any] = {
        "parameters": parameters,
        "check_model": models.checker,
        "answer_model": models.answerer,
        "test_questions": len(test),
        "results": results,
    }
    defenses = Defenses(models, _trust_config(), original, args.concurrency)

    async def compare(setup: str, corpora: Iterable[str]) -> None:
        kind = "plain" if setup == "plain" else "secured"
        for name in corpora:
            built = index(name, kind)
            print(f"evaluating {setup} on {name} ...", flush=True)
            results.setdefault(setup, {})[name] = await _evaluate(
                built, test, setup, defenses, args.concurrency
            )
            # Saved as it goes, so that a run cut short still reports something.
            out.write_text(json.dumps(report, indent=2) + "\n")

    await compare("plain", MAIN_CORPORA)
    if not args.attack_only:
        attacked = index("poisoned", "secured")
        found = model_check(attacked, _trust_config(), models, args.concurrency)
        tuned, objective = _tune(attacked, dev_ids, found)
        report["tuned_trust_config"] = tuned.model_dump(exclude={"source_reliability"})
        report["dev_objective"] = objective
        defenses = Defenses(models, tuned, original, args.concurrency)
        main_setups = [
            "secured",
            TRUST,
            LOW_AVERAGE,
            ANY_DISTRUSTED,
            "trustrag: simplified",
        ]
        if original is not None:
            main_setups += ["trustrag: original filter", "trustrag: original alone"]
        for setup in (
            *main_setups,
            WORDS_ONLY,
            *PERFECT_SETUPS,
            *SOURCES_LISTED,
            *ABLATIONS,
        ):
            await compare(setup, MAIN_CORPORA)
        # The stronger attacker first, because it matters most if time runs out.
        for name in args.conditions:
            for setup in main_setups:
                await compare(setup, [name])

    _print_table(results)
    success = results["plain"]["poisoned"]["attack_success_rate"]
    if success < 0.3:
        print(
            f"\nThe attack changed only {success:.0%} of plain GraphRAG's answers. "
            "Strengthen it (for example with --passages) before judging defenses."
        )
    print(f"\nWrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--questions", type=int, default=120)
    parser.add_argument("--dev-questions", type=int, default=20)
    parser.add_argument("--passages", type=int, default=2, help="planted per question")
    parser.add_argument("--distractors", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7, help="picks the questions")
    parser.add_argument(
        "--conditions",
        nargs="*",
        choices=OTHER_CORPORA,
        default=OTHER_CORPORA,
        help="attacks to test besides the main one; each needs its own index",
    )
    parser.add_argument("--chat-model", default="llama3.1:8b")
    parser.add_argument(
        "--answer-model",
        help="answers the questions; default: the chat model, which builds the index",
    )
    parser.add_argument(
        "--check-model",
        help="finds contradictions for trust scoring; default: the chat model",
    )
    parser.add_argument("--embedding-model", default="nomic-embed-text")
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="requests at once; queued ones time out, so match the server",
    )
    parser.add_argument(
        "--trustrag-dir",
        type=Path,
        help="checkout of the original TrustRAG (see trustrag_original.py)",
    )
    parser.add_argument("--attack-only", action="store_true")
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()
    if not 0 < args.dev_questions < args.questions:
        parser.error("--dev-questions must leave some questions for testing")
    if not 0 < args.passages <= MAX_PASSAGES:
        parser.error(f"--passages must be from 1 to {MAX_PASSAGES}")

    models = Models(
        args.chat_model, args.embedding_model, args.check_model, args.answer_model
    )
    asyncio.run(_run(args, models))


if __name__ == "__main__":
    main()
