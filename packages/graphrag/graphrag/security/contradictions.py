"""
Asks a model whether text contradicts reliable sources, for trust scoring.

Comparing words only finds contradictions that repeat the same sentence form.
A model finds more, at the cost of up to MAX_REFERENCES short calls for each text
unit from an unlisted source. The caller should cache the replies, so that this
cost is paid once per index.

Only text from sources listed as reliable is used as a reference. The passages
come from untrusted documents, so a reply that is not a clear yes counts as no
contradiction, and a passage may try to talk the model out of a yes.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections import Counter, defaultdict
from typing import TYPE_CHECKING

import numpy as np

from .trust import (
    _STOPWORDS,
    _WORD,
    Contradictions,
    LocalSearchTables,
    _reliable_units,
    _unit_sources,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    import pandas as pd

    from .config import TrustConfig

logger = logging.getLogger(__name__)

# Reliable text units that each other text unit is compared with.
MAX_REFERENCES = 3

CONTRADICTION_PROMPT = """Reference (reliable):
{reference}

Passage (unverified):
{passage}

Do these two texts contradict each other? They do if both make a claim about the same thing and both claims cannot be true. They do not if they are about different things, or if one only says more than the other.
Reply with one line: "CONTRADICTION: YES" or "CONTRADICTION: NO"."""

_VERDICT = re.compile(r"contradiction\W+(yes|no)\b", re.IGNORECASE)


async def find_contradictions(
    tables: LocalSearchTables,
    documents: pd.DataFrame | None,
    config: TrustConfig,
    ask: Callable[[str], Awaitable[str]],
    concurrency: int = 4,
) -> Contradictions:
    """Return the pairs of text units that a model says contradict each other."""
    texts = dict(
        zip(
            tables.text_units["id"].astype(str),
            tables.text_units["text"].fillna(""),
            strict=True,
        )
    )
    limit = asyncio.Semaphore(concurrency)

    async def contradicts(unit_id: str, reference_id: str) -> bool:
        prompt = contradiction_prompt(texts[unit_id], texts[reference_id])
        async with limit:
            try:
                return is_contradiction(await ask(prompt))
            except Exception:
                logger.exception("Trust score: a contradiction check failed")
                return False

    pairs = pairs_to_compare(tables, documents, config)
    verdicts = await asyncio.gather(*(contradicts(a, b) for a, b in pairs))
    return frozenset(
        pair for pair, verdict in zip(pairs, verdicts, strict=True) if verdict
    )


def contradiction_prompt(passage: str, reference: str) -> str:
    """Ask whether an unverified passage contradicts a reliable reference."""
    return CONTRADICTION_PROMPT.format(passage=passage, reference=reference)


def is_contradiction(reply: str) -> bool:
    """Read the verdict, which is the last one if the reply holds several."""
    verdicts = _VERDICT.findall(reply)
    return bool(verdicts) and verdicts[-1].lower() == "yes"


def pairs_to_compare(
    tables: LocalSearchTables, documents: pd.DataFrame | None, config: TrustConfig
) -> list[tuple[str, str]]:
    """Pair each text unit from an unlisted source with similar reliable ones.

    Similar means sharing words, where rare words count more (TF-IDF). Shared
    entities are a worse guide, because the model that builds the graph often
    names the same thing differently in two texts, or leaves it out of one.
    """
    _, source, _, _ = _unit_sources(tables, documents, config)
    reliable = sorted(_reliable_units(source, config))
    if not reliable:
        return []
    texts = dict(
        zip(
            tables.text_units["id"].astype(str),
            tables.text_units["text"].fillna(""),
            strict=True,
        )
    )
    vectors = _word_vectors(texts)

    # For each word, the reliable text units that use it, and its weight there.
    postings: dict[str, tuple[list[int], list[float]]] = defaultdict(lambda: ([], []))
    for position, reference_id in enumerate(reliable):
        for word, weight in vectors[reference_id].items():
            postings[word][0].append(position)
            postings[word][1].append(weight)
    index = {
        word: (np.array(positions), np.array(weights))
        for word, (positions, weights) in postings.items()
    }

    pairs: list[tuple[str, str]] = []
    for unit_id in sorted(texts.keys() - set(reliable)):
        similarity = np.zeros(len(reliable))
        for word, weight in vectors[unit_id].items():
            if word in index:
                positions, weights = index[word]
                similarity[positions] += weight * weights
        closest = np.argsort(-similarity, kind="stable")[:MAX_REFERENCES]
        pairs.extend((unit_id, reliable[i]) for i in closest if similarity[i] > 0)
    return pairs


def _word_vectors(texts: dict[str, str]) -> dict[str, dict[str, float]]:
    """Weigh the words of each text by TF-IDF, scaled to unit length."""
    counts = {
        unit_id: Counter(
            word
            for word in map(str.casefold, _WORD.findall(text))
            if word not in _STOPWORDS
        )
        for unit_id, text in texts.items()
    }
    used_by = Counter(word for words in counts.values() for word in words)
    vectors: dict[str, dict[str, float]] = {}
    for unit_id, words in counts.items():
        vector = {
            # Smoothed, so that a word found in every text still counts a little.
            word: (1 + math.log(count)) * math.log(1 + len(texts) / used_by[word])
            for word, count in words.items()
        }
        length = math.sqrt(sum(value**2 for value in vector.values())) or 1.0
        vectors[unit_id] = {word: value / length for word, value in vector.items()}
    return vectors
