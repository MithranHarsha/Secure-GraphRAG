"""
Trust scoring for GraphRAG local search.

Defends against corpus poisoning: a few false documents that try to change the
answers. Three design choices matter:

- Text units are scored, not nodes. GraphRAG merges what several documents say
  about an entity into one description, so a node can be partly false. Scoring
  the text units first shows which part of a node to distrust.
- Independent sources are counted, not documents. Documents from one source, or
  that nearly repeat each other, count once.
- Only sources listed as reliable can support or contradict other text. Anyone
  can add documents under new names, so unlisted sources never outvote anything,
  however many agree.
- Signals are combined as log-odds, so one with nothing to say (0.5) leaves the
  score unchanged, and any signal can be switched off by setting its weight to 0.

Everything here is plain text and graph processing. No model is called, but
contradictions that a model found (see contradictions.py) can be passed in.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import re
from collections import OrderedDict, defaultdict
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field, replace
from itertools import combinations
from threading import Lock
from typing import TYPE_CHECKING, Any

import pandas as pd

from .prompt_injection_detector import PromptInjectionDetector

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .config import SecurityConfig, TrustConfig

logger = logging.getLogger(__name__)

SIGNALS = ("source", "risk", "corroboration", "consistency")

# Entities found in more text units than this say little about which units make
# related claims, and comparing every pair would be slow.
MAX_UNITS_PER_ENTITY = 100
# Rebuilt descriptions are limited to this many sentences.
MAX_DESCRIPTION_SENTENCES = 5
# Scores of this many indexes and settings are kept in memory.
MAX_CACHED_SCORES = 4

_score_cache: OrderedDict[str, pd.DataFrame] = OrderedDict()
_score_cache_lock = Lock()

# Pairs of text unit ids.
Contradictions = AbstractSet[tuple[str, str]]

_FLAGGED_RISK = 0.1
_NEUTRAL = 0.5
_WORD = re.compile(r"\w+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_ROW_SUFFIX = re.compile(r" \(\d+\)$")
_PRONOUNS = frozenset({"he", "she", "it", "they", "his", "her", "its", "their"})
_STOPWORDS = _PRONOUNS | frozenset([
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "of",
    "in",
    "on",
    "at",
    "to",
    "for",
    "from",
    "by",
    "with",
    "as",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "has",
    "have",
    "had",
    "this",
    "that",
    "these",
    "those",
    "which",
    "who",
    "whom",
    "whose",
    "also",
    "not",
])


@dataclass
class LocalSearchTables:
    """The index tables that local search builds its context from."""

    entities: pd.DataFrame
    relationships: pd.DataFrame
    text_units: pd.DataFrame
    communities: pd.DataFrame
    community_reports: pd.DataFrame
    covariates: pd.DataFrame | None = None


@dataclass
class PruneStats:
    """What removing distrusted text units changed."""

    text_units_dropped: int = 0
    entities_dropped: list[str] = field(default_factory=list)
    entities_rebuilt: list[str] = field(default_factory=list)
    relationships_dropped: int = 0
    reports_dropped: int = 0


@dataclass(frozen=True)
class _Statement:
    """
    What one sentence says about its subject.

    ``specifics`` are the words that could be the disputed value: names and
    numbers.
    """

    subject: str
    words: frozenset[str]
    specifics: frozenset[str]


def apply_trust(
    tables: LocalSearchTables,
    documents: pd.DataFrame | None,
    config: SecurityConfig,
    contradictions: Contradictions = frozenset(),
) -> LocalSearchTables:
    """Remove what low-trust text units contributed to the search tables."""
    scores = _cached_scores(tables, documents, config.trust, contradictions)
    distrusted = set(scores.index[scores["trust"] < config.trust.threshold])
    if not distrusted:
        return tables

    pruned, stats = prune_text_units(tables, distrusted)
    logger.info(
        "Trust score: dropped %d of %d text units, %d entities, %d relationships, "
        "and %d reports; rebuilt %d entity descriptions",
        stats.text_units_dropped,
        len(tables.text_units),
        len(stats.entities_dropped),
        stats.relationships_dropped,
        stats.reports_dropped,
        len(stats.entities_rebuilt),
    )
    return pruned


# --- Scoring -----------------------------------------------------------------


def _cached_scores(
    tables: LocalSearchTables,
    documents: pd.DataFrame | None,
    config: TrustConfig,
    contradictions: Contradictions,
) -> pd.DataFrame:
    """Score the text units, or reuse the scores if nothing they use changed."""
    key = _fingerprint(tables, documents, config, contradictions)
    with _score_cache_lock:
        if key in _score_cache:
            _score_cache.move_to_end(key)
            return _score_cache[key]
    scores = score_text_units(tables, documents, config, contradictions)
    with _score_cache_lock:
        _score_cache[key] = scores
        if len(_score_cache) > MAX_CACHED_SCORES:
            _score_cache.popitem(last=False)
    return scores


def _fingerprint(
    tables: LocalSearchTables,
    documents: pd.DataFrame | None,
    config: TrustConfig,
    contradictions: Contradictions,
) -> str:
    """Hash everything that score_text_units reads."""
    digest = hashlib.sha256(config.model_dump_json().encode())
    digest.update(str(sorted(contradictions)).encode())
    for frame, columns in (
        (tables.text_units, ("id", "text", "document_id")),
        (tables.entities, ("title", "text_unit_ids")),
        (tables.relationships, ("text_unit_ids",)),
        (documents, ("id", "title", "raw_data", "security_findings")),
    ):
        for column in columns:
            digest.update(f"\0{column}\0".encode())
            if frame is None or column not in frame.columns:
                continue
            for value in frame[column]:
                # Long arrays are shortened by str(), so join their items.
                text = (
                    str(value)
                    if value is None or isinstance(value, float | str | dict)
                    else "\1".join(map(str, value))
                )
                digest.update(text.encode())
                digest.update(b"\0")
    return digest.hexdigest()


def score_text_units(
    tables: LocalSearchTables,
    documents: pd.DataFrame | None,
    config: TrustConfig,
    contradictions: Contradictions = frozenset(),
) -> pd.DataFrame:
    """
    Score every text unit between 0 and 1.

    ``contradictions`` are pairs of text unit ids known to contradict each
    other, in addition to those found here by comparing words.

    Returns a frame indexed by text unit id, with the source, one column per
    signal, and the combined ``trust``.
    """
    all_ids = [str(unit_id) for unit_id in tables.text_units["id"]]
    texts = dict(zip(all_ids, tables.text_units["text"].fillna(""), strict=True))
    unit_ids = list(texts)
    titles_by_unit, units_by_title = _entity_links(tables.entities, texts)

    unit_documents, source, reliability, flagged_documents = _unit_sources(
        tables, documents, config
    )
    detector = PromptInjectionDetector()
    risk = {
        unit_id: _FLAGGED_RISK
        if unit_documents[unit_id] in flagged_documents or detector.scan(text)
        else _NEUTRAL
        for unit_id, text in texts.items()
    }

    related = {
        pair
        for units in units_by_title.values()
        if len(units) <= MAX_UNITS_PER_ENTITY
        for pair in combinations(sorted(units), 2)
    }
    group = _independent_groups(source, texts, related, config.duplicate_similarity)
    conflicts = _find_conflicts(texts, titles_by_unit, source, related)
    for a, b in contradictions:
        if a in conflicts and b in conflicts:
            conflicts[a].add(b)
            conflicts[b].add(a)
    supporters = _find_supporters(tables.relationships, texts, group, conflicts)

    vouched = _reliable_units(source, config)
    corroboration: dict[str, float] = {}
    support: dict[str, float] = {}
    for unit_id in unit_ids:
        # The most reliable text unit speaks for its whole group.
        by_group: dict[str, float] = {}
        for other in supporters[unit_id] & vouched:
            by_group[group[other]] = max(
                by_group.get(group[other], 0.0), reliability[other]
            )
        corroboration[unit_id] = 0.5 + 0.4 * (1 - 0.5 ** sum(by_group.values()))
        support[unit_id] = sum(_odds(r) for r in by_group.values())

    # Contradictions only lower the score, and only when a reliable source is
    # behind them. With equal evidence on both sides there is no telling who is
    # right, so the score stays neutral.
    consistency: dict[str, float] = {}
    for unit_id in unit_ids:
        own = _odds(reliability[unit_id]) + support[unit_id]
        against = max(
            (
                support[other] + (_odds(reliability[other]) if other in vouched else 0)
                for other in conflicts[unit_id]
            ),
            default=0.0,
        )
        consistency[unit_id] = min(_NEUTRAL, own / (own + against))

    scores = pd.DataFrame(
        {
            "source_name": source,
            "source": reliability,
            "risk": risk,
            "corroboration": corroboration,
            "consistency": consistency,
        },
        index=pd.Index(unit_ids),
    )
    scores["trust"] = combine_signals(scores, config)
    return scores


def combine_signals(scores: pd.DataFrame, config: TrustConfig) -> pd.Series:
    """Combine the signal columns into one trust score per row."""
    weights = {
        "source": config.source_weight,
        "risk": config.risk_weight,
        "corroboration": config.corroboration_weight,
        "consistency": config.consistency_weight,
    }
    return scores.apply(
        lambda row: _sigmoid(
            sum(weights[name] * math.log(_odds(row[name])) for name in SIGNALS)
        ),
        axis=1,
        result_type="reduce",
    ).astype(float)


def _odds(probability: float) -> float:
    clipped = min(max(probability, 0.01), 0.99)
    return clipped / (1 - clipped)


def _sigmoid(value: float) -> float:
    return 1 / (1 + math.exp(-value))


def _listed_sources(config: TrustConfig) -> dict[str, float]:
    """Return the configured reliability of each source by lowercase name."""
    # Without the source signal, every source is equally reliable everywhere.
    if config.source_weight == 0:
        return {}
    return {name.casefold(): r for name, r in config.source_reliability.items()}


def _reliable_units(source: dict[str, str], config: TrustConfig) -> set[str]:
    """Find the text units whose source is listed as more reliable than not."""
    listed = _listed_sources(config)
    return {
        unit_id
        for unit_id, name in source.items()
        if listed.get(name.casefold(), _NEUTRAL) > _NEUTRAL
    }


def _unit_sources(
    tables: LocalSearchTables, documents: pd.DataFrame | None, config: TrustConfig
) -> tuple[dict[str, str], dict[str, str], dict[str, float], set[str]]:
    """Return each text unit's document, source, and reliability.

    Also returns the ids of documents flagged for injection.
    """
    sources, flagged_documents = _document_info(documents, config)
    listed = _listed_sources(config)
    unlisted = config.default_source_reliability if config.source_weight else _NEUTRAL
    unit_documents: dict[str, str] = {}
    source: dict[str, str] = {}
    reliability: dict[str, float] = {}
    for unit_id, document_id in zip(
        tables.text_units["id"].astype(str),
        tables.text_units["document_id"].astype(str),
        strict=True,
    ):
        name = sources.get(document_id, document_id)
        value = listed.get(name.casefold(), unlisted)
        # Identical text has one id, even in several documents. It is as good as
        # its best source, or copying a document would take away its standing.
        if unit_id not in source or value > reliability[unit_id]:
            unit_documents[unit_id] = document_id
            source[unit_id] = name
            reliability[unit_id] = value
    return unit_documents, source, reliability, flagged_documents


def _entity_links(
    entities: pd.DataFrame, texts: dict[str, str]
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Map text units to the entities found in them, and back."""
    titles_by_unit: dict[str, set[str]] = defaultdict(set)
    units_by_title: dict[str, set[str]] = {}
    for title, unit_ids in zip(
        entities["title"], entities["text_unit_ids"], strict=True
    ):
        units = _as_set(unit_ids) & texts.keys()
        units_by_title[str(title)] = units
        for unit_id in units:
            titles_by_unit[unit_id].add(str(title))
    return titles_by_unit, units_by_title


def _document_info(
    documents: pd.DataFrame | None, config: TrustConfig
) -> tuple[dict[str, str], set[str]]:
    """Return each document's source, and the ids flagged for injection."""
    sources: dict[str, str] = {}
    flagged: set[str] = set()
    if documents is None:
        logger.warning(
            "Trust score: no documents table, so every document counts as its own source."
        )
        return sources, flagged

    for row in documents.to_dict("records"):
        document_id = str(row["id"])
        # Rows of one structured file are titled "file.csv (0)", "file.csv (1)".
        name = _ROW_SUFFIX.sub("", str(row.get("title") or document_id))
        if config.source_field:
            name = str(_as_dict(row.get("raw_data")).get(config.source_field) or name)
        sources[document_id] = name
        if "PROMPT_INJECTION" in str(row.get("security_findings") or ""):
            flagged.add(document_id)
    return sources, flagged


def _independent_groups(
    source: dict[str, str],
    texts: dict[str, str],
    related: set[tuple[str, str]],
    duplicate_similarity: float,
) -> dict[str, str]:
    """Group text units that share a source or nearly repeat each other."""
    parent = {unit_id: unit_id for unit_id in texts}

    def find(unit_id: str) -> str:
        while parent[unit_id] != unit_id:
            parent[unit_id] = parent[parent[unit_id]]
            unit_id = parent[unit_id]
        return unit_id

    first_of_source: dict[str, str] = {}
    for unit_id, name in source.items():
        parent[find(unit_id)] = find(first_of_source.setdefault(name, unit_id))

    words = {unit_id: _words(text) for unit_id, text in texts.items()}
    for a, b in related:
        union = len(words[a] | words[b])
        if union and len(words[a] & words[b]) / union >= duplicate_similarity:
            parent[find(a)] = find(b)
    return {unit_id: find(unit_id) for unit_id in texts}


def _find_supporters(
    relationships: pd.DataFrame,
    texts: dict[str, str],
    group: dict[str, str],
    conflicts: dict[str, set[str]],
) -> dict[str, set[str]]:
    """Find the independent text units that state the same relationship."""
    supporters: dict[str, set[str]] = {unit_id: set() for unit_id in texts}
    for unit_ids in relationships["text_unit_ids"]:
        units = _as_set(unit_ids) & texts.keys()
        if len(units) > MAX_UNITS_PER_ENTITY:
            continue
        for a, b in combinations(units, 2):
            if group[a] != group[b] and b not in conflicts[a]:
                supporters[a].add(b)
                supporters[b].add(a)
    return supporters


def _find_conflicts(
    texts: dict[str, str],
    titles_by_unit: dict[str, set[str]],
    source: dict[str, str],
    related: set[tuple[str, str]],
) -> dict[str, set[str]]:
    """Find text units from different sources that contradict each other."""
    statements = {
        unit_id: _statements(text, titles_by_unit.get(unit_id, set()))
        for unit_id, text in texts.items()
    }
    conflicts: dict[str, set[str]] = {unit_id: set() for unit_id in texts}
    for a, b in related:
        if source[a] != source[b] and any(
            _contradicts(x, y) for x in statements[a] for y in statements[b]
        ):
            conflicts[a].add(b)
            conflicts[b].add(a)
    return conflicts


def _contradicts(a: _Statement, b: _Statement) -> bool:
    """
    Whether two statements say the same thing about a subject but for a value.

    This is a word-level heuristic: "X was born in Paris in 1950" against "X was
    born in Rome in 1950". It cannot tell a contradiction from two true facts
    of the same form, and it misses contradictions in different words.
    """
    if a.subject != b.subject:
        return False
    shared = a.words & b.words
    if len(shared) < 2 or len(shared) / min(len(a.words), len(b.words)) < 0.5:
        return False
    return bool(a.specifics - b.words) and bool(b.specifics - a.words)


def _statements(text: str, titles: set[str]) -> list[_Statement]:
    """Split text into statements about the entities found in it."""
    mention = _mention_pattern(titles)
    if mention is None:
        return []

    statements = []
    subject: str | None = None
    for sentence in _SENTENCE_END.split(text):
        tokens = _WORD.findall(sentence)
        if not tokens:
            continue
        # A sentence that opens with a pronoun continues with the last subject.
        if tokens[0].casefold() not in _PRONOUNS:
            match = mention.search(sentence)
            subject = match.group().casefold() if match else None
        if subject is None:
            continue

        ignored = _STOPWORDS | set(_WORD.findall(subject))
        words = {token.casefold() for token in tokens} - ignored
        specifics = {
            token.casefold()
            for token in tokens
            if token[0].isupper() or token[0].isdigit()
        } - ignored
        statements.append(_Statement(subject, frozenset(words), frozenset(specifics)))
    return statements


def _mention_pattern(titles: Iterable[str]) -> re.Pattern[str] | None:
    """Match any of the titles, preferring the longest."""
    names = sorted((t for t in titles if t.strip()), key=len, reverse=True)
    if not names:
        return None
    return re.compile(
        rf"(?<!\w)(?:{'|'.join(map(re.escape, names))})(?!\w)", re.IGNORECASE
    )


def _words(text: str) -> set[str]:
    return {word.casefold() for word in _WORD.findall(text)} - _STOPWORDS


# --- Pruning -----------------------------------------------------------------


def prune_text_units(
    tables: LocalSearchTables, distrusted: set[str]
) -> tuple[LocalSearchTables, PruneStats]:
    """
    Remove text units, and everything they contributed, from the tables.

    Entities and relationships with no other support are dropped. Those with
    mixed support get a new description, made of the sentences about them in the
    remaining text, because the stored one blends in the distrusted text.
    Community reports that blend it in cannot be separated, so they are dropped.
    """
    stats = PruneStats()
    unit_ids = tables.text_units["id"].astype(str)
    text_units = tables.text_units[~unit_ids.isin(distrusted)]
    stats.text_units_dropped = len(tables.text_units) - len(text_units)
    texts = dict(
        zip(text_units["id"].astype(str), text_units["text"].fillna(""), strict=True)
    )

    entity_rows = []
    touched_entities: set[str] = set()
    for row in tables.entities.to_dict("records"):
        units = _as_set(row["text_unit_ids"])
        if units & distrusted:
            touched_entities.add(str(row["id"]))
            if units <= distrusted:
                stats.entities_dropped.append(row["title"])
                continue
            stats.entities_rebuilt.append(row["title"])
            row["text_unit_ids"] = _without(row["text_unit_ids"], distrusted)
            row["description"] = _describe([row["title"]], units, texts)
        entity_rows.append(row)

    dropped_titles = set(stats.entities_dropped)
    relationship_rows = []
    for row in tables.relationships.to_dict("records"):
        units = _as_set(row["text_unit_ids"])
        if (
            row["source"] in dropped_titles
            or row["target"] in dropped_titles
            or (units and units <= distrusted)
        ):
            stats.relationships_dropped += 1
            continue
        if units & distrusted:
            row["text_unit_ids"] = _without(row["text_unit_ids"], distrusted)
            row["description"] = _describe([row["source"], row["target"]], units, texts)
        relationship_rows.append(row)

    contaminated = {
        community
        for community, units, entity_ids in zip(
            tables.communities["community"],
            tables.communities["text_unit_ids"],
            tables.communities["entity_ids"],
            strict=True,
        )
        if _as_set(units) & distrusted or _as_set(entity_ids) & touched_entities
    }
    reports = tables.community_reports
    kept_reports = reports[~reports["community"].isin(contaminated)]
    stats.reports_dropped = len(reports) - len(kept_reports)

    covariates = tables.covariates
    if covariates is not None and "text_unit_id" in covariates.columns:
        covariates = covariates[~covariates["text_unit_id"].isin(distrusted)]

    pruned = replace(
        tables,
        text_units=text_units,
        entities=pd.DataFrame(entity_rows, columns=tables.entities.columns),
        relationships=pd.DataFrame(
            relationship_rows, columns=tables.relationships.columns
        ),
        community_reports=kept_reports,
        covariates=covariates,
    )
    return pruned, stats


def _describe(names: list[str], units: set[str], texts: dict[str, str]) -> str:
    """Quote the sentences that mention every name in the given text units."""
    patterns = [p for p in (_mention_pattern([str(name)]) for name in names) if p]
    sentences: dict[str, None] = {}
    for unit_id in sorted(units & texts.keys()):
        for sentence in _SENTENCE_END.split(texts[unit_id]):
            if patterns and all(p.search(sentence) for p in patterns):
                sentences.setdefault(sentence.strip())
    return " ".join(list(sentences)[:MAX_DESCRIPTION_SENTENCES])


def _without(unit_ids: Any, distrusted: set[str]) -> list[str]:
    return [str(u) for u in unit_ids if str(u) not in distrusted]


def _as_set(value: Any) -> set[str]:
    """Read a list column, which is missing for some rows."""
    if value is None or isinstance(value, float | str):
        return set()
    return {str(item) for item in value}


def _as_dict(value: Any) -> dict[str, Any]:
    """Read raw_data, which CSV tables store as text."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        for parse in (json.loads, ast.literal_eval):
            try:
                parsed = parse(value)
            except (ValueError, SyntaxError):
                continue
            if isinstance(parsed, dict):
                return parsed
    return {}
