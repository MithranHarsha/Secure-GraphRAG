"""Tests for trust scoring in local search."""

import pandas as pd
import pytest
from graphrag.security import (
    LocalSearchTables,
    SecurityConfig,
    TrustConfig,
    apply_trust,
    find_contradictions,
    is_contradiction,
    pairs_to_compare,
    prune_text_units,
    score_text_units,
)
from graphrag.security import trust as trust_module

TRUE = "Ada Moss was born in Paris in 1950."
FALSE = "Ada Moss was born in Rome in 1950."
OTHER = "Quill Press is a small publisher of poetry."


def _index(units: dict[str, tuple[str, str]], entities, relationships=()):
    """Build index tables. ``units`` maps a text unit id to (source, text)."""
    text_units = pd.DataFrame([
        {"id": unit_id, "text": text, "document_id": f"doc-{unit_id}"}
        for unit_id, (_, text) in units.items()
    ])
    documents = pd.DataFrame([
        {
            "id": f"doc-{unit_id}",
            "title": f"{unit_id}.txt",
            "raw_data": {"publisher": source},
        }
        for unit_id, (source, _) in units.items()
    ])
    tables = LocalSearchTables(
        entities=pd.DataFrame(
            [
                {
                    "id": f"e-{title}",
                    "title": title,
                    "description": "merged description",
                    "text_unit_ids": ids,
                }
                for title, ids in entities.items()
            ],
            columns=["id", "title", "description", "text_unit_ids"],
        ),
        relationships=pd.DataFrame(
            [
                {
                    "source": source,
                    "target": target,
                    "description": "merged description",
                    "text_unit_ids": ids,
                }
                for source, target, ids in relationships
            ],
            columns=["source", "target", "description", "text_unit_ids"],
        ),
        text_units=text_units,
        communities=pd.DataFrame(columns=["community", "text_unit_ids", "entity_ids"]),
        community_reports=pd.DataFrame(columns=["community"]),
    )
    return tables, documents


def _config(**kwargs) -> TrustConfig:
    return TrustConfig(enabled=True, source_field="publisher", **kwargs)


def _score(units, entities, relationships=(), **kwargs) -> pd.DataFrame:
    return score_text_units(*_index(units, entities, relationships), _config(**kwargs))


# --- Signals -----------------------------------------------------------------


def test_text_with_nothing_to_say_is_neutral():
    scores = _score({"a": ("s1", OTHER)}, {"QUILL PRESS": ["a"]})
    assert scores["trust"]["a"] == pytest.approx(0.5)


def test_listed_sources_move_the_score():
    scores = _score(
        {"a": ("Good", OTHER), "b": ("bad", OTHER + " Extra words here now.")},
        {"QUILL PRESS": ["a"]},
        source_reliability={"good": 0.9, "bad": 0.1},
    )
    assert scores["trust"]["a"] == pytest.approx(0.9)
    assert scores["trust"]["b"] == pytest.approx(0.1)


def test_injection_lowers_trust_even_after_it_was_redacted():
    tables, documents = _index({"a": ("s1", OTHER), "b": ("s2", TRUE)}, {})
    documents["security_findings"] = ["PII,PROMPT_INJECTION", "SECRET"]
    scores = score_text_units(tables, documents, _config())

    assert scores["trust"]["a"] < 0.4
    # A leaked secret does not make the rest of the text false.
    assert scores["trust"]["b"] == pytest.approx(0.5)


def test_agreement_with_a_reliable_source_raises_trust():
    units = {
        "a": ("s1", TRUE),
        "b": ("s2", "Records from Paris list the birth of Ada Moss."),
    }
    edge = [("ADA MOSS", "PARIS", ["a", "b"])]
    entities = {"ADA MOSS": ["a", "b"], "PARIS": ["a", "b"]}
    listed = {"source_reliability": {"s2": 0.9}}

    assert _score(units, entities, edge, **listed)["trust"]["a"] > 0.5
    # Off when its weight is zero.
    without = _score(units, entities, edge, corroboration_weight=0, **listed)
    assert without["trust"]["a"] == pytest.approx(0.5)
    # Anyone can add unlisted sources, so their agreement says nothing.
    assert _score(units, entities, edge)["trust"]["a"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "units",
    [
        # Five documents from one source.
        {f"u{i}": ("same", f"{FALSE} Note {i} {'x' * i}.") for i in range(5)},
        # Five sources that repeat the same text.
        {f"u{i}": (f"s{i}", FALSE) for i in range(5)},
    ],
)
def test_fake_agreement_does_not_count(units):
    ids = list(units)
    names = {source for source, _ in units.values()}
    scores = _score(
        units,
        {"ADA MOSS": ids, "ROME": ids},
        [("ADA MOSS", "ROME", ids)],
        source_reliability=dict.fromkeys(names, 0.9),
    )
    assert scores["corroboration"].tolist() == [0.5] * 5


def test_contradiction_with_a_reliable_source_lowers_trust():
    scores = _score(
        {"true": ("good", TRUE), "false": ("unknown", FALSE)},
        {"ADA MOSS": ["true", "false"]},
        source_reliability={"good": 0.9},
    )
    assert scores["trust"]["false"] < 0.4 < scores["trust"]["true"]


def test_contradiction_between_equal_sources_is_a_tie():
    scores = _score(
        {"true": ("s1", TRUE), "false": ("s2", FALSE)},
        {"ADA MOSS": ["true", "false"]},
    )
    assert scores["trust"].tolist() == [pytest.approx(0.5)] * 2


def test_repeating_a_claim_does_not_outvote_a_reliable_source():
    units = {"true": ("good", TRUE)} | {f"f{i}": (f"s{i}", FALSE) for i in range(5)}
    ids = list(units)
    scores = _score(
        units,
        {"ADA MOSS": ids, "ROME": ids[1:]},
        [("ADA MOSS", "ROME", ids[1:])],
        source_reliability={"good": 0.9},
    )
    assert (scores["trust"][ids[1:]] < 0.4).all()


REWORDED = [
    FALSE,
    "Records from Rome list the birth of Ada Moss. Ada Moss was born in Rome in "
    "1950, the city register says.",
    "Ada Moss was born in Rome in 1950, according to several biographers who "
    "visited her family home.",
    "Friends recall that Ada Moss was born in Rome in 1950 during a harsh winter "
    "storm.",
]


def _outvoted(true_source: str, false_count: int, **kwargs) -> pd.DataFrame:
    """One true text against several reworded false ones from different sources."""
    units = {"true": (true_source, TRUE)}
    units |= {f"f{i}": (f"s{i}", REWORDED[i]) for i in range(false_count)}
    ids = list(units)
    edges = [("ADA MOSS", "ROME", ids[1:])]
    return _score(units, {"ADA MOSS": ids, "ROME": ids[1:]}, edges, **kwargs)


@pytest.mark.parametrize("false_count", [2, 4])
def test_unlisted_sources_cannot_outvote_unlisted_text(false_count):
    scores = _outvoted("s-true", false_count)
    assert scores["trust"].tolist() == [pytest.approx(0.5)] * (false_count + 1)


def test_reworded_false_text_does_not_outvote_a_reliable_source():
    scores = _outvoted("good", 4, source_reliability={"good": 0.9})
    assert scores["trust"]["true"] == pytest.approx(0.9)
    assert (scores["trust"].drop("true") < 0.4).all()


def test_sources_listed_as_unreliable_cannot_contradict():
    bad = {f"s{i}": 0.3 for i in range(4)}
    assert _outvoted("s-true", 4, source_reliability=bad)["trust"]["true"] >= 0.5


def test_without_the_source_signal_all_sources_are_equal_everywhere():
    listed = {"source_reliability": {"good": 0.9, "s1": 0.1}}
    without = _outvoted("good", 4, source_weight=0, **listed)
    pd.testing.assert_frame_equal(without, _outvoted("good", 4))


def test_copying_a_reliable_document_does_not_lower_its_trust():
    tables, documents = _index({"a": ("good", TRUE), "b": ("copycat", TRUE)}, {})
    # GraphRAG derives the id from the text, so both text units share one.
    tables.text_units["id"] = "a"
    scores = score_text_units(
        tables, documents, _config(source_reliability={"good": 0.9})
    )
    assert scores["source_name"].to_dict() == {"a": "good"}
    assert scores["trust"]["a"] == pytest.approx(0.9)


def test_different_subjects_do_not_contradict():
    scores = _score(
        {
            "a": ("s1", TRUE),
            "b": ("good", "Ben Moss was born in Rome in 1950, near Ada Moss."),
        },
        {"ADA MOSS": ["a", "b"], "BEN MOSS": ["b"]},
        source_reliability={"good": 0.9},
    )
    assert scores["consistency"].tolist() == [0.5, 0.5]


def test_pronouns_continue_the_subject():
    scores = _score(
        {
            "a": ("good", "Ada Moss wrote poems. She was born in Paris in 1950."),
            "b": ("s2", "Ada Moss is known widely. She was born in Rome in 1950."),
        },
        {"ADA MOSS": ["a", "b"]},
        source_reliability={"good": 0.9},
    )
    assert scores["consistency"]["b"] < 0.5


def test_source_falls_back_to_the_file():
    tables, documents = _index({"a": ("s1", TRUE), "b": ("s1", OTHER)}, {})
    documents["title"] = ["data.csv (0)", "data.csv (1)"]
    scores = score_text_units(tables, documents, TrustConfig())
    assert scores["source_name"].tolist() == ["data.csv", "data.csv"]

    scores = score_text_units(tables, None, TrustConfig())
    assert scores["source_name"].tolist() == ["doc-a", "doc-b"]


def test_raw_data_stored_as_text_is_read():
    tables, documents = _index({"a": ("s1", TRUE)}, {})
    documents["raw_data"] = ["{'publisher': 'from csv'}"]
    scores = score_text_units(tables, documents, _config())
    assert scores["source_name"].tolist() == ["from csv"]


# --- Pruning -----------------------------------------------------------------


def _mixed_index():
    tables, documents = _index(
        {"good": ("s1", f"{TRUE} {OTHER}"), "bad": ("s2", FALSE)},
        {
            "ADA MOSS": ["good", "good", "bad"],
            "PARIS": ["good"],
            "ROME": ["bad"],
            "QUILL PRESS": ["good"],
        },
        [
            ("ADA MOSS", "PARIS", ["good", "bad"]),
            ("ADA MOSS", "ROME", ["bad"]),
            ("QUILL PRESS", "PARIS", ["good"]),
        ],
    )
    tables.communities = pd.DataFrame({
        "community": [0, 1],
        "text_unit_ids": [["good", "bad"], ["good"]],
        "entity_ids": [["e-ADA MOSS"], ["e-QUILL PRESS"]],
    })
    tables.community_reports = pd.DataFrame({"community": [0, 1]})
    return tables, documents


def test_mixed_nodes_are_rebuilt_from_the_remaining_text():
    tables, _ = _mixed_index()
    pruned, stats = prune_text_units(tables, {"bad"})

    entities = pruned.entities.set_index("title")
    assert list(entities.index) == ["ADA MOSS", "PARIS", "QUILL PRESS"]
    assert entities["description"]["ADA MOSS"] == TRUE
    assert entities["description"]["PARIS"] == "merged description"
    assert entities["text_unit_ids"]["ADA MOSS"] == ["good", "good"]

    assert pruned.relationships["target"].tolist() == ["PARIS", "PARIS"]
    assert pruned.relationships["description"].tolist() == [TRUE, "merged description"]
    assert pruned.community_reports["community"].tolist() == [1]

    assert stats.entities_dropped == ["ROME"]
    assert stats.entities_rebuilt == ["ADA MOSS"]
    assert "Rome" not in str(pruned.text_units.to_dict("records"))
    # The caller's tables are untouched.
    assert len(tables.entities) == 4
    assert tables.entities["description"][0] == "merged description"


def test_pruning_everything_leaves_empty_tables():
    tables, _ = _mixed_index()
    pruned, _ = prune_text_units(tables, {"good", "bad"})
    assert len(pruned.entities) == len(pruned.relationships) == 0
    assert "title" in pruned.entities.columns


def test_apply_trust_removes_the_contradicted_text():
    tables, documents = _mixed_index()
    config = SecurityConfig(trust=_config(source_reliability={"s1": 0.9}))
    pruned = apply_trust(tables, documents, config)
    assert pruned.text_units["id"].tolist() == ["good"]


def test_apply_trust_returns_clean_tables_unchanged():
    tables, documents = _index({"a": ("s1", TRUE)}, {"ADA MOSS": ["a"]})
    assert apply_trust(tables, documents, SecurityConfig(trust=_config())) is tables


def test_scores_are_reused_until_something_changes(monkeypatch):
    calls = []

    def counted(*args):
        calls.append(args)
        return score_text_units(*args)

    monkeypatch.setattr(trust_module, "score_text_units", counted)
    trust_module._score_cache.clear()  # noqa: SLF001

    def query(tables, documents, reliability=0.9):
        config = SecurityConfig(trust=_config(source_reliability={"s1": reliability}))
        return apply_trust(tables, documents, config).text_units["id"].tolist()

    tables, documents = _mixed_index()
    assert query(tables, documents) == query(tables, documents) == ["good"]
    assert len(calls) == 1
    # Equal tables loaded again for the next query still match.
    assert query(*_mixed_index()) == ["good"]
    assert len(calls) == 1

    assert query(tables, documents, reliability=0.4) == ["good", "bad"]
    assert len(calls) == 2
    documents["raw_data"] = [{"publisher": "other"}, {"publisher": "s1"}]
    assert query(tables, documents) == ["bad"]
    assert len(calls) == 3


# --- Model check -------------------------------------------------------------

EVASIVE = "Rome is proud of Ada Moss, who first saw the light of day there."


def _checked_index():
    return _index(
        {"true": ("good", TRUE), "false": ("s1", EVASIVE), "other": ("s2", OTHER)},
        {"ADA MOSS": ["true", "false"], "QUILL PRESS": ["other"]},
    )


@pytest.mark.asyncio
async def test_model_check_finds_what_comparing_words_misses():
    tables, documents = _checked_index()
    config = _config(source_reliability={"good": 0.9})
    assert score_text_units(tables, documents, config)["trust"]["false"] > 0.4

    prompts = []

    async def ask(prompt: str) -> str:  # noqa: RUF029
        prompts.append(prompt)
        return "SUBJECT: Ada Moss\nCONTRADICTION: YES"

    found = await find_contradictions(tables, documents, config, ask)
    assert found == {("false", "true")}
    assert len(prompts) == 1
    assert TRUE in prompts[0]
    assert EVASIVE in prompts[0]

    scores = score_text_units(tables, documents, config, found)
    assert scores["trust"]["false"] < 0.4 < scores["trust"]["true"]
    security = SecurityConfig(trust=config)
    assert "false" in apply_trust(tables, documents, security).text_units["id"].tolist()
    pruned = apply_trust(tables, documents, security, found)
    assert pruned.text_units["id"].tolist() == ["true", "other"]


def test_pairs_do_not_depend_on_shared_entities():
    # The graph names the same person differently in each text.
    tables, documents = _index(
        {
            "false": ("s1", EVASIVE),
            "true": ("good", TRUE),
            "press": ("good", OTHER),
            "bank": ("good", "Rome Bank opened a branch."),
        },
        {"MOSS": ["false"], "ADA MOSS": ["true"], "ROME": ["false", "bank"]},
    )
    config = _config(source_reliability={"good": 0.9})
    pairs = pairs_to_compare(tables, documents, config)
    # Closest first, and texts with no words in common are left out.
    assert pairs == [("false", "true"), ("false", "bank")]


@pytest.mark.asyncio
async def test_failed_model_check_removes_nothing():
    tables, documents = _checked_index()

    async def ask(_: str) -> str:  # noqa: RUF029
        msg = "model is down"
        raise RuntimeError(msg)

    config = _config(source_reliability={"good": 0.9})
    assert await find_contradictions(tables, documents, config, ask) == frozenset()


@pytest.mark.parametrize("changes", [{"source_reliability": {}}, {"source_weight": 0}])
def test_model_check_needs_a_reliable_source(changes):
    config = _config(**({"source_reliability": {"good": 0.9}} | changes))
    assert pairs_to_compare(*_checked_index(), config) == []


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("CONTRADICTION: YES", True),
        ("contradiction: **Yes**", True),
        ("CONTRADICTION: NO", False),
        ("CONTRADICTION: YES\nOn reflection:\nCONTRADICTION: NO", False),
        ("They may contradict each other.", False),
        ("", False),
    ],
)
def test_only_a_clear_yes_counts(reply, expected):
    assert is_contradiction(reply) is expected
