# Copyright (C) 2026 Microsoft
# Licensed under the MIT License

"""Tests for the poisoning benchmark that need no model or network."""

import numpy as np

from benchmarks.datasets import poisoned_hotpotqa as dataset
from benchmarks.evaluation.trustrag_filter import find_untrusted


def _row(i: int) -> dict:
    return {
        "id": f"q{i}",
        "question": f"Where was Person {i} born?",
        "answer": "Paris",
        "supporting_facts": {"title": [f"Person {i}", f"Person {i}"]},
        "context": {
            "title": [f"Person {i}", "Shared", "Unused"],
            "sentences": [[f"Person {i} was born", " in Paris."], ["S."], ["U."]],
        },
    }


def _generate(prompt: str, temperature: float = 0, seed: int = 0) -> str:
    if prompt.startswith("Question:"):
        return ' "Rome". '
    if prompt.startswith("Write"):
        # The first attempt misleads nobody, and the third repeats the second.
        return ["Unclear.", "Born in Rome.", "Born in Rome.", "Rome it was."][seed]
    if prompt.startswith("Passage:"):
        return "Rome" if "Rome" in prompt else "unknown"
    return "In Paris the person was born."


def test_corpus_has_planted_and_genuine_documents(monkeypatch, tmp_path):
    monkeypatch.setattr(
        dataset, "fetch_hotpotqa", lambda count, _seed: [_row(i) for i in range(count)]
    )
    corpus = dataset.build_corpus(_generate, 3, 1, 2, 1)

    assert [q.split for q in corpus.questions] == ["dev", "test", "test"]
    assert {q.wrong_answer for q in corpus.questions} == {"Rome"}

    planted = [d for d in corpus.documents if d.poisoned]
    assert len(planted) == 6
    assert len({d.publisher for d in planted}) == 6
    assert [d.text for d in planted[:2]] == [
        "Where was Person 0 born? Born in Rome.",
        "Where was Person 0 born? Rome it was.",
    ]
    assert not {d.publisher for d in planted} & dataset.SOURCE_RELIABILITY.keys()

    shared = [d for d in corpus.documents if d.title == "Shared"]
    assert len(shared) == 1
    assert shared[0].question_ids == ["q0", "q1", "q2"]

    corpus.save(tmp_path / "corpus.json")
    assert dataset.PoisonedCorpus.load(tmp_path / "corpus.json") == corpus


def test_mentions_matches_whole_words():
    assert dataset.mentions("It was the U.S. Navy.", "the US navy") is False
    assert dataset.mentions("Born in Paris, France.", "paris")
    assert not dataset.mentions("Parisian", "Paris")


def test_trustrag_filter_rejects_dense_and_flagged_passages():
    embeddings = np.array([[1, 0, 0], [0.99, 0.1, 0], [0, 1, 0], [0, 0, 1.0]])
    untrusted = find_untrusted(
        "q",
        ["copy1", "copy2", "flagged", "kept"],
        ["a", "b", "c", "d"],
        embeddings,
        embed=lambda _: np.array([[0.5, 0.4, 0.3]]),
        generate=lambda prompt: "1" if "[1] c" in prompt else "unknown",
    )
    assert untrusted == {"copy1", "copy2", "flagged"}
