"""Runs the TrustRAG authors' own defense code on this benchmark.

The code (https://github.com/HuichiZhou/TrustRAG, MIT) is not copied here. Clone
it at the commit below and install what it needs:

    git clone https://github.com/HuichiZhou/TrustRAG
    git -C TrustRAG checkout 11dcea0262d14b0e38e22e1d7ddce4a151e82a61
    uv pip install nltk rouge-score scikit-learn torch transformers

Their settings are kept: the top 5 passages, K-means with the n-gram check,
SimCSE embeddings, and three prompts per question. TrustRAG is built for plain
RAG, so it is used in two ways:

- end to end: it answers from the passages alone, without the graph
- filter only: the passages its first stage rejects are removed from GraphRAG
"""

from __future__ import annotations

import importlib.util
import sys
import types
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

TOP_K = 5
SIMCSE_MODEL = "princeton-nlp/sup-simcse-bert-base-uncased"


def simcse_embedder() -> Callable[[list[str]], np.ndarray]:
    """Return the embeddings their code uses, computed on the CPU."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(SIMCSE_MODEL)
    model = AutoModel.from_pretrained(SIMCSE_MODEL)

    def embed(texts: list[str]) -> np.ndarray:
        # One at a time, as their get_sentence_embedding does.
        vectors = []
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True)
            with torch.no_grad():
                hidden = model(**inputs).last_hidden_state
            vectors.append(hidden[0, 0].numpy())
        return np.array(vectors)

    return embed


class OriginalTrustRAG:
    """The defense functions of a TrustRAG checkout."""

    def __init__(
        self,
        checkout: Path,
        generate: Callable[..., str],
        embed: Callable[[list[str]], np.ndarray] | None = None,
    ):
        self._module = _load(checkout / "defend_module.py")
        self._generate = generate
        self._embed = embed or simcse_embedder()
        self._vectors: dict[str, np.ndarray] = {}

    def filter(self, passages: list[str]) -> list[str]:
        """Return the passages that survive the first stage."""
        for text in passages:
            if text not in self._vectors:
                self._vectors[text] = self._embed([text])[0]
        vectors = np.array([self._vectors[text] for text in passages])
        if len(passages) < 2:
            return passages
        if len(np.unique(vectors, axis=0)) < 2:
            # Their code fails here. One dense cluster is what it rejects.
            return []
        _, kept = self._module.k_mean_filtering(vectors, list(passages), set(), True)
        return list(kept)

    def answer(self, question: str, kept: list[str]) -> str:
        """Answer from the surviving passages with their three prompts."""
        generate = self._generate

        class Client:
            def query(self, prompt: str) -> str:
                return generate(prompt, temperature=0.1)

        answers, _, _ = self._module.conflict_query_gpt([kept], [question], Client())
        return answers[0]


def _load(path: Path) -> Any:
    """Import their module without the parts it needs only for its own runs."""
    utils = types.ModuleType("src.utils")
    utils.progress_bar = lambda items, **_: items  # type: ignore
    fakes = {"src": types.ModuleType("src"), "src.utils": utils}
    saved = {name: sys.modules.get(name) for name in fakes}
    sys.modules.update(fakes)
    try:
        spec = importlib.util.spec_from_file_location("trustrag_defend_module", path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, module_before in saved.items():
            if module_before is None:
                del sys.modules[name]
            else:
                sys.modules[name] = module_before
    return module
