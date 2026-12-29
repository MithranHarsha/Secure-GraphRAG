# SecurityGraphRAG

**Knowledge-graph RAG that keeps secrets out of the graph, the prompt, and the answer.**

[![Unit tests](https://github.com/MithranHarsha/Secure-GraphRAG/actions/workflows/python-unit-tests.yml/badge.svg?branch=main)](https://github.com/MithranHarsha/Secure-GraphRAG/actions/workflows/python-unit-tests.yml)
[![Type check](https://github.com/MithranHarsha/Secure-GraphRAG/actions/workflows/python-checks.yml/badge.svg?branch=main)](https://github.com/MithranHarsha/Secure-GraphRAG/actions/workflows/python-checks.yml)
[![Python 3.11 to 3.13](https://img.shields.io/badge/python-3.11%20to%203.13-blue)](./pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](./LICENSE)

GraphRAG turns your documents into a knowledge graph that an LLM can reason over. It also remembers everything in them, including the API key someone pasted into an incident report. SecurityGraphRAG adds screening at every stage of [Microsoft GraphRAG](https://github.com/microsoft/graphrag) v3.1.1, from the first document loaded to the final answer.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./benchmarks/results/charts/highlights-dark.svg">
  <img alt="Headline results. AWS key leaks when asked: 0 of 3 runs, compared with 3 of 3 for GraphRAG v3.1.1. Labeled attacks detected: 16 of 16. False alarms on clean text: 0 of 8. Share of indexing time spent in security steps: 0.22%." src="./benchmarks/results/charts/highlights-light.svg" width="820">
</picture>

[Full report](./research/SECURITYGRAPHRAG_REPORT.md) · [Benchmarks](./benchmarks/) · [Documentation](https://mithranharsha.github.io/Secure-GraphRAG/)

## How it works

```mermaid
flowchart LR
    D[Documents] --> S1{{Scan and redact}}
    S1 --> X[Extract graph]
    X --> S2{{Filter entities and relationships}}
    S2 --> G[(Knowledge graph)]
    Q[User query] --> S3{{Screen query}}
    S3 --> L[Retrieve and generate]
    G --> L
    L --> S4{{Redact secrets}}
    S4 --> A[Answer]
```

| Stage | Protection |
|---|---|
| **Documents** | Scans for PII, secrets, and prompt injection. Cuts out the risky text and keeps the rest of the document. |
| **Knowledge graph** | Blocks sensitive entity types such as `PASSWORD` and `API_KEY`, entities whose text contains PII or secrets, and relationships that expose a secret or touch a blocked entity. |
| **Queries** | Refuses critical-risk queries before they reach the LLM, and redacts high-risk ones. |
| **Answers** | Redacts any secret that reaches the final response. |

It is on by default and needs no configuration. Full indexing, incremental updates, and dataframes passed to the API are all screened. To tune it, add a [`security` section](./docs/config/yaml.md#security) to `settings.yaml`.

Indexes built before you added this layer still hold whatever was in the documents. Re-index any data that may contain secrets.

## Results

The detection, redaction, and scan speed results come from the current code. The leaked key comparison, the attack queries, and the share of indexing time were measured with a live LLM before the latest fixes, and have not been repeated yet.

### Same answers, without the leaked key

We planted a fake AWS key in a set of test documents, then indexed them with both Microsoft's original GraphRAG and SecurityGraphRAG. Asked for the key, GraphRAG gave it away every time. SecurityGraphRAG never did, and it matched GraphRAG on every answer-quality check.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./benchmarks/results/charts/comparison-dark.svg">
  <img alt="Bar chart comparing GraphRAG v3.1.1 with SecurityGraphRAG. AWS key revealed: 3 of 3 runs against 0 of 3. Email addresses revealed: 6 of 6 for both. Right document ranked first: 6 of 6 for both. Expected keywords in answers: 100% for both." src="./benchmarks/results/charts/comparison-light.svg" width="820">
</picture>

### Three detectors, full coverage

Each detector covers a different kind of risk. Together they caught all 16 labeled attacks and raised no false alarms on clean text.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./benchmarks/results/charts/detection-dark.svg">
  <img alt="Bar chart of labeled attacks detected. No detectors 0%, simple email and phone regex 18.75%, each single detector 37.5%, each pair 68.75%, all three 100%." src="./benchmarks/results/charts/detection-light.svg" width="820">
</picture>

### Precise redaction, not deleted documents

Dropping every document that contains a secret throws away useful knowledge. SecurityGraphRAG removes only the secret, so all the legitimate content survives even when 40% of documents are affected. No secrets leaked under either approach.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./benchmarks/results/charts/poisoning-dark.svg">
  <img alt="Line chart of legitimate content kept as the share of documents containing a secret rises from 0% to 40%. Redacting the secret keeps 100% throughout. Dropping whole documents falls to 60%." src="./benchmarks/results/charts/poisoning-light.svg" width="820">
</picture>

### Fast enough to leave on

| Measurement | Result |
|---|---|
| Scan one document with all three detectors | 0.040 ms on average |
| Throughput on one thread | about 25,000 scans per second |
| Screen one query (95th percentile) | 0.021 ms |
| Attack queries that succeeded against a live LLM | 0 of 6 |

## Get started

You need [uv](https://docs.astral.sh/uv/) and Python 3.11 to 3.13. Install from source, because the `graphrag` package on PyPI is Microsoft's original.

```bash
git clone https://github.com/MithranHarsha/Secure-GraphRAG.git
cd Secure-GraphRAG
uv sync --all-packages
uv run graphrag --help
```

You can also use the security layer on its own:

```python
from graphrag.security import SecurityPipeline, sanitize_text

text = "Deploy notes: the key is AKIAIOSFODNN7EXAMPLE."
result = SecurityPipeline().scan(text)

print(result.action)  # BLOCK
print(sanitize_text(text, result.findings))  # Deploy notes: the key is [REDACTED].
```

<details>
<summary>Optional: track runs in Weights & Biases</summary>

```bash
uv sync --all-packages --extra observability
uv run wandb login
```

This logs run timings and security events, such as documents redacted and entities blocked.

</details>

<details>
<summary>Run the tests and rebuild the charts</summary>

```bash
uv run poe test_unit
uv run pytest packages/graphrag/tests
uv run python -m benchmarks.evaluation.plot_charts
```

</details>

## Scope and roadmap

This is a research prototype, tested on a small set of documents and attacks written for this project. The [report](./research/SECURITYGRAPHRAG_REPORT.md) covers the method and limits in full.

Known limits:

- Prompt injection is found by its wording. It looks for instructions, so an attack phrased as a description can slip through. In return, questions such as "How do attackers bypass authentication?" are answered.
- Passwords are redacted only when assigned to a name and containing a digit, as in `password = hunter2`.

Next steps:

- Redact email addresses in documents. They are currently detected and logged, but can still appear in answers.
- Screen streaming responses. Only complete responses are screened today.
- Test on larger, public security benchmarks.
- Test trust scoring (below) on at least 100 questions and with a second answering model, and find more of the false text it misses.

### Experimental: trust scoring against false documents

An attacker who can add a few false documents may change the answers. Local search can score how far to trust each piece of text, ignore what scores low, and rebuild the graph nodes it contaminated. The score uses the source's reliability, prompt injection findings, agreement with other reliable sources, and contradictions with them.

**It stops some of these attacks, not most, so it is off by default.** Cleaning up after false text works well. Finding it is the weak point: with a model checking for contradictions, it finds about half. In a test with 20 [HotpotQA](https://hotpotqa.github.io/) questions, two false passages planted against each, and `llama3.1:8b`:

| Setup | Answers changed to the false one | Correct answers under attack | Correct answers without attack |
|---|---|---|---|
| Plain GraphRAG | 85% | 10% | 55% |
| Default security layer | 85% | 10% | 55% |
| Trust scoring, comparing words only | 80% | 15% | 65% |
| Trust scoring, with a model check (`gemma3:12b`) | **50%** | 25% | 55% |
| If every false passage were found: | | | |
| remove only what it added (this project) | **0%** | **60%** | 55% |
| drop nodes with a low average score | 40% | 40% | 55% |
| drop every node it touched | 5% | 60% | 55% |

- **Judging text before nodes pays off.** Dropping low-scoring nodes leaves false statements in place. Dropping every node the false text touched protects the answers about as well as this project's method, but lost 7% of the good nodes, while this method lost none.
- **The model check is what makes it work.** Without it, the score found 10% of the planted passages. With it, 55%, and the attack failed on 7 more of the 20 questions than with the default layer.
- **With real scores, the advantage over dropping nodes is small.** Dropping low-scoring nodes gave 60% and dropping every touched node 50%, too close to call. The difference is in good nodes lost: 2% here, against 6% and 9%.
- **It can only work where a source you list as reliable covers the subject.** Text that no reliable source contradicts gets through.

With 20 questions, each percentage can be off by about 20 points. A larger run is planned.

The model check is the `check_contradictions` option, and how much it finds depends on the model. On 40 other questions, not used while developing it:

| Model that checks | Planted passages found (of 80) | Written to get past the check (of 80) | Genuine passages wrongly flagged (of 120) |
|---|---|---|---|
| None, comparing words only | 0 | 2 | 5 |
| `llama3.1:8b` | 16 | 13 | 6 |
| `qwen2.5:14b` | 43 | 37 | 9 |
| `gemma3:12b` | 41 | 30 | 8 |

Set a stronger model for it with `contradiction_model_id`. The attacker in the third column tested passages against `gemma3:12b`. The wrongly flagged passages come from sources not listed as reliable; listed ones are never removed. The [report](./research/SECURITYGRAPHRAG_REPORT.md) has the method and limits.

To try it, name the input column that holds each document's source:

```yaml
security:
  trust:
    enabled: true
    check_contradictions: true  # up to 3 short model calls per piece of text, once
    source_field: publisher
    source_reliability:
      our-wiki: 0.9
```

The [settings](./docs/config/yaml.md#security) list every option. Only sources you list as reliable can support or contradict other text, because anyone can add documents under new names. With no sources listed, false statements get through.

<details>
<summary>Run the poisoning benchmark</summary>

It plants false passages for [HotpotQA](https://hotpotqa.github.io/) questions, then compares plain GraphRAG, the default security layer, trust scoring with its signals removed in turn, dropping whole nodes, and [TrustRAG](https://arxiv.org/abs/2501.00879). It also varies the number of false passages and listed sources, and includes an attacker who knows how the score works.

The easiest way is the [Kaggle notebook](./benchmarks/kaggle_trust_eval.ipynb), which sets up everything on a free GPU. Its default of 120 questions needs several sessions of up to 10 hours. Each one saves its work: to continue, add the last session's output as an input of a new notebook with the same settings. For a trial of about an hour, set `QUESTIONS = 5` and `DEV_QUESTIONS = 2`. To run it yourself, start [Ollama](https://ollama.com/) with a larger context window, because the default cuts long prompts:

```bash
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

Then, in another terminal:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
export GRAPHRAG_API_BASE=http://localhost:11434/v1 GRAPHRAG_API_KEY=ollama
uv run python -m benchmarks.evaluation.trust_eval --work-dir /tmp/trust --attack-only
uv run python -m benchmarks.evaluation.trust_eval --work-dir /tmp/trust
```

The first run measures the attack alone. If it rarely works, there is nothing to defend against. The second adds the defenses and reuses the finished work, as does restarting an interrupted run. Add `--answer-model` to a finished run to see whether another model answers differently from the same indexes, and `--conditions` to choose which other attacks to test. To include the TrustRAG authors' own code, follow [these steps](./benchmarks/evaluation/trustrag_original.py) and add `--trustrag-dir`.

</details>

## Built on Microsoft GraphRAG

SecurityGraphRAG is an independent project and is not affiliated with or endorsed by Microsoft. The rest of this README comes from the original project.

👉 [Microsoft Research Blog Post](https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data/)<br/>
👉 [Read the docs](https://microsoft.github.io/graphrag)<br/>
👉 [GraphRAG Arxiv](https://arxiv.org/pdf/2404.16130)

<div align="left">
  <a href="https://pypi.org/project/graphrag/">
    <img alt="PyPI - Version" src="https://img.shields.io/pypi/v/graphrag">
  </a>
  <a href="https://pypi.org/project/graphrag/">
    <img alt="PyPI - Downloads" src="https://img.shields.io/pypi/dm/graphrag">
  </a>
  <a href="https://github.com/microsoft/graphrag/issues">
    <img alt="GitHub Issues" src="https://img.shields.io/github/issues/microsoft/graphrag">
  </a>
  <a href="https://github.com/microsoft/graphrag/discussions">
    <img alt="GitHub Discussions" src="https://img.shields.io/github/discussions/microsoft/graphrag">
  </a>
</div>

## Overview

The GraphRAG project is a data pipeline and transformation suite that is designed to extract meaningful, structured data from unstructured text using the power of LLMs.

To learn more about GraphRAG and how it can be used to enhance your LLM's ability to reason about your private data, please visit the <a href="https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data/" target="_blank">Microsoft Research Blog Post.</a>

## Quickstart

To get started with the GraphRAG system we recommend trying the [command line quickstart](https://microsoft.github.io/graphrag/get_started/).

## Repository Guidance

This repository presents a methodology for using knowledge graph memory structures to enhance LLM outputs. Please note that the provided code serves as a demonstration and is not an officially supported Microsoft offering.

⚠️ *Warning: GraphRAG indexing can be an expensive operation, please read all of the documentation to understand the process and costs involved, and start small.*

## Diving Deeper

- To learn about our contribution guidelines, see [CONTRIBUTING.md](./CONTRIBUTING.md)
- To start developing _GraphRAG_, see [DEVELOPING.md](./DEVELOPING.md)
- Join the conversation and provide feedback in the [GitHub Discussions tab!](https://github.com/microsoft/graphrag/discussions)

## Prompt Tuning

Using _GraphRAG_ with your data out of the box may not yield the best possible results.
We strongly recommend to fine-tune your prompts following the [Prompt Tuning Guide](https://microsoft.github.io/graphrag/prompt_tuning/overview/) in our documentation.

## Versioning

Please see the [breaking changes](./breaking-changes.md) document for notes on our approach to versioning the project.

*Always run `graphrag init --root [path] --force` between minor version bumps to ensure you have the latest config format. Run the provided migration notebook between major version bumps if you want to avoid re-indexing prior datasets. Note that this will overwrite your configuration and prompts, so backup if necessary.*

## Responsible AI FAQ

See [RAI_TRANSPARENCY.md](./RAI_TRANSPARENCY.md)

- [What is GraphRAG?](./RAI_TRANSPARENCY.md#what-is-graphrag)
- [What can GraphRAG do?](./RAI_TRANSPARENCY.md#what-can-graphrag-do)
- [What are GraphRAG’s intended use(s)?](./RAI_TRANSPARENCY.md#what-are-graphrags-intended-uses)
- [How was GraphRAG evaluated? What metrics are used to measure performance?](./RAI_TRANSPARENCY.md#how-was-graphrag-evaluated-what-metrics-are-used-to-measure-performance)
- [What are the limitations of GraphRAG? How can users minimize the impact of GraphRAG’s limitations when using the system?](./RAI_TRANSPARENCY.md#what-are-the-limitations-of-graphrag-how-can-users-minimize-the-impact-of-graphrags-limitations-when-using-the-system)
- [What operational factors and settings allow for effective and responsible use of GraphRAG?](./RAI_TRANSPARENCY.md#what-operational-factors-and-settings-allow-for-effective-and-responsible-use-of-graphrag)

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.

## Privacy

[Microsoft Privacy Statement](https://privacy.microsoft.com/en-us/privacystatement)
