# GraphRAG

👉 [Microsoft Research Blog Post](https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data/)<br/>
👉 [Read the docs](https://microsoft.github.io/graphrag)<br/>
👉 [GraphRAG Arxiv](https://arxiv.org/pdf/2404.16130)

## SecurityGraphRAG

This project adds a security layer to [Microsoft GraphRAG](https://github.com/microsoft/graphrag) v3.1.1. It is a pilot-scale research prototype and is not affiliated with Microsoft.

| Stage | What the security layer does |
|---|---|
| Document loading | Scans for PII, secrets, and prompt injection. Redacts flagged text when it finds a high-risk item, and drops the document only if redaction would remove more than 60% of it. |
| Graph building | Blocks entities with sensitive types (such as `PASSWORD` or `API_KEY`) or whose text contains PII or secrets. Blocks relationships whose description contains a secret. |
| Queries | Refuses critical-risk queries before they reach the LLM, and redacts high-risk ones. |
| Responses | Redacts secrets from complete responses. Streaming responses are **not** screened. |

The code is in [`packages/graphrag/graphrag/security/`](./packages/graphrag/graphrag/security/). It runs by default during indexing and querying, with no configuration.

### Install from source

The `graphrag` package on PyPI is Microsoft's and does not include this security layer. You need [uv](https://docs.astral.sh/uv/) and Python 3.11 to 3.13:

```bash
git clone https://github.com/MithranHarsha/Secure-GraphRAG.git
cd Secure-GraphRAG
uv sync --all-packages
uv run graphrag --help
```

To log run timings and security events to [Weights & Biases](https://wandb.ai), install the optional extra and log in. Indexing works the same without it.

```bash
uv sync --all-packages --extra observability
uv run wandb login
```

### Pilot results

| Measure | Result |
|---|---|
| Labeled attack cases detected | 16 of 16 |
| False alarms on clean text | 0 of 8 |
| Attack queries that succeeded against a live LLM | 0 of 6 |
| Share of indexing time spent in the workflows that run security checks | 0.22% |

These come from a small, self-written test set, so treat them as a first check and not a validated benchmark. The [full report](./research/SECURITYGRAPHRAG_REPORT.md) covers the design, ablation and poisoning experiments, and limitations. The scripts behind the numbers are in [`benchmarks/`](./benchmarks/).

### Run the tests

```bash
uv run poe test_unit
uv run pytest packages/graphrag/tests
```

## Upstream GraphRAG

The rest of this README comes from the original project.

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
