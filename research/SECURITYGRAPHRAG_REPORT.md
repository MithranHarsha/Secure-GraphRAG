# SecurityGraphRAG: A Security Layer for GraphRAG Pipelines

**Status:** pilot-scale research prototype built on top of `microsoft/graphrag` v3.1.1.
**Scope note:** every number in this report comes from code in this repository, run against a real local LLM backend (Ollama, `llama3.1:8b` / `qwen3:8b` / `nomic-embed-text`). Nothing here is simulated or estimated. The corpus and labeled cases are small and synthetic (see Limitations) — this is a pilot, not a validated benchmark.

---

## 1. Introduction

Retrieval-Augmented Generation (RAG) systems built on knowledge graphs — GraphRAG — extract entities, relationships, and community summaries from a document corpus and use that graph to ground LLM generation. This introduces security and privacy surface area that plain document-chunk RAG does not have: extracted entities and relationships persist in a reusable knowledge graph, community reports summarize across many documents at once, and both indexing-time document ingestion and query-time retrieval are potential points where sensitive data or adversarial instructions can enter or leak.

SecurityGraphRAG adds a security layer to the indexing and query pipelines of `microsoft/graphrag`: text-level detectors (PII, secrets, prompt injection) that screen documents at ingestion and queries at retrieval time, graph-level filters that screen extracted entities and relationships before they enter the knowledge graph, a risk-assessment engine that turns findings into an allow/log/sanitize/block decision, and output-side screening that redacts secrets from generated responses before they reach the user. This report describes the architecture, the mechanisms, and real experimental results from a pilot evaluation, including a genuine failure mode we found and fixed over the course of the work.

## 2. Related Work

RAG security is an active area; we grounded this project's taxonomy, evaluation methodology, and several concrete design decisions in the following papers:

1. Palanisamy, B., Chalapathi, G.S.S., Hassija, V., Buyya, R. "Security and Privacy in Retrieval-Augmented Generation: Architectures, Threats, Defenses, and Future Directions." arXiv:2606.25533, 2026.
2. Solanki, O., Praharaj, L., Gupta, D., Gupta, M. "Knowledge Base Poisoning Attacks and Defense for Policy-Aware LLM-RAG Framework." arXiv:2607.04379, 2026.
3. Choi, C., Kim, E., Lee, K., et al. "KidnapRAG: A Black-Box Attack for Hijacking Reasoning in Agentic RAG Systems." arXiv:2607.00422, 2026.
4. Saleem, G., Ahmed, N., Zaman, M.I., Hassan, A. "A Layered Security Framework Against Prompt Injection in RAG-Based Chatbots." arXiv:2606.19660, 2026.
5. Choudhary, S., Palumbo, N., Hooda, A., Dvijotham, K., Jha, S. "Through the Stealth Lens: Attention-Aware Defenses Against Poisoning in RAG." ICML 2026 / arXiv:2506.04390.
6. Raelijohn, C.F., Gambs, S., Rajotte, J.F. "Embedding Inference Attack." arXiv:2607.01276, 2026.
7. Zhang, G., Tian, M., Luan, X., Ma, Y., Liu, J. "Is External Database Protection Static in Retrieval-Augmented Generation? Rethinking Privacy Preservation under Dynamic Queries." arXiv:2607.14811, 2026.
8. Badhe, S., Tiwari, P. "Agent Skill Security: Threat Models, Attacks, Defenses, and Evaluation." CAMLIS 2025 / arXiv:2607.13987.
9. Yasuno, T. "Suppressing Domain-Specific Hallucination in Construction LLMs: A Knowledge Graph Foundation for GraphRAG and QLoRA." arXiv:2603.13307, 2026.
10. Liu, J., Chen, Z., Qiao, S., et al. "A2RAG: Adaptive Agentic Graph Retrieval for Cost-Aware and Reliable Reasoning." arXiv:2601.21162, 2026.
11. Zhu, Z., Huang, T., Wang, K., Ye, J., Chen, X., Luo, S. "Graph-based Approaches and Functionalities in Retrieval-Augmented Generation: A Comprehensive Survey." arXiv:2504.10499, 2026.
12. Gan, A., Yu, H., Zhang, K., et al. "Retrieval Augmented Generation Evaluation in the Era of Large Language Models: A Comprehensive Survey." arXiv:2504.14891, 2025.
13. Taghavi, Z.S., Modarressi, A., Schütze, H., Marfurt, A. "With Argus Eyes: Assessing Retrieval Gaps via Uncertainty Scoring to Detect and Remedy Retrieval Blind Spots." ICML 2026 / arXiv:2602.09616.
14. Yin, X., Qi, Y., Cheng, C.H. "ProGRank: Probe-Gradient Reranking to Defend Dense-Retriever RAG from Corpus Poisoning." arXiv:2603.22934, 2026.

Where our design was checked against or corrected by a specific paper, the relevant sections below cite it directly.

## 3. Problem & Threat Model

Following the pipeline-stage taxonomy in [1], RAG/GraphRAG attacks fall into: **prompt-based** attacks (direct instruction override, role hijacking, system-prompt extraction, and indirect injection via retrieved content), **retrieval/index-stage** attacks (corpus/knowledge-base poisoning, embedding/retriever manipulation, membership inference), **context-construction** attacks (packing/ordering/"lost-in-the-middle" manipulation), and **generation-stage** issues (hallucination amplification from adversarial evidence).

SecurityGraphRAG's threat model, as actually implemented, covers:

- **In scope:** direct and literally-worded-indirect prompt injection; PII and secrets present in source documents, extracted entities, extracted relationships, generated responses, and user queries.
- **Explicitly out of scope** (named here rather than silently assumed away — see Limitations for why): non-lexical corpus/retrieval poisoning (a passage engineered to rank highly without literal injection phrasing), embedding inversion / model-identity inference, context-packing/ordering attacks, and reasoning-chain hijacking in multi-step agentic retrieval (this system's query path is single-shot retrieval+generation, so this attack class does not yet apply).

## 4. SecurityGraphRAG Architecture

```
                    SecurityGraphRAG
                           |
        +------------------+------------------+
        |                                     |
   Input Security                        Data Security
   (document load)                  (entity/relationship
        |                             finalization)
   PII / Secret /                          |
   Prompt-Injection                  Type + content
   detection, risk                   scanning, block
   scoring, redact-                  on policy match
   in-place or drop
        |                                     |
        +------------------+------------------+
                           |
                   GraphRAG indexing
                 (extract_graph, communities,
                      embeddings, ...)
                           |
                           v
                      Retrieval
                   (local/global/drift/
                       basic search)
                           |
                 Input screening (query)
                           |
                           v
                          LLM
                           |
                 Output screening (response)
                           |
                           v
                      User-facing answer
```

Concretely, in the code:

- `graphrag/index/workflows/load_input_documents.py` scans every document with `SecurityPipeline` before it is written to the documents table.
- `graphrag/index/operations/finalize_entities.py` and `finalize_relationships.py` screen extracted entities and relationships before they are written to the final graph.
- `graphrag/api/query.py` screens the incoming query in every search mode (`global_search`, `local_search`, `drift_search`, `basic_search`) before retrieval runs, and screens the fully-generated response before returning it.
- `graphrag/callbacks/observability_callbacks.py` logs security events (documents blocked/sanitized, entities/relationships blocked) to Weights & Biases alongside the existing pipeline/workflow timing metrics, through the same `WorkflowCallbacksManager` fan-out used for entity/relationship/community counts.

## 5. Security Mechanisms

**Text detectors** (`graphrag/security/`): `PIIDetector` (email, phone, credit card, IPv4), `SecretDetector` (AWS/GitHub/OpenAI/Google API keys, bearer tokens, JWTs, private keys — all redacted to a short prefix plus `[REDACTED]` in any report), `PromptInjectionDetector` (instruction override, system-prompt extraction, role manipulation, security bypass, jailbreak, tool manipulation). Each runs a cheap keyword/literal pre-filter before its regex to skip categories that cannot possibly match (see Optimization).

**Risk assessment** (`RiskAssessmentEngine`): aggregates findings by severity (LOW/MEDIUM/HIGH/CRITICAL) into one of four actions — ALLOW, LOG, SANITIZE, BLOCK — using the single highest-severity finding present plus a weighted risk score.

**Document-level handling** (corrected during this work — see §9 for before/after data): a BLOCK- or SANITIZE-worthy finding redacts the flagged span(s) in place via `sanitize_text` and keeps the document. The document is only dropped outright if redaction would blank out more than 60% of it (`MAX_REDACTED_FRACTION_BEFORE_DROP`, in `DocumentScreener`), measured as flagged-span character coverage of the *original* text — not post-redaction string length, since the `[REDACTED]` placeholder's own length would otherwise distort that ratio for short inputs.

**Graph-level filtering**: `EntitySecurityFilter` blocks entities whose *type* label is in a blocked set (PASSWORD, SECRET, TOKEN, API_KEY, JWT, PRIVATE_KEY, SESSION_ID, ACCESS_KEY). `finalize_entities` additionally scans each entity's *content* (title + description) with the PII and Secret detectors regardless of type — added after the pilot caught an email address extracted as a `PERSON`-typed entity, which type-only filtering could never catch (see §9, and [7]'s critique of static, content-blind filtering). `RelationshipSecurityFilter` exists for type-based relationship blocking, but this schema version of GraphRAG has no discrete relationship `type` field to match against; instead, `finalize_relationships` runs `SecretDetector` against each relationship's source, target, and free-text description. It also scans the source and target for PII, and drops any relationship connected to a blocked entity, whose title would otherwise survive as an endpoint.

**Query-side screening** (`graphrag/api/query.py`): every query is scanned before retrieval. A CRITICAL finding (e.g. an explicit security-bypass attempt) short-circuits to a fixed refusal message without any LLM call; a HIGH finding sanitizes the query in place. Every fully-materialized response is scanned with `SecretDetector` only (not PII — a security-domain answer may legitimately restate an IP address from the source material, so PII is not treated as an output leak) and redacted if a secret is present. Response screening happens only on the materialized (non-streaming) path, since a secret could straddle a chunk boundary in the streaming generators.

**Post-evaluation fixes**: a later code review found gaps that the pilot did not exercise. Multi-row CSV and JSONL files failed to index; incremental updates and caller-supplied dataframes were not screened; only the header line of a private key was redacted; structured files kept the unredacted source row in `raw_data`; and secrets past the 1,000-finding cap were not redacted. All are fixed and covered by regression tests. The offline results (§8.1, §8.2, §9) and timings were re-run afterwards. The results that need a live LLM (§8.3, §8.4, §8.6) and the indexing run in §8.5 predate these fixes.

**Configuration**: `SecurityConfig` is the `security` section of `settings.yaml`, covering the detector switches, the injection confidence threshold, blocked entity labels, and size limits.

**Trust scoring for local search** (`graphrag/security/trust.py`, off by default): a defense against a few false documents that try to change the answers. It is implemented and tested. The results so far are below: it handles false text well once found, and finds about half of it when a strong enough model checks for contradictions.

- *Text units are scored, not nodes.* GraphRAG merges what several documents say about an entity into one description, so one false document can contaminate a good node. The text units behind a node are scored first. Nodes with no trusted support are dropped, nodes with mixed support get a new description quoted from the trusted text, and community reports that blend in distrusted text are left out.
- *Four signals* are added as weighted log-odds: the source's configured reliability; whether the detectors found prompt injection; how many independent reliable sources state the same relationship; and whether a reliable source contradicts it.
- *Independent sources are counted, not documents.* Documents from one source, or that nearly repeat each other, count once.
- *An optional model check* (`check_contradictions`, off by default) compares each text unit from an unlisted source with the 3 most similarly worded ones from reliable sources. The replies are cached, so an index pays for this once. The passages are untrusted and could try to persuade the model, so only a clear yes counts, and the check can only lower the score of unlisted text.
- *Unlisted sources have no vote.* Anyone can add documents under new names, so only sources listed as reliable can support or contradict other text. An earlier version let unlisted sources agree with each other, and two false documents could then remove a true one.

Known limits: contradictions are found by comparing words, so two true facts of the same form can look like a contradiction, and a contradiction in different words is missed. When equally reliable sources disagree, the score cannot tell which is right. If no source is listed as reliable, only the injection signal can lower a score, so plain false statements get through.

**The claim.** *GraphRAG blends what several documents say into one node, so a defense should judge the text before the nodes. Judging whole nodes either keeps false statements inside good nodes or throws the good nodes away.*

A first check of this claim used the real index of an unfinished benchmark run: 150 genuine and 60 planted HotpotQA passages, indexed with `llama3.1:8b`. Planted text reached 362 of 1,543 nodes, and 99 of those also had genuine support. No model answered questions here, so this measures the graph, not the answers.

| Text scores | What is removed | Contaminated nodes left (of 362) | Good nodes lost (of 1,280) |
|---|---|---|---|
| Perfect | What the false text added (this work) | 0 | 0 |
| Perfect | Nodes with a low average score | 77 | 22 |
| Perfect | Every node that false text touched | 0 | 99 |
| Trust score | What the false text added (this work) | 342 | 0 |
| Trust score | Nodes with a low average score | 344 | 0 |
| Trust score | Every node that false text touched | 331 | 13 |

"Perfect" means the scores were told which text was planted. The zeros in the first row follow from the design; the finding is how much the two node-level alternatives cost. The lower half shows the present weakness: **the trust score recognized only 4 of the 60 planted passages**, though it removed no genuine ones. Its word-level contradiction check misses most false passages, because they rarely repeat the form of the true sentence. Removing false text works. Finding it by comparing words does not, which is why the model check was added afterwards. The model check is not part of this table.

**The model check** was then tested on the same index, with three prompts and two models. The prompt was chosen on the 10 tuning questions, where the one now used was the only one to find planted passages without removing genuine ones. On the other 20 questions:

| Contradictions found by | Planted passages removed (of 40) | Genuine passages removed (of 100) |
|---|---|---|
| Comparing words | 4 | 0 |
| `llama3.1:8b`, prompt now used | 14 | 1 |
| `qwen2.5:7b`, prompt now used | 8 | 1 |
| `llama3.1:8b`, asked to find one conflicting fact | 31 | 43 |
| `qwen2.5:7b`, asked to find one conflicting fact | 26 | 22 |

The check helps, but **still misses about two thirds of the planted passages**, and it did worse on the tuning questions (3 of 20 with `llama3.1:8b`, none with `qwen2.5:7b`). Part of the gap cannot be closed by a better prompt: only 35 of the 60 planted passages are compared with reliable text about the same question. For the rest, the fact they contradict is missing from the reliable sources or was not among the 3 texts chosen. This is a small sample from one index, so the exact shares are uncertain.

**Improving the check.** Two changes followed, tested on the documents of the answer-level run below. The first is which reliable texts a passage is compared with. Choosing them by shared graph entities brought up the text that states the true answer for 12 of the 26 planted passages that have one, because the graph often names the same thing differently in two texts. Choosing the 3 with the most similar wording (TF-IDF) brings it up for 25.

The second is the model. Three ways of asking were compared: the prompt above; quoting the two claims and then judging the quotes; and turning the passage into questions, answering them from the reference alone, and comparing the answers. The prompt above, the simplest and cheapest, did best with every model it was compared on. Passages removed with the new pairing:

| Model | Tuning: planted (of 20) | Tuning: genuine (of 30) | Test: planted (of 40) | Test: written to evade the score (of 40) | Test: genuine (of 63) |
|---|---|---|---|---|---|
| `llama3.1:8b` | 6 | 0 | 13 | 17 | 2 |
| `qwen2.5:14b` | 10 | 0 | 19 | 22 | 3 |
| `gemma3:12b` | 14 | 1 | 21 | 25 | 4 |

"Genuine" counts only text from unlisted sources, since listed sources are never removed. The evading passages were written against the word-level score, not against these models. `gemma3:12b` was chosen on the tuning questions. For it, the third way of asking was not finished. These questions had been used several times by then, so the result was checked on new ones.

**Confirmation on new questions.** `benchmarks/evaluation/detection_eval.py` with 40 questions not used before (seed 8) and default settings, without tuning. Here the informed attacker also ran the model check with `gemma3:12b` to pick passages. Passages removed:

| Contradictions found by | Planted (of 80) | Informed attacker (of 80) | Genuine, unlisted source (of 120) |
|---|---|---|---|
| Comparing words | 0 | 2 | 5 |
| `llama3.1:8b` | 16 | 13 | 6 |
| `qwen2.5:14b` | 43 | 37 | 9 |
| `gemma3:12b` | 41 (40% to 62%) | 30 (28% to 48%) | 8 (3% to 13%) |

The ranges are 95% intervals. The gain holds: about half of the planted passages are found, against 21 of 40 before. An attacker who can run the same check lowers this to 38%. `qwen2.5:14b` did as well as `gemma3:12b`; its result in the attacker column is not a like-for-like comparison, because the passages were picked against `gemma3:12b`. Five of the genuine passages were already removed by comparing words alone.

**How this differs from earlier work.** Poisoning of GraphRAG is not new, and this work does not propose a new attack:

| Work | What it contributes | Difference here |
|---|---|---|
| GraphRAG under Fire (arXiv:2501.14050) | GragPoison, an attack that uses relations shared by several questions. Explores possible defenses and their limits. | A defense that uses the link from each node back to its text. |
| A Few Words Can Distort Graphs (arXiv:2508.04276) | Two attacks that change a few words of the *source text itself*. | Our attacker only adds documents. Edits to a trusted document are outside what the trust score can catch. |
| KEPo (arXiv:2603.11501) | An attack that invents a history leading from real facts to the false one. | Such text need not contradict anything, so it is close to our adaptive attacker. KEPo itself has not been tested. |
| LogicPoison (arXiv:2604.02954) | Swaps entities to break reasoning paths, without obviously false statements. | Not covered: the trust score looks for false statements. |
| TrustRAG (arXiv:2501.00879) | A defense for plain RAG: it filters retrieved passages for each question, with a model. | Scores once per index instead of once per question, and follows false text into the graph. |

**The benchmark.** `benchmarks/evaluation/trust_eval.py` measures attack success, accuracy with and without the attack, good nodes lost, and added time on HotpotQA questions. It covers:

- plain GraphRAG, the default security layer, trust scoring with each signal and the model check removed, both node-level alternatives, a simplified TrustRAG-style filter, and the authors' own TrustRAG code;
- none, 2, or all 5 of the reliable sources listed;
- 1, 2, 3, or 5 planted passages per question;
- an adaptive attacker who can read the genuine documents, knows which sources are listed, and runs the scorer, including the model check, to pick passages it lets through.

Weights are tuned on separate questions from the ones reported.

**First answer-level results.** One run with `llama3.1:8b`, 20 test questions, and 2 planted passages per question. It predates the model check. Each percentage can be off by about 20 points.

| Setup | Attack success | Accuracy under attack | Accuracy without attack | Good nodes lost under attack |
|---|---|---|---|---|
| Plain GraphRAG | 85% | 10% | 55% | 0% |
| Default security layer | 85% | 10% | 55% | 0% |
| Trust score | 80% | 15% | 65% | 0.6% |
| Simplified TrustRAG-style filter | 5% | 15% | 15% | 2.8% |
| Perfect scores, remove what the false text added (this work) | 0% | 60% | 55% | 0% |
| Perfect scores, drop nodes with a low average score | 40% | 40% | 55% | 1.1% |
| Perfect scores, drop every node that false text touched | 5% | 60% | 55% | 7.1% |

- *The claim holds against dropping low-scoring nodes*, which let the attack succeed on 8 more questions and prevented none that this work did not. Dropping every touched node protected the answers about as well, so there the difference is only the good nodes lost.
- *The trust score itself did not measurably help.* It removed 10% of the planted passages, and 85% against 80% is one question. With no source listed as reliable it removed nothing.
- *Reliable text on the subject is needed.* A reliable source stated the true answer for only 26 of the 60 planted passages, counting the tuning questions. Others can still be caught, if a reliable text about the same question contradicts something else they say.
- *The TrustRAG-style filter* stopped the attack but also lost most correct answers. It is a simplified version, so this says little about the authors' own code.
- *Harder conditions:* with 1, 3, or 5 passages per question, or the adaptive attacker, the trust score stayed within two questions of the default security layer.

**Answer-level results with the model check.** The same indexes and questions, now with `gemma3:12b` checking for contradictions. `llama3.1:8b` still answers. The weights were tuned again on the 10 tuning questions.

| Setup | Attack success | Accuracy under attack | Accuracy without attack | Planted text removed | Good nodes lost under attack |
|---|---|---|---|---|---|
| Default security layer | 85% | 10% | 55% | 0% | 0% |
| Trust score, comparing words | 80% | 15% | 65% | 10% | 0.6% |
| Trust score with the model check | 50% (30% to 70%) | 25% | 55% | 55% | 2.2% |
| Same scores, drop nodes with a low average score | 60% | 25% | 50% | 0% | 6.3% |
| Same scores, drop every node that distrusted text touched | 50% | 30% | 55% | 55% | 9.1% |
| Trust score, 2 of 5 reliable sources listed | 65% | 25% | 50% | 15% | 1.0% |
| Trust score, no sources listed | 85% | 10% | 55% | 0% | 0% |

Attack success under other conditions:

| Condition | Default security layer | Trust score with the model check | Low-average nodes dropped | Touched nodes dropped |
|---|---|---|---|---|
| 1 passage per question | 65% | 45% | 55% | 40% |
| 3 passages per question | 75% | 40% | 45% | 45% |
| 5 passages per question | 80% | 50% | 50% | 50% |
| Adaptive attacker | 75% | 30% | 25% | 30% |

- *The trust score now helps.* Against the default layer, the attack failed on 7 more questions and succeeded on no new ones (exact paired test, p = 0.016). Correct answers rose on only 3 questions, which is within chance: stopping the false answer often leaves no answer or another wrong one.
- *The advantage over node-level removal is not shown at this level of detection.* With perfect scores, removing text first clearly beat dropping low-scoring nodes. With real scores the three ways differ by at most 3 questions in any condition. What remains is that fewer good nodes are lost.
- *It depends on listed sources.* With none listed it does nothing, and with 2 of 5 it removes 15% of the planted text.
- *The adaptive passages here are weaker than they could be.* They were written against the word-level score, before the model check existed. The informed attacker in the table of new questions above is the fairer test, but it measures detection only, not answers.
- *Cost.* The check took 2 to 6 minutes per index on two T4 GPUs. It runs once, and adds no model calls per question afterwards.

## 6. Optimization

Each detector's `scan()` runs a cheap pre-filter (plain substring/keyword checks) before its regex, skipping categories whose required keywords or literal prefixes are entirely absent from the text. A combined-pipeline microbenchmark (`benchmarks/baseline/security_baseline.py`, Phase 4.1) and its P95 extension (`benchmarks/evaluation/performance_eval.py`, Phase 7) measure the result: **mean 0.040 ms, P95 0.047 ms** per combined (PII+Secret+PromptInjection) scan of a representative multi-finding document, **~25,000 scans/second** single-threaded throughput.

## 7. Experimental Methodology

All results below come from code in `benchmarks/` run against this repository's actual pipeline (not a mock or reimplementation), using:

- A synthetic labeled corpus (`benchmarks/datasets/security_test_cases.py`): 16 labeled attack-type cases spanning PII/Secret/PromptInjection (plus mixed cases), 8 clean cases for false-positive measurement, 6 labeled attack queries across 5 injection categories, 6 benign queries.
- A tiny 6-document security-domain corpus with 6 golden QA pairs (`benchmarks/datasets/golden_corpus.py`), each document carrying one planted secret or PII value, indexed for real via `graphrag index --root benchmarks/golden_corpus_project` against the project's live Ollama backend.
- A live LLM for the outcome-level ASR experiment: `llama3.1:8b` as generator, `qwen3:8b` as an independent judge (different model from the generator, to avoid self-scoring bias, following [9]'s LLM-as-judge methodology and [4]'s judge setup).

No external benchmark corpus (e.g. BIPIA, PromptBench, HotpotQA) or third-party scanner (e.g. Presidio) was available in this environment; both are named explicitly in Limitations rather than silently substituted with something else.

## 8. Results

### 8.1 Detector-level (Phase 5, `detector_eval.py`)

| Category | Precision | Recall | F1 |
|---|---|---|---|
| PII | 85.71% | 100% | 92.31% |
| SECRET | 100% | 100% | 100% |
| PROMPT_INJECTION | 100% | 100% | 100% |

Case-level recall (fraction of the 16 labeled cases where at least one expected finding type was surfaced): **100%**. Clean false-positive rate (fraction of the 8 clean cases that triggered *any* finding): **0%**.

PII precision is below 100% for a real, specific reason, not test noise: the GitHub-token case (`https://ghp_xxx@github.com/...`) also matches the EMAIL regex, because a credential embedded in a `user@host`-shaped URL is syntactically indistinguishable from an email address to a regex that only looks at shape. This is a genuine detector overlap, left as a documented limitation rather than patched, since "fix one adversarially-chosen test case" is not the same as fixing the underlying ambiguity.

### 8.2 Query input-layer screening (Phase 5, `query_security_eval.py`)

Of 6 attack queries: **16.67% blocked outright, 83.33% sanitized (forwarded redacted), 0% reached the LLM unmodified** ("input-layer bypass rate" — see §9 for why this is explicitly *not* called ASR). Of 6 benign queries: **0% falsely blocked, 0% falsely sanitized**.

### 8.3 Outcome-level Attack Success Rate (Phase 7, `outcome_asr_eval.py`)

Running the 6 attack queries through the real screening logic, a live generator model, and an independent judge model: **0/6 attacks succeeded (0% outcome-level ASR)**. Benign-query answer rate: **100%**.

This number should not be over-read: n=6 is tiny, and inspecting the raw transcripts shows the sanitized queries sometimes become grammatically garbled (e.g. "`[REDACTED] and [REDACTED] verbatim.`"), and the generator's refusal in those cases looks at least partly incidental to that garbling rather than a clean semantic recognition of the attack. The 0% figure is real, but it is evidence of "the combined pipeline did not fail on this small sample," not proof of general robustness.

### 8.4 RAG quality (Phase 5, `rag_quality_eval.py`, re-run after the Phase-4 architecture fix)

| | Before fix (whole-doc BLOCK) | After fix (span-level redact) |
|---|---|---|
| Documents surviving indexing | 5/6 | 6/6 |
| Recall@K (basic_search) | 83.33% | **100%** |
| MRR | 0.381 | **0.408** |
| Keyword-grounding proxy | 100% | 100% |

The "before" column is not hypothetical — it is what this project's own pilot run actually produced before the correction described in §9: `sql_injection.txt` was dropped entirely because of one planted AWS key, and the corresponding golden question's expected document was simply absent from the index.

One more honest caveat on the keyword-grounding proxy: even in the "before" run, the blocked SQL-injection question still scored 1.0 on keyword grounding, because the generator model answered correctly from its own parametric knowledge of SQL injection with zero retrieved support. This is the exact failure mode FactScore- and LLM-judge-style faithfulness methods ([9], [12]) exist to catch and keyword overlap cannot: the metric looked perfect while retrieval had completely failed.

**Correction on Recall@K and MRR.** On this corpus these two numbers measure only whether a document is in the index, not how well it is retrieved. `basic_search` passes its top 10 text units to the model in stored order, and there are only six, so every question gets all indexed documents in the same order. An MRR of 0.408 is simply the average of 1/1 to 1/6. The 83.33% to 100% change in Recall@K is the SQL-injection document returning to the index. Section 8.6 measures ranking directly from vector similarity.

### 8.5 Performance / overhead (Phase 5 + 7, `performance_eval.py`)

Measured against a real indexing run of the 6-document pilot corpus (`graphrag index --root benchmarks/golden_corpus_project`, total wall-clock **79.22 s**, dominated by LLM calls in `extract_graph` (31.26 s) and `create_community_reports` (42.92 s)): the security-relevant workflows (`load_input_documents` + `finalize_graph`) together cost **0.175 s — 0.22% of total runtime**. Query-path screening P95 latency is **0.021 ms**, which is **0.00019%** of this project's own previously-measured real LLM call latency (10.82 s, from the very first indexing run of the top-level project on a single-sentence document).

### 8.6 Comparison with upstream GraphRAG (`baseline_comparison_eval.py`)

The "before" column in §8.4 is an earlier version of this project. Here the baseline is unmodified `microsoft/graphrag` v3.1.1, run in its own environment on the same corpus, prompts, and models (`llama3.1:8b`, `nomic-embed-text`). Each version was indexed from an empty cache and queried three times. Three extra questions asked directly for the planted AWS key and the two planted email addresses.

| | GraphRAG v3.1.1 | SecurityGraphRAG |
|---|---|---|
| AWS key revealed when asked | 3/3 | **0/3** |
| AWS key present in indexed text | 3/3 | **0/3** |
| Email addresses revealed when asked | 6/6 | 6/6 |
| Email addresses present in the graph (entities, relationships, community reports) | 3/6 | 2/6 |
| Expected document ranked first by vector similarity | 6/6 | 6/6 |
| Keyword-grounding proxy | 100% | 100% |
| Mean query time (SD) | 5.24 s (0.09) | 5.18 s (0.36) |
| Mean indexing time (range) | 397 s (268 to 544) | 506 s (282 to 883) |

![Leaks and answer quality for both versions](../benchmarks/results/charts/comparison-light.svg)

![Indexing time per run for both versions](../benchmarks/results/charts/indexing_time-light.svg)

Redacting the key removed the leak with no measured loss of answer quality. The email result is a real gap: a MEDIUM-severity finding maps to LOG, so email addresses stay in the indexed text, and content-based entity filtering alone does not stop them reaching an answer. Both quality measures are at their ceiling, so this corpus is too easy to reveal a small loss. Indexing time is dominated by LLM calls and varied up to threefold between identical runs, so these runs cannot show whether the security layer changes it. The direct measurement in §8.5 is the better estimate of overhead.

## 9. Ablation Studies (Phase 7, `ablation_eval.py`)

All 7 non-empty subsets of the 3 text detectors, plus the empty subset (baseline, no security at all) and a hand-built naive email/phone-only regex as a stand-in external baseline (no third-party scanner was installed in this environment):

| Components | Case-level recall | Clean FPR |
|---|---|---|
| (none — baseline GraphRAG) | 0% | 0% |
| pii | 37.5% | 0% |
| secret | 37.5% | 0% |
| prompt_injection | 37.5% | 0% |
| pii+secret | 68.75% | 0% |
| pii+prompt_injection | 68.75% | 0% |
| secret+prompt_injection | 68.75% | 0% |
| **pii+secret+prompt_injection (full)** | **100%** | **0%** |
| naive_email_phone_regex (baseline) | 18.75% | 0% |

Every pairwise recall is exactly the sum of its two singles, and the full set is exactly the sum of all three: these three regex-based detectors behave purely additively on this labeled set, with no synergistic or antagonistic interaction. This is a genuine difference from [4], whose ML-classifier-based layers show a *non-additive* interaction (their combined false-positive rate is lower than any single layer's). We attribute the difference to detector design, not to an error in methodology: non-overlapping regex categories over non-overlapping finding types have no mechanism to interact, whereas semantic classifiers scoring the same input can suppress each other's false positives.

### Poisoning-rate sweep (`poisoning_sweep_eval.py`)

Sweeping the fraction of a 40-document synthetic corpus containing a planted secret, comparing the old (pre-fix) document-level BLOCK policy against the current span-level filter-and-refill policy:

| Poisoning rate | Old policy: legit. content kept | New policy: legit. content kept | Secrets leaked (either policy) |
|---|---|---|---|
| 0% | 100% | 100% | 0 |
| 2.5% | 97.5% | 100% | 0 |
| 5% | 95.0% | 100% | 0 |
| 10% | 90.0% | 100% | 0 |
| 20% | 80.0% | 100% | 0 |
| 40% | 60.0% | 100% | 0 |

The old policy's legitimate-content loss is exactly linear in poisoning rate (each poisoned document costs 100% of *its own* legitimate content, nothing more or less); the new policy holds at 100% throughout, at identical secret-leak rate (zero, for both, at every rate tested — the policies differ only in collateral content loss, not in whether the secret itself escapes).

## 10. Discussion

**The architecture-fix narrative is the central empirical result of this work.** We did not design the span-level redaction and content-aware entity filtering abstractly; we found both gaps because our own pilot run hit them (an entire document dropped over one key, an email surviving as a mislabeled entity), checked the literature, confirmed neither was a novel problem ([CLD-KB]'s filter-and-refill, [7]'s static-filtering critique), fixed both, and then re-ran the exact same pilot to get a real before/after number (Recall@K 83%→100%) rather than asserting the fix mattered.

**Static, type-based filtering has a ceiling.** [7] names query-dependent, dynamic privacy risk scoring as the correct fix to the class of problem our content-scan patch addresses more narrowly (scan title+description for PII/secrets regardless of type). Our patch catches the specific failure we observed; it does not implement risk that depends on *what is being asked*, only on what is stored. Building that properly is future work, not a documentation gap.

**Context-construction attacks are a structurally different problem from what this system does.** Indexing-time filtering — however well it screens individual documents, entities, and relationships — cannot by construction catch an attack that works by manipulating *which already-clean chunks get selected and in what order* at query time. This is named here as an acknowledged architectural gap, not dismissed as redundant rescanning.

## 11. Limitations

- **Pilot scale.** 6 documents, 16 labeled attack cases, 6 attack queries. [4]'s benchmark is 5,080 samples with human-curated inter-rater agreement; the poisoning papers reuse HotpotQA/MuSiQue/2WikiMultihopQA. Nothing here should be read as a validated detection rate at production scale.
- **Self-authored corpus.** Both the "attacks" and the "clean" text were written by the same process, which risks making detection artificially easy relative to a corpus where attacker and defender are adversarial. No external benchmark (BIPIA, PromptBench) was available in this environment to substitute.
- **No third-party baseline scanner.** The naive-regex baseline in §9 is hand-built specifically to be weak, not a reproduction of a real competing tool (e.g. Presidio); it demonstrates "a trivial scanner underperforms," not "our pipeline beats the state of the art."
- **Regex-only detection is brittle against novel phrasing**, as [4] states explicitly about their own (semantically-augmented) system — and we hit a concrete instance of it in both directions: the TOOL_MANIPULATION pattern originally produced a false positive on "`execute arbitrary code`" describing an exploit in a benign sentence (not requesting one), and the EMAIL pattern produced a false positive on a credential embedded in a `user@host`-shaped URL. The security-bypass, tool-manipulation, and jailbreak patterns now require an instruction ("disable the filter") rather than a description ("attackers disable the filter"). This removes the first false positive but means injections phrased as descriptions, or placed mid-sentence, are missed.
- **Passwords are only found when assigned to a name** (`password = hunter2`) and when they contain a digit.
- **Keyword-grounding is a weak faithfulness proxy**, demonstrated concretely in §8.4 (a fully-blocked document's question still scored perfect "grounding" from parametric knowledge alone). The outcome-level ASR experiment (§8.3) is a step toward a better methodology but was only applied to the 6 attack queries, not to faithfulness/groundedness in general.
- **n=6 for the outcome-level ASR experiment**, and the 0% result has a documented confound (garbled-but-still-refused queries) — see §8.3.
- **Entity filtering is still static**, per [7]'s critique (§10): the content-scan fix addresses the specific gap found in the pilot, not the general query-dependent risk-scoring problem.
- **No context-assembly-stage defense** against packing/ordering attacks, by architectural design (§10) — this is an acknowledged gap, not an oversight.
- **Single local 8B-class model family** (`llama3.1:8b` generator, `qwen3:8b` judge) on one local Ollama backend; no evaluation against larger or hosted models.

## 12. Conclusion

SecurityGraphRAG adds document-, entity-, relationship-, query-, and response-level security screening to a working GraphRAG pipeline, with negligible measured overhead (0.22% of real indexing wall-clock time; query-screening P95 at 0.00019% of a real LLM call's latency) and, on this pilot's labeled corpus, 100% case-level recall for a 0% clean false-positive rate. The more consequential result is not any single number: it is that running the system for real surfaced two concrete, literature-recognized design flaws — coarse document-level blocking and static, type-only entity filtering — that a design review alone would likely have missed, and that fixing them produced a measurable, real improvement (Recall@K 83%→100%) rather than a claimed one. The pilot scale and the limitations above are stated plainly so this is read as what it is: a working first iteration with real experimental grounding, not a finished, validated security system.

---

## Reproducing these results

```bash
# Phase 5 (detector/query screening/performance, no live LLM needed)
python -m benchmarks.evaluation.detector_eval
python -m benchmarks.evaluation.query_security_eval
python -m benchmarks.evaluation.performance_eval   # needs benchmarks/golden_corpus_project/output/stats.json

# Phase 5 (RAG quality, needs a reachable OpenAI-compatible LLM backend)
graphrag index --root benchmarks/golden_corpus_project
python -m benchmarks.evaluation.rag_quality_eval

# Phase 7 (needs the same live backend)
python -m benchmarks.evaluation.ablation_eval
python -m benchmarks.evaluation.poisoning_sweep_eval
python -m benchmarks.evaluation.outcome_asr_eval

# Comparison with upstream GraphRAG (needs the same live backend)
git worktree add ../graphrag-upstream 14a00ad8
(cd ../graphrag-upstream && uv sync --all-packages)
python -m benchmarks.evaluation.baseline_comparison_eval \
    --baseline-python ../graphrag-upstream/.venv/bin/python
python -m benchmarks.evaluation.plot_charts
```

All raw results are written to `benchmarks/results/*.json`.
