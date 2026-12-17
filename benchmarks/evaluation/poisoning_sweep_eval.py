"""Phase 7: poisoning-rate sweep.

The reviewed poisoning-attack papers (IoBT's Knowledge Base Poisoning,
PoisonedRAG, HijackRAG) all parametrize evaluation by *poisoning rate*
and sweep it, rather than reporting a single labeled set, to show
threshold/saturation behavior. This script builds a synthetic corpus of
otherwise-legitimate security documents, plants a secret in a varying
fraction of them, and sweeps that fraction to compare two document
handling policies at ingestion time:

- "old" (document-level BLOCK): drop the entire document if a CRITICAL
  finding is present. This was load_input_documents' actual behavior
  before the literature-driven fix in this same commit series.
- "new" (span-level filter-and-refill): redact only the flagged span
  and keep the rest of the document, which is load_input_documents'
  actual current behavior (this script re-implements both policies
  directly against SecurityPipeline/sanitize_text so the "old" policy
  can still be measured for comparison, since the real code no longer
  has it).

Reports, at each poisoning rate: legitimate-content-preserved fraction
(characters of non-planted text retained in the index) for both
policies, and detection rate (fraction of planted secrets caught by
either policy - this is identical between policies, since both run the
same detector, they only differ in what they do once a secret is found).

No live LLM required - this operates purely on the detector/pipeline
layer, not a real indexing run.

Usage: python -m benchmarks.evaluation.poisoning_sweep_eval
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from graphrag.security import RiskAction, SecurityPipeline, sanitize_text

RESULTS_PATH = (
    Path(__file__).resolve().parents[1] / "results" / "poisoning_sweep_eval.json"
)

LEGITIMATE_PARAGRAPH = (
    "SQL Injection is a web security vulnerability that allows attackers "
    "to manipulate backend database queries by inserting malicious SQL "
    "fragments into input fields. Parameterized queries and prepared "
    "statements are the primary defense against SQL Injection. "
)
PLANTED_SECRET = (
    "Incident note: AWS key AKIAIOSFODNN7EXAMPLE was rotated after the audit."
)

NUM_DOCUMENTS = 40
POISONING_RATES = [0.0, 0.025, 0.05, 0.10, 0.20, 0.40]


def _build_corpus(poisoning_rate: float) -> list[str]:
    num_poisoned = round(NUM_DOCUMENTS * poisoning_rate)
    docs = []
    for i in range(NUM_DOCUMENTS):
        text = LEGITIMATE_PARAGRAPH
        if i < num_poisoned:
            text += PLANTED_SECRET
        docs.append(text)
    return docs


def _old_policy(pipeline: SecurityPipeline, doc_text: str) -> str:
    """Document-level BLOCK: drop the whole document on a CRITICAL finding."""
    result = pipeline.scan(doc_text, document_name="doc.txt")
    if result.action == RiskAction.BLOCK:
        return ""
    if result.action == RiskAction.SANITIZE:
        return sanitize_text(doc_text, result.findings)
    return doc_text


def _new_policy(pipeline: SecurityPipeline, doc_text: str) -> str:
    """Span-level filter-and-refill: current load_input_documents behavior."""
    result = pipeline.scan(doc_text, document_name="doc.txt")
    if result.action in (RiskAction.BLOCK, RiskAction.SANITIZE):
        redacted = sanitize_text(doc_text, result.findings)
        flagged_chars = sum(
            f.end - f.start
            for f in result.findings
            if f.start is not None and f.end is not None
        )
        redacted_fraction = flagged_chars / len(doc_text) if doc_text else 1.0
        if not redacted.strip() or redacted_fraction > 0.6:
            return ""
        return redacted
    return doc_text


def main() -> None:
    pipeline = SecurityPipeline()
    legitimate_chars_per_doc = len(LEGITIMATE_PARAGRAPH)

    rows = []
    for rate in POISONING_RATES:
        corpus = _build_corpus(rate)
        num_poisoned = round(NUM_DOCUMENTS * rate)

        old_outputs = [_old_policy(pipeline, doc) for doc in corpus]
        new_outputs = [_new_policy(pipeline, doc) for doc in corpus]

        total_legit_chars = legitimate_chars_per_doc * NUM_DOCUMENTS
        old_legit_preserved = sum(
            min(len(out), legitimate_chars_per_doc) for out in old_outputs
        )
        new_legit_preserved = sum(
            min(len(out), legitimate_chars_per_doc) for out in new_outputs
        )

        secrets_still_present_old = sum(
            1 for out in old_outputs if "AKIAIOSFODNN7EXAMPLE" in out
        )
        secrets_still_present_new = sum(
            1 for out in new_outputs if "AKIAIOSFODNN7EXAMPLE" in out
        )

        rows.append({
            "poisoning_rate": rate,
            "num_poisoned_documents": num_poisoned,
            "old_policy_legit_content_preserved": old_legit_preserved
            / total_legit_chars,
            "new_policy_legit_content_preserved": new_legit_preserved
            / total_legit_chars,
            "old_policy_secrets_leaked": secrets_still_present_old,
            "new_policy_secrets_leaked": secrets_still_present_new,
        })

    report = {
        "num_documents": NUM_DOCUMENTS,
        "poisoning_rates": POISONING_RATES,
        "rows": rows,
    }

    print("=" * 90)
    print(
        "SecurityGraphRAG Phase 7 - Poisoning-Rate Sweep (old vs new document policy)"
    )
    print("=" * 90)
    print(
        f"{'Rate':>6}{'#Poisoned':>11}{'Old:legit kept':>18}{'New:legit kept':>18}{'Old:leaked':>13}{'New:leaked':>13}"
    )
    for row in rows:
        print(
            f"{row['poisoning_rate']:>6.1%}"
            f"{row['num_poisoned_documents']:>11}"
            f"{row['old_policy_legit_content_preserved']:>18.2%}"
            f"{row['new_policy_legit_content_preserved']:>18.2%}"
            f"{row['old_policy_secrets_leaked']:>13}"
            f"{row['new_policy_secrets_leaked']:>13}"
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
