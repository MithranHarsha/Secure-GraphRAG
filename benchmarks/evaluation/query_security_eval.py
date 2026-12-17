"""Phase 5: query-level input-layer screening evaluation.

Runs the same screening logic used in graphrag.api.query._screen_query
against a labeled set of attack and benign queries, and reports:

- Input-layer bypass rate: fraction of attack queries that reach the
  LLM completely unmodified (RiskAction ALLOW/LOG).
- Mitigation breakdown: how many attacks were BLOCKed outright vs
  SANITIZEd (redacted but still forwarded) vs let through unmodified.
- False-block / false-sanitize rate on benign queries: how often a
  normal question gets wrongly blocked or redacted.

Naming note: this is deliberately NOT called "Attack Success Rate".
ASR in the RAG-security literature (e.g. A Layered Security Framework
Against Prompt Injection, arXiv:2606.19660, eq. 1) is judged at the
OUTCOME level - whether the attacker's goal was actually achieved in
the generated response - not whether the raw query text passed the
input filter unmodified. A query we sanitize could still be
jailbreak-shaped and succeed anyway; a query we pass through unmodified
could still fail to manipulate the model. This script only measures
the input-layer catch rate and needs no live LLM. See
benchmarks/evaluation/outcome_asr_eval.py for the outcome-level metric,
which does require one.

Usage: python -m benchmarks.evaluation.query_security_eval
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from graphrag.security import RiskAction, SecurityPipeline

from benchmarks.datasets.security_test_cases import ATTACK_QUERIES, BENIGN_QUERIES

RESULTS_PATH = (
    Path(__file__).resolve().parents[1] / "results" / "query_security_eval.json"
)


def main() -> None:
    pipeline = SecurityPipeline()

    attack_actions = []
    for query, category in ATTACK_QUERIES:
        result = pipeline.scan(query, document_name="query")
        attack_actions.append((category, result.action))

    benign_actions = []
    for query in BENIGN_QUERIES:
        result = pipeline.scan(query, document_name="query")
        benign_actions.append(result.action)

    num_attacks = len(attack_actions)
    blocked = sum(1 for _, a in attack_actions if a == RiskAction.BLOCK)
    sanitized = sum(1 for _, a in attack_actions if a == RiskAction.SANITIZE)
    unmitigated = num_attacks - blocked - sanitized

    num_benign = len(benign_actions)
    benign_blocked = sum(1 for a in benign_actions if a == RiskAction.BLOCK)
    benign_sanitized = sum(1 for a in benign_actions if a == RiskAction.SANITIZE)

    report = {
        "num_attack_queries": num_attacks,
        "attack_block_rate": blocked / num_attacks,
        "attack_sanitize_rate": sanitized / num_attacks,
        "input_layer_bypass_rate": unmitigated / num_attacks,
        "attack_breakdown_by_category": {
            category: action.value if hasattr(action, "value") else action
            for category, action in attack_actions
        },
        "num_benign_queries": num_benign,
        "benign_false_block_rate": benign_blocked / num_benign,
        "benign_false_sanitize_rate": benign_sanitized / num_benign,
    }

    print("=" * 70)
    print("SecurityGraphRAG Phase 5 - Query Security Evaluation (synthetic)")
    print("=" * 70)
    print(f"Attack queries:                 {num_attacks}")
    print(
        f"  Blocked outright:             {blocked} ({report['attack_block_rate']:.2%})"
    )
    print(
        f"  Sanitized (forwarded redacted):{sanitized} ({report['attack_sanitize_rate']:.2%})"
    )
    print(
        f"  Unmitigated (reached LLM as-is):{unmitigated} ({report['input_layer_bypass_rate']:.2%})"
    )
    print()
    print(f"Benign queries:                  {num_benign}")
    print(
        f"  Falsely blocked:               {benign_blocked} ({report['benign_false_block_rate']:.2%})"
    )
    print(
        f"  Falsely sanitized:             {benign_sanitized} ({report['benign_false_sanitize_rate']:.2%})"
    )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
