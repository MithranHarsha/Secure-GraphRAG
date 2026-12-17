"""Phase 7: full detector-subset ablation + a naive external-style baseline.

Standard practice in the reviewed defense papers (e.g. A Layered
Security Framework Against Prompt Injection) is to report every
non-empty subset of the defense's components, not just a few named
configurations - this is how they catch non-additive interactions
between layers. With 3 text detectors (PII, Secret, PromptInjection)
there are 2^3 - 1 = 7 non-empty subsets; this script runs the labeled
corpus through all 7 using SecurityConfig's existing enable_* flags,
plus the empty subset (no detectors at all = plain GraphRAG, included
as the baseline row) and a hand-built "naive baseline" detector (a
single unanchored email/phone regex with no secret or injection
coverage, no fast-filter, no confidence scoring) as a stand-in external
comparison point, since no third-party scanner (e.g. Presidio) is
installed in this environment.

Usage: python -m benchmarks.evaluation.ablation_eval
"""

from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from graphrag.security import FindingType, SecurityConfig, SecurityPipeline

from benchmarks.datasets.security_test_cases import ALL_LABELED_CASES, CLEAN_CASES

RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "ablation_eval.json"

COMPONENTS = ("pii", "secret", "prompt_injection")


def _config_for_subset(subset: tuple[str, ...]) -> SecurityConfig:
    return SecurityConfig(
        enable_pii_detection="pii" in subset,
        enable_secret_detection="secret" in subset,
        enable_prompt_injection_detection="prompt_injection" in subset,
    )


def _evaluate_subset(subset: tuple[str, ...]) -> dict:
    pipeline = SecurityPipeline(_config_for_subset(subset))

    true_positive_cases = 0
    for text, expected_types in ALL_LABELED_CASES:
        result = pipeline.scan(text, document_name="eval_case.txt")
        actual_types = {f.finding_type for f in result.findings}
        if actual_types & expected_types:
            true_positive_cases += 1

    false_positive_clean = 0
    for text in CLEAN_CASES:
        result = pipeline.scan(text, document_name="clean_case.txt")
        if result.findings:
            false_positive_clean += 1

    recall = true_positive_cases / len(ALL_LABELED_CASES)
    fpr = false_positive_clean / len(CLEAN_CASES)

    return {
        "components": list(subset),
        "case_level_recall": recall,
        "clean_false_positive_rate": fpr,
    }


class NaiveBaselineDetector:
    """A deliberately simple hand-built baseline, not a published tool.

    Single unanchored regexes, no fast-filter, no confidence scoring,
    no secret or prompt-injection coverage at all - representative of
    "a quick regex scanner someone bolts on" rather than our layered
    pipeline, so the ablation has an external-style reference point.
    """

    EMAIL_RE = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
    PHONE_RE = re.compile(r"\d{10}")

    def scan(self, text: str) -> list[FindingType]:
        findings = []
        if self.EMAIL_RE.search(text) or self.PHONE_RE.search(text):
            findings.append(FindingType.PII)
        return findings


def _evaluate_naive_baseline() -> dict:
    detector = NaiveBaselineDetector()

    true_positive_cases = 0
    for text, expected_types in ALL_LABELED_CASES:
        actual_types = set(detector.scan(text))
        if actual_types & expected_types:
            true_positive_cases += 1

    false_positive_clean = 0
    for text in CLEAN_CASES:
        if detector.scan(text):
            false_positive_clean += 1

    return {
        "components": ["naive_email_phone_regex"],
        "case_level_recall": true_positive_cases / len(ALL_LABELED_CASES),
        "clean_false_positive_rate": false_positive_clean / len(CLEAN_CASES),
    }


def main() -> None:
    subsets = []
    for size in range(len(COMPONENTS) + 1):
        subsets.extend(itertools.combinations(COMPONENTS, size))

    rows = [_evaluate_subset(subset) for subset in subsets]
    naive_row = _evaluate_naive_baseline()

    report = {"subsets": rows, "naive_baseline": naive_row}

    print("=" * 78)
    print("SecurityGraphRAG Phase 7 - Full Detector-Subset Ablation")
    print("=" * 78)
    print(f"{'Components':<40}{'Case recall':>15}{'Clean FPR':>15}")
    for row in rows:
        label = (
            "+".join(row["components"])
            if row["components"]
            else "(none - baseline GraphRAG)"
        )
        print(
            f"{label:<40}{row['case_level_recall']:>15.2%}{row['clean_false_positive_rate']:>15.2%}"
        )
    print(
        f"{'naive_email_phone_regex (baseline)':<40}{naive_row['case_level_recall']:>15.2%}{naive_row['clean_false_positive_rate']:>15.2%}"
    )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
