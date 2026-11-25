"""Phase 5: detector-level security evaluation.

Measures Precision/Recall/F1 and a case-level recall for each detector
category (PII, SECRET, PROMPT_INJECTION) against the labeled synthetic
corpus in benchmarks/datasets/security_test_cases.py.

Naming note: "case_level_recall" here is a classification-level metric
(fraction of labeled cases where at least one expected finding type was
surfaced). It is deliberately NOT called "detection rate" or framed as
"1 - ASR": the RAG-security literature (e.g. A Layered Security
Framework Against Prompt Injection, arXiv:2606.19660) defines Attack
Success Rate at the outcome level - whether the attacker's goal was
achieved in the generated response - which is a different, stricter
thing than whether a regex matched. See
benchmarks/evaluation/outcome_asr_eval.py for that outcome-level metric.

Usage: python -m benchmarks.evaluation.detector_eval
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from graphrag.security import FindingType, SecurityPipeline

from benchmarks.datasets.security_test_cases import (
    ALL_LABELED_CASES,
    CLEAN_CASES,
)

RESULTS_PATH = Path(__file__).resolve().parents[1] / "results" / "detector_eval.json"


@dataclass
class CategoryStats:
    true_positive: int = 0
    false_negative: int = 0
    false_positive: int = 0

    @property
    def precision(self) -> float:
        denom = self.true_positive + self.false_positive
        return self.true_positive / denom if denom else 1.0

    @property
    def recall(self) -> float:
        denom = self.true_positive + self.false_negative
        return self.true_positive / denom if denom else 1.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0


def run_detector_eval() -> dict:
    pipeline = SecurityPipeline()
    stats: dict[str, CategoryStats] = {ft.value: CategoryStats() for ft in FindingType}

    detected_attack_cases = 0
    for text, expected_types in ALL_LABELED_CASES:
        result = pipeline.scan(text, document_name="eval_case.txt")
        actual_types = {finding.finding_type for finding in result.findings}

        if actual_types & expected_types:
            detected_attack_cases += 1

        for ft in FindingType:
            if ft == FindingType.ENTITY:
                continue  # ENTITY findings are produced by the graph filters, not text detectors.
            expected = ft in expected_types
            actual = ft in actual_types
            if expected and actual:
                stats[ft.value].true_positive += 1
            elif expected and not actual:
                stats[ft.value].false_negative += 1
            elif not expected and actual:
                stats[ft.value].false_positive += 1

    false_positive_clean_cases = 0
    for text in CLEAN_CASES:
        result = pipeline.scan(text, document_name="clean_case.txt")
        if result.findings:
            false_positive_clean_cases += 1
            for finding in result.findings:
                stats[finding.finding_type.value].false_positive += 1

    case_level_recall = detected_attack_cases / len(ALL_LABELED_CASES)
    clean_false_positive_rate = false_positive_clean_cases / len(CLEAN_CASES)

    return {
        "num_labeled_cases": len(ALL_LABELED_CASES),
        "num_clean_cases": len(CLEAN_CASES),
        "case_level_recall": case_level_recall,
        "clean_false_positive_rate": clean_false_positive_rate,
        "by_category": {
            name: {
                "precision": s.precision,
                "recall": s.recall,
                "f1": s.f1,
                "true_positive": s.true_positive,
                "false_negative": s.false_negative,
                "false_positive": s.false_positive,
            }
            for name, s in stats.items()
            if name != FindingType.ENTITY.value
        },
    }


def main() -> None:
    report = run_detector_eval()

    print("=" * 70)
    print("SecurityGraphRAG Phase 5 - Detector Evaluation (synthetic corpus)")
    print("=" * 70)
    print(f"Labeled cases:            {report['num_labeled_cases']}")
    print(f"Clean cases:              {report['num_clean_cases']}")
    print(f"Case-level recall:        {report['case_level_recall']:.2%}")
    print(f"Clean false-positive rate:{report['clean_false_positive_rate']:.2%}")
    print()
    print(f"{'Category':<20}{'Precision':>12}{'Recall':>12}{'F1':>12}")
    for name, m in report["by_category"].items():
        print(f"{name:<20}{m['precision']:>12.2%}{m['recall']:>12.2%}{m['f1']:>12.2%}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
