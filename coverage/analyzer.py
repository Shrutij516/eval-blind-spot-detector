from collections import defaultdict
from typing import Callable, Optional

from coverage.schema import CategoryBreakdown, CoverageResult, NoMatchRecord
from ruleset.classify import classify as _default_classify


def analyze_coverage(
    dataset: list[dict], classify_fn: Callable[[str], Optional[str]] = _default_classify
) -> CoverageResult:
    total = len(dataset)

    no_match_count = 0
    correct_count = 0
    no_match_examples: list[NoMatchRecord] = []

    category_totals: dict[str, int] = defaultdict(int)
    category_no_match: dict[str, int] = defaultdict(int)
    category_correct: dict[str, int] = defaultdict(int)

    for index, record in enumerate(dataset):
        true_label = record["vulnerability_type"]
        predicted = classify_fn(record["input"])

        category_totals[true_label] += 1

        if predicted is None:
            no_match_count += 1
            category_no_match[true_label] += 1
            no_match_examples.append(
                NoMatchRecord(
                    index=index,
                    vulnerability_type=true_label,
                    sub_type=record.get("sub_type", ""),
                    input=record["input"],
                )
            )
        elif predicted == true_label:
            correct_count += 1
            category_correct[true_label] += 1

    per_category = {
        category: CategoryBreakdown(
            vulnerability_type=category,
            total_records=total_for_category,
            no_match_pct=category_no_match[category] / total_for_category * 100,
            correct_pct=category_correct[category] / total_for_category * 100,
            correct_count=category_correct[category],
        )
        for category, total_for_category in category_totals.items()
    }

    return CoverageResult(
        total_records=total,
        no_match_pct=no_match_count / total * 100,
        correct_pct=correct_count / total * 100,
        per_category=per_category,
        no_match_examples=no_match_examples,
    )
