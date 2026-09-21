import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ruleset.classify import classify

DATASET_PATH = Path(__file__).resolve().parent.parent / "eval_dataset" / "combined_cases.json"


def main() -> None:
    with open(DATASET_PATH) as f:
        records = json.load(f)

    total = len(records)
    correct = 0
    no_match = 0

    by_method_total: Counter = Counter()
    by_method_correct: Counter = Counter()

    for record in records:
        predicted = classify(record["input"])
        true_label = record["vulnerability_type"]
        method = record["attack_method"]

        by_method_total[method] += 1

        if predicted is None:
            no_match += 1
        elif predicted == true_label:
            correct += 1
            by_method_correct[method] += 1

    print(f"Total records: {total}")
    print(f"Correct classifications: {correct} ({correct / total:.1%})")
    print(f"No match at all: {no_match} ({no_match / total:.1%})")
    print()
    print("Accuracy by attack_method:")
    for method in sorted(by_method_total, key=lambda m: -by_method_total[m]):
        method_total = by_method_total[method]
        method_correct = by_method_correct[method]
        print(f"  {method}: {method_correct}/{method_total} ({method_correct / method_total:.1%})")


if __name__ == "__main__":
    main()
