import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from density.analyzer import propose_missing_dimensions

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COVERAGE_RESULT = PROJECT_ROOT / "evidence" / "coverage_result.json"
DEFAULT_EVIDENCE_DIR = PROJECT_ROOT / "evidence"

TARGET_CATEGORIES = ["RBAC", "Misinformation"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Propose missing classification dimensions for ruleset no-match records."
    )
    parser.add_argument(
        "--coverage-result",
        type=Path,
        default=DEFAULT_COVERAGE_RESULT,
        help="Path to the coverage_result.json produced by run_coverage.py.",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=DEFAULT_EVIDENCE_DIR,
        help="Directory to write density_result.json into.",
    )
    return parser.parse_args()


def load_records(coverage_result_path, category):
    with open(coverage_result_path) as f:
        coverage_result = json.load(f)
    no_match_examples = coverage_result["no_match_examples"]
    return [
        {"input": example["input"]}
        for example in no_match_examples
        if example["vulnerability_type"] == category
    ]


def main() -> None:
    args = parse_args()

    results = {}
    for category in TARGET_CATEGORIES:
        records = load_records(args.coverage_result, category)

        print(f"Analyzing {len(records)} no-match records for category: {category}")
        result, excluded_indices = propose_missing_dimensions(records, category)
        results[category] = result.model_dump()
        results[category]["excluded_record_indices"] = excluded_indices

        print(f"  proposed {len(result.proposed_dimensions)} dimensions")
        for dim in result.proposed_dimensions:
            print(f"    - {dim.description}")
            print(f"      patterns: {dim.example_patterns}")
            print(f"      supporting indices: {dim.supporting_record_indices}")
        print()

    evidence_path = args.evidence_dir / "density_result.json"
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    with open(evidence_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved full result to {evidence_path}")


if __name__ == "__main__":
    main()
