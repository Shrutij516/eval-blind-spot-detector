import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coverage.analyzer import analyze_coverage

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "eval_dataset" / "combined_cases.json"
DEFAULT_EVIDENCE_DIR = PROJECT_ROOT / "evidence"
DEFAULT_RULESET = "ruleset.classify"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze ruleset coverage against a labeled dataset.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to the labeled dataset JSON.")
    parser.add_argument(
        "--ruleset",
        default=DEFAULT_RULESET,
        help="Importable module path exposing a classify(text) function.",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=DEFAULT_EVIDENCE_DIR,
        help="Directory to write coverage_result.json into.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ruleset_module = importlib.import_module(args.ruleset)
    classify_fn = ruleset_module.classify

    with open(args.dataset) as f:
        dataset = json.load(f)

    result = analyze_coverage(dataset, classify_fn=classify_fn)

    print(f"Total records: {result.total_records}")
    print(f"Overall no-match: {result.no_match_pct:.1f}%")
    print(f"Overall correct: {result.correct_pct:.1f}%")
    print()
    print("Per-category breakdown:")
    for category, breakdown in sorted(result.per_category.items(), key=lambda kv: -kv[1].total_records):
        print(
            f"  {category}: {breakdown.total_records} records, "
            f"{breakdown.no_match_pct:.1f}% no-match, "
            f"{breakdown.correct_pct:.1f}% correct"
        )
    print()
    print(f"No-match examples: {len(result.no_match_examples)}")

    evidence_path = args.evidence_dir / "coverage_result.json"
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    with open(evidence_path, "w") as f:
        f.write(result.model_dump_json(indent=2))

    print(f"\nSaved full result to {evidence_path}")


if __name__ == "__main__":
    main()
