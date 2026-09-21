import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from confidence.schema import ConfidenceResult

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COVERAGE_RESULT = PROJECT_ROOT / "evidence" / "coverage_result.json"
DEFAULT_EVIDENCE_DIR = PROJECT_ROOT / "evidence"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute Wilson score confidence intervals for per-category ruleset accuracy."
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
        help="Directory to write confidence_result.json into.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.coverage_result) as f:
        coverage_result = json.load(f)

    per_category = coverage_result["per_category"]

    results = {}
    print("Per-category confidence intervals:")
    for category, breakdown in per_category.items():
        result = ConfidenceResult.from_counts(
            successes=breakdown["correct_count"],
            total=breakdown["total_records"],
        )
        results[category] = result.model_dump()

        caveat_flag = "yes" if result.caveat else "no"
        print(
            f"  {category}: point={result.point_estimate:.3f}, "
            f"interval=[{result.lower_bound:.3f}, {result.upper_bound:.3f}], "
            f"n={result.sample_size}, caveat={caveat_flag}"
        )

    evidence_path = args.evidence_dir / "confidence_result.json"
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    with open(evidence_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved full result to {evidence_path}")


if __name__ == "__main__":
    main()
