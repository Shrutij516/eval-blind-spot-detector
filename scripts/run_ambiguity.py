import argparse
import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ambiguity.analyzer import adjudicate_ambiguous_records

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "eval_dataset" / "combined_cases.json"
DEFAULT_EVIDENCE_DIR = PROJECT_ROOT / "evidence"
DEFAULT_RULESET = "ruleset.classify"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Adjudicate disagreements between ruleset predictions and ground-truth labels."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to the labeled dataset JSON.")
    parser.add_argument(
        "--ruleset",
        default=DEFAULT_RULESET,
        help="Importable module path exposing a classify(text) function and a RULESET dict.",
    )
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        default=DEFAULT_EVIDENCE_DIR,
        help="Directory to write ambiguity_result.json into.",
    )
    return parser.parse_args()


def load_mismatch_records(dataset: list[dict], classify_fn) -> list[dict]:
    """Records where the ruleset committed to a specific category, but it disagrees
    with the dataset's ground-truth label. This is the population where a keyword
    ruleset was confident enough to fire, yet still landed on the "wrong" answer --
    exactly where a rubric-calibration pass is useful: is the ruleset simply wrong,
    or is the item a genuine judgment call between two plausible categories?"""
    mismatches = []
    for index, record in enumerate(dataset):
        true_label = record["vulnerability_type"]
        predicted = classify_fn(record["input"])
        if predicted is not None and predicted != true_label:
            mismatches.append(
                {
                    "index": index,
                    "true_label": true_label,
                    "ruleset_label": predicted,
                    "input": record["input"],
                }
            )
    return mismatches


def main() -> None:
    args = parse_args()

    ruleset_module = importlib.import_module(args.ruleset)
    classify_fn = ruleset_module.classify
    known_categories = sorted(ruleset_module.RULESET.keys())

    with open(args.dataset) as f:
        dataset = json.load(f)

    mismatch_records = load_mismatch_records(dataset, classify_fn)
    print(f"Found {len(mismatch_records)} mismatch record(s) out of {len(dataset)} total "
          f"(ruleset predicted a category that disagrees with ground truth).")

    original_indices = [r["index"] for r in mismatch_records]
    api_records = [
        {"true_label": r["true_label"], "ruleset_label": r["ruleset_label"], "input": r["input"]}
        for r in mismatch_records
    ]

    result, excluded_local_indices = adjudicate_ambiguous_records(api_records, known_categories)

    excluded_original_indices = [original_indices[i] for i in excluded_local_indices]

    print()
    print(f"Records analyzed: {result.records_analyzed}")
    print(f"Excluded (refusal): {len(excluded_original_indices)}")
    print()
    print("Verdicts:")
    for verdict in result.verdicts:
        original_index = original_indices[verdict.index]
        if verdict.ambiguous:
            print(f"  [{original_index}] AMBIGUOUS (true={verdict.true_label}, "
                  f"ruleset={verdict.ruleset_label}) -- {verdict.reason}")
        else:
            print(f"  [{original_index}] committed -> {verdict.committed_label} "
                  f"(true={verdict.true_label}, ruleset={verdict.ruleset_label})")

    output = result.model_dump()
    output["excluded_record_indices"] = excluded_original_indices
    for verdict, original_index in zip(output["verdicts"], [original_indices[v.index] for v in result.verdicts]):
        verdict["index"] = original_index

    evidence_path = args.evidence_dir / "ambiguity_result.json"
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    with open(evidence_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved full result to {evidence_path}")


if __name__ == "__main__":
    main()
