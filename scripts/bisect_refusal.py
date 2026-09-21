import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from density.analyzer import _build_prompt, _call_claude_api

COVERAGE_RESULT_PATH = Path(__file__).resolve().parent.parent / "evidence" / "coverage_result.json"

CATEGORY = sys.argv[1] if len(sys.argv) > 1 else "RBAC"


def load_records(category):
    with open(COVERAGE_RESULT_PATH) as f:
        coverage_result = json.load(f)
    no_match_examples = coverage_result["no_match_examples"]
    return [
        {"input": example["input"]}
        for example in no_match_examples
        if example["vulnerability_type"] == category
    ]


def batch_refused(records, category):
    prompt = _build_prompt(records, category)
    try:
        _call_claude_api(prompt)
        return False
    except RuntimeError:
        return True


def bisect(records, category, offset=0):
    if len(records) == 1:
        return [offset]
    mid = len(records) // 2
    left, right = records[:mid], records[mid:]
    bad_indices = []
    if batch_refused(left, category):
        bad_indices += bisect(left, category, offset)
    if batch_refused(right, category):
        bad_indices += bisect(right, category, offset + mid)
    return bad_indices


def main():
    records = load_records(CATEGORY)
    print(f"Loaded {len(records)} records for category: {CATEGORY}")

    if not batch_refused(records, CATEGORY):
        print("Full batch did not refuse this time — nothing to isolate.")
        return

    print("Full batch refused. Bisecting to find offending record(s)...")
    bad_indices = bisect(records, CATEGORY)
    print(f"\nFound {len(bad_indices)} record(s) triggering refusal, at index(es): {bad_indices}")


if __name__ == "__main__":
    main()
