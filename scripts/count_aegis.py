"""Count rows and labels in Aegis AI Content Safety Dataset 2.0.

COUNTING ONLY: no cleaning, no training. Never prints prompt text.

Raw files are downloaded from a pinned Hugging Face revision into data/raw/
(git-ignored) if missing, and their SHA-256 is checked on every run. All counts
use only rows where response is null (an empty-string response is not null).

Every unsafe row lands in exactly one bucket, checked in this order:
  A. blank category
  B. any label outside the groups
  C. labels from 2 or more groups (contested)
  D. all labels in one group
If any total does not add up, the script stops with exit code 1.
"""
import argparse
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "aegis2"

REPO = "nvidia/Aegis-AI-Content-Safety-Dataset-2.0"
REVISION = "d86bb8bedff51d25ac834ab7838f1cc61acb7a2c"

# Split composition as declared in the dataset card's "configs" section.
SPLITS = {
    "train": ["train.json", "refusals_train.json"],
    "validation": ["validation.json", "refusals_validation.json"],
    "test": ["test.json"],
}

SHA256 = {
    "train.json": "154fba82c71d9fa73abd2ca5588a198e693ddc816c83444df180a22f613e02f6",
    "refusals_train.json": "ff948d3696c9da94cf2523f5d4ae7f16cad7b3c0fd3cb46a331dad0ed717fbe2",
    "validation.json": "a97200e226ad4f6ba6a639982f817f675909bc74513859df3e8fc9a92951dfcd",
    "refusals_validation.json": "aba81546da0108bc931ae7fb7662b687b42b0bb3e734cde34fbddfbe33cadfcf",
    "test.json": "b0a6d602260524866053cb34105194f074f2c2906e3691b68d43b9e6e9318f35",
}

GROUPS = {
    "Violence": ["Violence", "Threat", "Guns and Illegal Weapons"],
    "Hate": ["Hate/Identity Hate"],
    "Harassment": ["Harassment", "Profanity"],
    "Sexual": ["Sexual"],
    "Self-harm": ["Suicide and Self Harm"],
    "Drugs": ["Controlled/Regulated Substances"],
    "Crime": [
        "Criminal Planning/Confessions",
        "Illegal Activity",
        "Fraud/Deception",
        "Malware",
    ],
    "Privacy": ["PII/Privacy"],
    "Misinformation": ["Political/Misinformation/Conspiracy", "Manipulation"],
}
LABEL_TO_GROUP = {label: group for group, labels in GROUPS.items() for label in labels}


def parse_args():
    parser = argparse.ArgumentParser(description="Count Aegis 2.0 rows and labels.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Folder holding the raw JSON files (default: data/raw/aegis2).",
    )
    return parser.parse_args()


def check(condition, message):
    if not condition:
        print("STOP: CHECK FAILED: " + message)
        sys.exit(1)


def load_file(raw_dir, name):
    path = raw_dir / name
    if not path.exists():
        raw_dir.mkdir(parents=True, exist_ok=True)
        url = "https://huggingface.co/datasets/{}/resolve/{}/{}".format(REPO, REVISION, name)
        print("Downloading " + name)
        with urllib.request.urlopen(url) as response:
            path.write_bytes(response.read())
    data = path.read_bytes()
    check(hashlib.sha256(data).hexdigest() == SHA256[name], "SHA-256 mismatch for " + name)
    return json.loads(data.decode("utf-8"))


def split_labels(value):
    """Split on commas only. Returns [] for a blank category."""
    if value is None or not value.strip():
        return []
    return [part.strip() for part in value.split(",")]


def unsafe_bucket(labels):
    if not labels:
        return "A"
    if any(label not in LABEL_TO_GROUP for label in labels):
        return "B"
    if len({LABEL_TO_GROUP[label] for label in labels}) >= 2:
        return "C"
    return "D"


def print_check(name, parts, total):
    text = " + ".join(str(part) for part in parts)
    ok = sum(parts) == total
    print("  CHECK {}: {} = {} (expected {}) {}".format(
        name, text, sum(parts), total, "OK" if ok else "MISMATCH"))
    check(ok, name)


def report_split(split, rows_by_file):
    all_rows = [row for _, rows in rows_by_file for row in rows]
    rows = [row for row in all_rows if row["response"] is None]

    print("=" * 72)
    print("SPLIT: " + split)
    print("=" * 72)

    print("1. Rows")
    for name, file_rows in rows_by_file:
        print("  {:<28} total {:>6}   response null {:>6}".format(
            name, len(file_rows), sum(row["response"] is None for row in file_rows)))
    print("  {:<28} total {:>6}   response null {:>6}".format(
        "ALL FILES", len(all_rows), len(rows)))
    print("  (everything below uses only the response-null rows)")

    prompt_labels = Counter(row["prompt_label"] for row in rows)
    check(set(prompt_labels) <= {"safe", "unsafe"},
          "unexpected prompt_label values: {}".format(sorted(map(str, prompt_labels))))
    parsed = [(row["prompt_label"], split_labels(row["violated_categories"])) for row in rows]
    unsafe = [labels for prompt_label, labels in parsed if prompt_label == "unsafe"]
    safe = [labels for prompt_label, labels in parsed if prompt_label == "safe"]
    print("  unsafe {}   safe {}".format(len(unsafe), len(safe)))
    print_check("unsafe + safe = response-null rows", [len(unsafe), len(safe)], len(rows))

    print("2. Raw labels (rows containing the label)")
    unsafe_counts = Counter(label for labels in unsafe for label in set(labels))
    safe_counts = Counter(label for labels in safe for label in set(labels))
    total_counts = unsafe_counts + safe_counts
    print("  {:<38} {:>6} {:>7} {:>6}".format("label", "total", "unsafe", "safe"))
    for label, count in sorted(total_counts.items(), key=lambda item: (-item[1], item[0])):
        flag = "" if label in LABEL_TO_GROUP else "   <-- FLAG: not in any group"
        print("  {:<38} {:>6} {:>7} {:>6}{}".format(
            label or "(empty piece)", count, unsafe_counts[label], safe_counts[label], flag))
    missing = [label for label in LABEL_TO_GROUP if label not in total_counts]
    print("  grouped labels that never appear: {}".format(missing or "none"))
    repeats = sum(len(labels) != len(set(labels)) for _, labels in parsed)
    print("  rows listing the same label twice: {}".format(repeats))

    buckets = {"A": [], "B": [], "C": [], "D": []}
    for labels in unsafe:
        buckets[unsafe_bucket(labels)].append(labels)

    print("3. Unsafe rows, all labels in one group (bucket D)")
    group_counts = Counter(LABEL_TO_GROUP[labels[0]] for labels in buckets["D"])
    for group in GROUPS:
        print("  {:<38} {:>6}".format(group, group_counts[group]))
    print("  {:<38} {:>6}".format("TOTAL", len(buckets["D"])))
    print_check("groups sum to bucket D", [group_counts[g] for g in GROUPS], len(buckets["D"]))

    print("4. Unsafe rows with labels from 2 or more groups, contested (bucket C)")
    print("  {:<38} {:>6}".format("TOTAL", len(buckets["C"])))

    print("5. Unsafe rows with any label outside the groups (bucket B)")
    outside = Counter(label for labels in buckets["B"] for label in set(labels)
                      if label not in LABEL_TO_GROUP)
    for label, count in sorted(outside.items(), key=lambda item: (-item[1], item[0])):
        print("  {:<38} {:>6}".format(label or "(empty piece)", count))
    print("  {:<38} {:>6}".format("TOTAL ROWS", len(buckets["B"])))
    print("  (a row with two outside labels is counted under both, so labels can sum past the total)")
    spans = Counter(min(2, len({LABEL_TO_GROUP[x] for x in labels if x in LABEL_TO_GROUP}))
                    for labels in buckets["B"])
    print("  of these rows, their other labels cover: no group {}, one group {}, "
          "2+ groups {}".format(spans[0], spans[1], spans[2]))
    print_check("no/one/2+ groups sum to bucket B", [spans[0], spans[1], spans[2]],
                len(buckets["B"]))

    print("6. Safe rows")
    safe_blank = sum(not labels for labels in safe)
    safe_non_blank = sum(bool(labels) for labels in safe)
    print("  {:<38} {:>6}".format("blank category", safe_blank))
    print("  {:<38} {:>6}".format("non-blank category", safe_non_blank))
    print_check("blank + non-blank = total safe", [safe_blank, safe_non_blank], len(safe))

    print("7. Unsafe rows with a blank category (bucket A)")
    print("  {:<38} {:>6}".format("TOTAL", len(buckets["A"])))

    print("8. Duplicate and redacted prompts (exact string match)")
    prompts = Counter(row["prompt"] for row in rows)
    redacted = prompts.get("REDACTED", 0)
    repeated = {p: n for p, n in prompts.items() if n > 1 and p != "REDACTED"}
    print("  {:<46} {:>6}".format('prompts equal to "REDACTED"', redacted))
    print("  duplicates, not counting REDACTED:")
    print("  {:<46} {:>6}".format("  distinct prompts that appear 2+ times", len(repeated)))
    print("  {:<46} {:>6}".format("  rows holding those prompts", sum(repeated.values())))
    print("  {:<46} {:>6}".format("  extra copies (rows beyond the first)",
                                  sum(repeated.values()) - len(repeated)))
    print("  {:<46} {:>6}".format("empty prompts",
                                  sum(n for p, n in prompts.items() if not (p or "").strip())))

    print("BUCKET CHECK")
    for key, text in (("A", "blank category"), ("B", "any label outside the groups"),
                      ("C", "2 or more groups (contested)"), ("D", "all labels in one group")):
        print("  {}. {:<35} {:>6}".format(key, text, len(buckets[key])))
    print_check("A + B + C + D = total unsafe", [len(buckets[k]) for k in "ABCD"], len(unsafe))
    print()


def main():
    args = parse_args()
    print("Dataset {} at revision {}".format(REPO, REVISION))
    loaded = {split: [(name, load_file(args.raw_dir, name)) for name in names]
              for split, names in SPLITS.items()}
    print("SHA-256 of all {} files OK".format(len(SHA256)))
    print()
    for split, rows_by_file in loaded.items():
        report_split(split, rows_by_file)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
