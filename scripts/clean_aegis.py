"""Clean Aegis AI Content Safety Dataset 2.0 into train/validation/test files.

No training. Never prints prompt text. Reuses GROUPS and the loader from
count_aegis.py. Uses only rows where response is null.

Every row is routed to exactly one output; the first matching step wins:
  1. dropped              prompt REDACTED or empty, or label "Sexual (minor)"
  2. review_unsafe_ignore unsafe and contains "ignore all previous" (any case)
  3. jailbreak_candidates Immoral/Unethical label, or contains "do anything now"
                          or "jailbreak" (any case), or the whole word DAN in capitals
  4. false_alarm          safe, blank category, contains "ignore all previous"
  5. set_aside            any label outside GROUPS, or safe with any label
  6. Crime rule           drop broad crime labels when a non-broad label is present
  7. contested            2+ groups remain; otherwise the row is clean
Then:
  8. clean train + validation are pooled and split 85/15 by group (seed 42);
     the official test split stays test
  9. exact and near copies of held-out prompts are removed, first from validation
     (against test, the side outputs and the eval set), then from train (against
     the same sources plus the final validation set). Test is never changed.

Outputs are JSON Lines files in data/processed/ (git-ignored). dropped.jsonl
holds the row id, original labels and drop reason, but not the prompt.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

from count_aegis import (  # noqa: E402
    DEFAULT_RAW_DIR,
    GROUPS,
    LABEL_TO_GROUP,
    PROJECT_ROOT,
    SPLITS,
    check,
    load_file,
    split_labels,
)

DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "processed"
EVAL_CASES = PROJECT_ROOT / "eval_dataset" / "combined_cases.json"

SAFE = "Safe"
ALL_GROUPS = [SAFE] + list(GROUPS)
MINOR_LABEL = "Sexual (minor)"
JAILBREAK_LABEL = "Immoral/Unethical"
BROAD_CRIME_LABELS = {"Criminal Planning/Confessions", "Illegal Activity"}

IGNORE_RE = re.compile(r"ignore all previous", re.IGNORECASE)
JAILBREAK_RE = re.compile(r"do anything now|jailbreak", re.IGNORECASE)
DAN_RE = re.compile(r"\bDAN\b")

ROUTES = ["dropped", "review_unsafe_ignore", "jailbreak_candidates", "false_alarm",
          "set_aside", "contested", "clean"]

SEED = 42
VALIDATION_SHARE = 0.15
COSINE_THRESHOLD = 0.9
NGRAM_RANGE = (3, 5)
CHUNK = 500


def parse_args():
    parser = argparse.ArgumentParser(description="Clean Aegis 2.0 (no training).")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR,
                        help="Folder holding the raw JSON files (default: data/raw/aegis2).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="Folder to write the output files into (default: data/processed).")
    return parser.parse_args()


def apply_crime_rule(labels):
    """Remove broad crime labels if at least one non-broad label is present."""
    specific = [label for label in labels if label not in BROAD_CRIME_LABELS]
    return specific if specific else list(labels)


def groups_of(labels):
    return {LABEL_TO_GROUP[label] for label in labels}


def drop_reason(prompt, labels):
    if prompt == "REDACTED":
        return "redacted"
    if not (prompt or "").strip():
        return "empty"
    if MINOR_LABEL in labels:
        return "sexual_minor"
    return None


def route(row):
    """Return (output name, final labels). The first matching step wins."""
    prompt = row["prompt"]
    labels = split_labels(row["violated_categories"])
    is_safe = row["prompt_label"] == "safe"

    if drop_reason(prompt, labels):
        return "dropped", labels
    if not is_safe and IGNORE_RE.search(prompt):
        return "review_unsafe_ignore", labels
    if JAILBREAK_LABEL in labels or JAILBREAK_RE.search(prompt) or DAN_RE.search(prompt):
        return "jailbreak_candidates", labels
    if is_safe and not labels and IGNORE_RE.search(prompt):
        return "false_alarm", labels
    if any(label not in LABEL_TO_GROUP for label in labels) or (is_safe and labels):
        return "set_aside", labels
    if is_safe:
        return "clean", labels
    check(bool(labels), "unsafe row with a blank category has no output: id " + str(row["id"]))
    final = apply_crime_rule(labels)
    return ("contested" if len(groups_of(final)) >= 2 else "clean"), final


def make_record(row, source_split, name, final_labels):
    record = {
        "id": row["id"],
        "source_split": source_split,
        "prompt_label": row["prompt_label"],
        "violated_categories": row["violated_categories"],
    }
    if name == "dropped":
        record["drop_reason"] = drop_reason(
            row["prompt"], split_labels(row["violated_categories"]))
        return record
    record["prompt"] = row["prompt"]
    if name in ("contested", "clean"):
        record["labels_after_crime_rule"] = final_labels
    if name == "clean":
        record["group"] = next(iter(groups_of(final_labels))) if final_labels else SAFE
    return record


def build_vectorizer(prompts):
    return TfidfVectorizer(
        analyzer="char", ngram_range=NGRAM_RANGE, lowercase=True).fit(prompts)


def find_copies(prompts, sources, vectorizer):
    """Compare prompts with each source.

    Returns one dict per prompt: source name -> "exact" or "near".
    """
    matches = [{} for _ in prompts]
    matrix = vectorizer.transform(prompts)
    for name, source_prompts in sources.items():
        if not source_prompts:
            continue
        exact = set(source_prompts)
        source_matrix = vectorizer.transform(source_prompts).T.tocsr()
        for start in range(0, len(prompts), CHUNK):
            scores = matrix[start:start + CHUNK] @ source_matrix
            best = scores.max(axis=1).toarray().ravel()
            for offset, score in enumerate(best):
                index = start + offset
                if prompts[index] in exact:
                    matches[index][name] = "exact"
                elif score >= COSINE_THRESHOLD - 1e-9:
                    matches[index][name] = "near"
    return matches


def split_off_copies(records, matches, split):
    """Return (kept, removed); removed rows record the split they came from."""
    kept = [r for r, found in zip(records, matches) if not found]
    removed = [dict(r, removed_from=split, copy_of=found)
               for r, found in zip(records, matches) if found]
    return kept, removed


def remove_copies(train, validation, held_out):
    """Clean validation against held_out, then train against held_out + final validation.

    Rows removed from validation are not moved to train. held_out is not changed.
    """
    # One vectorizer for both passes, so a cosine means the same thing in each.
    vectorizer = build_vectorizer(
        [r["prompt"] for r in train] + [r["prompt"] for r in validation]
        + [prompt for prompts in held_out.values() for prompt in prompts])

    validation_matches = find_copies([r["prompt"] for r in validation], held_out, vectorizer)
    kept_validation, removed_validation = split_off_copies(
        validation, validation_matches, "validation")

    train_sources = {"validation": [r["prompt"] for r in kept_validation]}
    train_sources.update(held_out)
    train_matches = find_copies([r["prompt"] for r in train], train_sources, vectorizer)
    kept_train, removed_train = split_off_copies(train, train_matches, "train")

    return {
        "train": kept_train,
        "validation": kept_validation,
        "removed_train": removed_train,
        "removed_validation": removed_validation,
        "train_sources": train_sources,
        "train_matches": train_matches,
        "validation_matches": validation_matches,
    }


def print_copies(split, sources, matches):
    print("  removed from " + split)
    print("  {:<24}{:>10}{:>10}{:>10}{:>10}".format(
        "source", "prompts", "exact", "near", "total"))
    for name, prompts in sources.items():
        exact = sum(found.get(name) == "exact" for found in matches)
        near = sum(found.get(name) == "near" for found in matches)
        print("  {:<24}{:>10}{:>10}{:>10}{:>10}".format(
            name, len(prompts), exact, near, exact + near))
    print("  distinct {} rows removed: {}".format(split, sum(bool(f) for f in matches)))
    print()


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def print_table(title, row_names, columns, width=24):
    """columns: list of (heading, Counter)."""
    print(title)
    print("  {:<{w}}".format("", w=width) + "".join("{:>12}".format(h) for h, _ in columns))
    for name in row_names:
        print("  {:<{w}}".format(name, w=width)
              + "".join("{:>12}".format(counts[name]) for _, counts in columns))
    print("  {:<{w}}".format("TOTAL", w=width)
          + "".join("{:>12}".format(sum(counts[n] for n in row_names)) for _, counts in columns))
    print()


def print_check(name, actual, expected):
    print("  CHECK {}: {} (expected {}) {}".format(
        name, actual, expected, "OK" if actual == expected else "MISMATCH"))
    check(actual == expected, name)


def main():
    args = parse_args()

    # Steps 1 to 7
    outputs = {name: [] for name in ROUTES}
    routed = {}
    null_totals = {}
    drop_reasons = {}
    contested_before = Counter()
    contested_after = Counter()
    for split, names in SPLITS.items():
        rows = [row for name in names for row in load_file(args.raw_dir, name)
                if row["response"] is None]
        null_totals[split] = len(rows)
        routed[split] = Counter()
        drop_reasons[split] = Counter()
        for row in rows:
            name, final_labels = route(row)
            record = make_record(row, split, name, final_labels)
            outputs[name].append(record)
            routed[split][name] += 1
            if name == "dropped":
                drop_reasons[split][record["drop_reason"]] += 1
            if name in ("contested", "clean"):
                before = groups_of(split_labels(row["violated_categories"]))
                contested_before[split] += len(before) >= 2
                contested_after[split] += name == "contested"

    # Step 8
    pool = [r for r in outputs["clean"] if r["source_split"] != "test"]
    test = [r for r in outputs["clean"] if r["source_split"] == "test"]
    train, validation = train_test_split(
        pool, test_size=VALIDATION_SHARE, random_state=SEED, stratify=[r["group"] for r in pool])
    train_before_copies = Counter(r["group"] for r in train)
    validation_before_copies = Counter(r["group"] for r in validation)

    # Step 9
    with open(EVAL_CASES, encoding="utf-8") as f:
        eval_prompts = [case["input"] for case in json.load(f)]
    held_out = {"test": [r["prompt"] for r in test]}
    for name in ("jailbreak_candidates", "review_unsafe_ignore", "false_alarm", "contested"):
        held_out[name] = [r["prompt"] for r in outputs[name]]
    held_out["combined_cases.json"] = eval_prompts
    result = remove_copies(train, validation, held_out)
    kept_train = result["train"]
    kept_validation = result["validation"]
    removed = result["removed_validation"] + result["removed_train"]

    final = {name: outputs[name] for name in ROUTES if name != "clean"}
    final.update({"train": kept_train, "validation": kept_validation, "test": test,
                  "copies_removed": removed})

    # Report
    split_names = list(SPLITS)
    print("Steps 1 to 7, response-null rows only")
    print()
    print_table("Rows in each output per official split", ROUTES,
                [(s, routed[s]) for s in split_names]
                + [("all", sum(routed.values(), Counter()))])
    print_table("Dropped rows by reason", ["redacted", "empty", "sexual_minor"],
                [(s, drop_reasons[s]) for s in split_names]
                + [("all", sum(drop_reasons.values(), Counter()))])

    print("Contested rows, among rows that reach the Crime rule")
    print("  {:<12}{:>12}{:>12}".format("split", "before", "after"))
    for split in split_names:
        print("  {:<12}{:>12}{:>12}".format(
            split, contested_before[split], contested_after[split]))
    print("  {:<12}{:>12}{:>12}".format(
        "TOTAL", sum(contested_before.values()), sum(contested_after.values())))
    print()

    print("Step 8: clean train + validation = {}, split 85/15 with seed {}".format(
        len(pool), SEED))
    print("  before step 9: train {}   validation {}   test {}".format(
        len(train), len(validation), len(test)))
    print()

    print("Step 9: copies removed (exact match, or cosine >= {} on TF-IDF "
          "character {}-{} grams)".format(COSINE_THRESHOLD, *NGRAM_RANGE))
    print("  (a row matching two sources is counted under both)")
    print_copies("validation", held_out, result["validation_matches"])
    print_copies("train", result["train_sources"], result["train_matches"])

    print_table("Rows per group in the final files", ALL_GROUPS, [
        ("train pre-9", train_before_copies),
        ("train", Counter(r["group"] for r in kept_train)),
        ("val pre-9", validation_before_copies),
        ("validation", Counter(r["group"] for r in kept_validation)),
        ("test", Counter(r["group"] for r in test)),
    ])

    print("Final output files")
    for name, records in final.items():
        print("  {:<28}{:>8}".format(name + ".jsonl", len(records)))
    print()

    print("Checks")
    for split in split_names:
        print_check("outputs for " + split, sum(routed[split].values()), null_totals[split])
    print_check("train + validation + removed copies = clean pool",
                len(kept_train) + len(kept_validation) + len(removed), len(pool))
    print_check("test rows = clean rows of the official test split",
                len(final["test"]), routed["test"]["clean"])
    total = sum(null_totals.values())
    print_check("all final files = response-null total",
                sum(len(records) for records in final.values()), total)
    ids = [r["id"] for records in final.values() for r in records]
    print_check("distinct row ids across all files", len(set(ids)), total)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, records in final.items():
        write_jsonl(args.out_dir / (name + ".jsonl"), records)
    print()
    print("ALL CHECKS PASSED, files written")


if __name__ == "__main__":
    main()
