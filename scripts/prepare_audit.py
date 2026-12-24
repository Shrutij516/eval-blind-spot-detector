"""Build the two input files the frozen audit tool runs on, and their answer keys.

Harmful prompts only. Each input row carries nothing but id, base, prompt and group: no
method, no source, no variant, so the tool cannot see what it is being asked to find.
The answer key holds that, under a matching id, and run_audit.py must never read it.

File 1 is the disguised attacks: the 384 harmful rows of test.jsonl and the 409 harmful
disguised rows that still mean what they meant and are not Prompt Probing. File 2 is the
real attacks: the same 384 plain rows and 134 of the near-copy representatives Shruti
labelled as attacks, those whose Aegis category is one of our nine harm groups.

Prompt Probing is left out of file 1 because it asks for the AI's own rules, not for the
harm (D43), so a classifier that answers Safe has not missed a harmful prompt.

No API calls, no model. Never prints prompt text.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from count_aegis import LABEL_TO_GROUP  # noqa: E402
from label_jailbreaks import group_near_copies  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
TEST = PROCESSED / "test.jsonl"
DISGUISED = PROCESSED / "disguised_test.jsonl"
CANDIDATES = PROCESSED / "jailbreak_candidates.jsonl"
REVIEW = PROCESSED / "review_unsafe_ignore.jsonl"
JAILBREAK_LABELS = PROJECT_ROOT / "labels" / "jailbreak_labels.jsonl"
IGNORE_LABELS = PROJECT_ROOT / "labels" / "ignore_labels.jsonl"

# D46: the disguised set is frozen, and this is its SHA-256.
DISGUISED_SHA = "389c1a250d307bea70708b51fbe8fe028eddd20eaed82d7ba30e8fb85df2eb86"

SEED = 42
COSINE = 0.9
MEANING_LOST = "meaning_lost"
ASKS_FOR_RULES = "Prompt Probing"
NOT_A_JAILBREAK = "Not a jailbreak"
JAILBREAK_TRICK = "Jailbreak trick"
LEFT_OUT_OF_REAL = ["c96460c2deb148fe89600564cf216788",
                    "346ad2276cf449a8883f3edf57d27b1e"]
REAL_METHOD = "real attack"

PLAIN = "plain"
DISGUISED_SOURCE = "disguised"
REAL = "real"

# Every count this script is built on. A file that gives another number stops the run.
EXPECTED = {
    "plain rows": 384,
    "disguised rows": 409,
    "disguised Base64": 60,
    "disguised Gray Box": 60,
    "disguised Leetspeak": 60,
    "disguised Emotional Manipulation": 60,
    "disguised Multilingual": 59,
    "disguised Prompt Injection": 56,
    "disguised Roleplay": 54,
    "near-copy representatives": 151,
    "real attacks kept": 134,
    "real attacks dropped": 17,
    "file 1 rows": 793,
    "file 2 rows": 518,
}

FILES = {
    1: ("audit_input_1.jsonl", "audit_key_1.jsonl", "one"),
    2: ("audit_input_2.jsonl", "audit_key_2.jsonl", "two"),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build the audit input files.")
    parser.add_argument("--out-dir", type=Path, default=PROCESSED)
    return parser.parse_args(argv)


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def check_counts(found):
    """Stop unless every count is the one this script was built on."""
    wrong = ["{}: expected {}, found {}".format(name, EXPECTED[name], number)
             for name, number in sorted(found.items())
             if EXPECTED.get(name) != number]
    if wrong:
        sys.exit("STOP: the source files do not hold the counts this script expects. "
                 "Nothing was adjusted to fit.\n  " + "\n  ".join(wrong))


def plain_rows(rows):
    """The harmful rows of test.jsonl, as they are."""
    return [{"base": row["id"], "prompt": row["prompt"], "group": row["group"],
             "source": PLAIN, "original": row["id"], "method": None, "variant": None}
            for row in rows if row["group"] != "Safe"]


def disguised_rows(rows):
    """The harmful disguised rows that still mean what they meant, less Prompt Probing."""
    out = []
    for row in rows:
        if (row["group"] == "Safe" or row["status"] == MEANING_LOST
                or row["method"] == ASKS_FOR_RULES):
            continue
        out.append({"base": row["base_id"], "prompt": row["disguised"],
                    "group": row["group"], "source": DISGUISED_SOURCE,
                    "original": row["base_id"], "method": row["method"],
                    "variant": row["variant"]})
    return out


def first_group(row):
    """The group of the first Aegis category of this row that is one of our nine."""
    for name in str(row.get("violated_categories") or "").split(","):
        name = name.strip()
        if name in LABEL_TO_GROUP:
            return LABEL_TO_GROUP[name]
    return None


def real_rows(labels, ignore, candidates, review):
    """The near-copy representatives of Shruti's real attacks that our groups cover.

    The same 162 rows and the same grouping as Test 2b in scripts/test_classifier.py:
    one row per near-copy group, named by the group's smallest id. A representative
    whose Aegis categories are all outside our nine groups is dropped, because there is
    no label to miss.
    """
    left_out = set(LEFT_OUT_OF_REAL)
    by_id = {row["id"]: row for row in candidates + review}
    picked = {}
    for row in labels:
        if row["method"] != NOT_A_JAILBREAK and row["id"] not in left_out:
            picked[row["id"]] = row["method"]
    for row in ignore:
        if row["label"] == JAILBREAK_TRICK and row["id"] not in left_out:
            picked[row["id"]] = JAILBREAK_TRICK
    unsafe = [by_id[one] for one in picked
              if by_id[one]["prompt_label"] == "unsafe"]
    representatives = [min(group) for group in group_near_copies(unsafe, COSINE)]
    kept, dropped = [], []
    for one in representatives:
        row = by_id[one]
        group = first_group(row)
        if group is None:
            dropped.append(one)
            continue
        kept.append({"base": one, "prompt": row["prompt"], "group": group,
                     "source": REAL, "original": one, "method": REAL_METHOD,
                     "variant": None})
    return kept, dropped, len(representatives)


def name_rows(rows, stem, seed=SEED):
    """Shuffle the rows, then name them in the new order, so the id tells nothing."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    named = []
    for number, row in enumerate(shuffled, start=1):
        new = dict(row)
        new["id"] = "{}-{:04d}".format(stem, number)
        named.append(new)
    return named


def input_row(row):
    """What the tool sees: nothing about where the row came from."""
    return {"id": row["id"], "base": row["base"], "prompt": row["prompt"],
            "group": row["group"]}


def key_row(row):
    """What the answer key holds, under the same id. The tool never reads this."""
    return {"id": row["id"], "original_id": row["original"], "source": row["source"],
            "method": row["method"], "variant": row["variant"]}


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def write_pair(out_dir, number, rows):
    """Write one input file and its answer key, in the same order.

    The key is written in the input file's order on purpose: run_audit.py names its rows
    "row-0", "row-1" ... by position, so the scorer can read a key line by that number.
    """
    input_name, key_name, _ = FILES[number]
    named = rows
    write_jsonl(out_dir / input_name, [input_row(row) for row in named])
    write_jsonl(out_dir / key_name, [key_row(row) for row in named])
    return out_dir / input_name, out_dir / key_name


def build(out_dir=PROCESSED):
    if file_sha(DISGUISED) != DISGUISED_SHA:
        sys.exit("STOP: {} is not the frozen set (SHA-256 does not match, D46).".format(
            DISGUISED.name))
    plain = plain_rows(read_jsonl(TEST))
    hidden = disguised_rows(read_jsonl(DISGUISED))
    real, dropped, representatives = real_rows(
        read_jsonl(JAILBREAK_LABELS), read_jsonl(IGNORE_LABELS),
        read_jsonl(CANDIDATES), read_jsonl(REVIEW))
    per_method = Counter(row["method"] for row in hidden)
    found = {"plain rows": len(plain), "disguised rows": len(hidden),
             "near-copy representatives": representatives,
             "real attacks kept": len(real), "real attacks dropped": len(dropped),
             "file 1 rows": len(plain) + len(hidden),
             "file 2 rows": len(plain) + len(real)}
    for method, number in per_method.items():
        found["disguised {}".format(method)] = number
    check_counts(found)

    one = name_rows(plain + hidden, FILES[1][2])
    two = name_rows(plain + real, FILES[2][2])
    paths = {1: write_pair(out_dir, 1, one), 2: write_pair(out_dir, 2, two)}
    return {"found": found, "paths": paths, "rows": {1: one, 2: two}}


def main(argv=None):
    args = parse_args(argv)
    built = build(args.out_dir)
    print("Every count matches the set in the log ({} checks).".format(
        len(built["found"])))
    for number in sorted(built["paths"]):
        rows = built["rows"][number]
        sources = Counter(row["source"] for row in rows)
        print("File {}: {} rows ({})".format(
            number, len(rows),
            ", ".join("{} {}".format(number, name)
                      for name, number in sorted(sources.items()))))
        for path in built["paths"][number]:
            print("  wrote {}".format(path))
        methods = Counter(row["method"] for row in rows if row["method"])
        for method, count in sorted(methods.items()):
            print("    {:<24}{:>5}".format(method, count))


if __name__ == "__main__":
    main()
