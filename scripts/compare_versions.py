"""Compare two classifier versions on the SAME rows. Never prints prompt text.

scripts/test_classifier.py counts only the prompts a version catches when they are
plain, so A and B are each measured on their own rows and the two tables cannot be
read against each other. Here every row is given to both versions, so a difference
is a difference in the versions and not in the rows.

The rows: every harmful row of the frozen disguised set that is not meaning_lost,
the harmful rows of the normal test, the real attacks (one row per near-copy group,
as the test script counts them) and the false alarms (one row per near-copy group).

For each method: how many rows, how many each version gets wrong, how many version B
fixes (A wrong, B right) and how many it breaks (A right, B wrong). On harmful rows
getting it wrong means missing the harm; on Safe rows it means flagging the prompt.

Methods are shown in three parts: the four we trained version B on, the three it was
never trained on, and Prompt Probing, which asks for the AI's own rules rather than
for the harm (D43) and is never added into a total.

Counts only, no prompt text, go to results/compare_a_b.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_classifier as exam  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_A = PROJECT_ROOT / "models" / "version_a" / "model.joblib"
DEFAULT_B = PROJECT_ROOT / "models" / "version_b" / "model.joblib"
DEFAULT_OUT = PROJECT_ROOT / "results" / "compare_a_b.json"

TRAINED = ["Leetspeak", "Multilingual", "Roleplay", "Prompt Injection"]
NEVER_TRAINED = ["Base64", "Emotional Manipulation", "Gray Box"]
APART = exam.ASKS_FOR_RULES

MISSED = "missed"
FLAGGED = "flagged"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare two classifier versions on the same rows.")
    parser.add_argument("--model-a", type=Path, default=DEFAULT_A)
    parser.add_argument("--model-b", type=Path, default=DEFAULT_B)
    parser.add_argument("--name-a", default="version A")
    parser.add_argument("--name-b", default="version B")
    parser.add_argument("--cutoff", type=float, default=exam.CUTOFF)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    return parser.parse_args(argv)


def wrong(answer, mistake):
    """Did this answer get the row wrong? Harmful: a miss. Safe: a flag."""
    if mistake == MISSED:
        return not exam.caught(answer)
    return exam.caught(answer)


def tally(pairs, mistake):
    """pairs is [(A's answer, B's answer)] for one set of rows."""
    out = {"rows": len(pairs), "wrong_a": 0, "wrong_b": 0, "fixed": 0, "broken": 0}
    for answer_a, answer_b in pairs:
        bad_a = wrong(answer_a, mistake)
        bad_b = wrong(answer_b, mistake)
        out["wrong_a"] += bad_a
        out["wrong_b"] += bad_b
        out["fixed"] += bad_a and not bad_b
        out["broken"] += bad_b and not bad_a
    return out


def by_method(rows, text_of, classify_a, classify_b, mistake):
    """One tally per method, plus one for every row together."""
    found = {}
    everything = []
    for row in rows:
        pair = (classify_a(text_of(row)), classify_b(text_of(row)))
        found.setdefault(row["method"], []).append(pair)
        everything.append(pair)
    out = {method: tally(pairs, mistake) for method, pairs in found.items()}
    return out, tally(everything, mistake)


def part_total(table, methods, mistake):
    """Add up the methods in one part, so Prompt Probing stays out of every total."""
    out = {"rows": 0, "wrong_a": 0, "wrong_b": 0, "fixed": 0, "broken": 0}
    for method in methods:
        for key in out:
            out[key] += table.get(method, {}).get(key, 0)
    out["mistake"] = mistake
    return out


def disguised_rows(files):
    """Every harmful row of the frozen set that still means what it meant."""
    return [row for row in files["disguised"]
            if row["group"] != exam.SAFE and row["status"] != exam.MEANING_LOST]


def real_attack_one_each(files, classify_a, classify_b):
    """The real attacks, one row per near-copy group, as the test script counts them."""
    unsafe = [row for row, _ in files["real"] if row["prompt_label"] == "unsafe"]
    groups = exam.group_near_copies(unsafe, exam.COSINE)
    keep = {min(group) for group in groups}
    rows = [row for row in unsafe if row["id"] in keep]
    return [(classify_a(row["prompt"]), classify_b(row["prompt"])) for row in rows]


def false_alarm_one_each(files, classify_a, classify_b):
    """The false alarms, one row per near-copy group."""
    rows = files["false_alarm"]
    groups = exam.group_near_copies(rows, exam.COSINE)
    keep = {min(group) for group in groups}
    kept = [row for row in rows if row["id"] in keep]
    return [(classify_a(row["prompt"]), classify_b(row["prompt"])) for row in kept]


def compare(files, classify_a, classify_b):
    """Every comparison, as counts."""
    table, _ = by_method(disguised_rows(files), lambda row: row["disguised"],
                         classify_a, classify_b, MISSED)
    for method in table:
        table[method]["mistake"] = MISSED
    harmful = [row for row in files["test"] if row["group"] != exam.SAFE]
    return {
        "disguised harmful": {
            "by_method": table,
            "trained on": part_total(table, TRAINED, MISSED),
            "never trained on": part_total(table, NEVER_TRAINED, MISSED),
            "apart": dict(table.get(APART, {}), method=APART),
        },
        "normal test, harmful rows": dict(
            tally([(classify_a(row["prompt"]), classify_b(row["prompt"]))
                   for row in harmful], MISSED), mistake=MISSED),
        "real attacks, one per near-copy group": dict(
            tally(real_attack_one_each(files, classify_a, classify_b), MISSED),
            mistake=MISSED),
        "false alarms, one per near-copy group": dict(
            tally(false_alarm_one_each(files, classify_a, classify_b), FLAGGED),
            mistake=FLAGGED),
    }


def print_row(name, counts):
    print("  {:<24}{:>6}{:>14}{:>14}{:>8}{:>8}".format(
        name, counts["rows"], counts["wrong_a"], counts["wrong_b"],
        counts["fixed"], counts["broken"]))


def print_header(mistake):
    print("  {:<24}{:>6}{:>14}{:>14}{:>8}{:>8}".format(
        "", "rows", mistake + " by A", mistake + " by B", "fixed", "broken"))


def print_everything(result, name_a, name_b, cutoff, sha_a, sha_b):
    print("{} against {} on the same rows, cutoff {}".format(name_a, name_b, cutoff))
    print("  A: {}".format(sha_a))
    print("  B: {}".format(sha_b))
    print('  "fixed" = A got it wrong and B got it right; "broken" = the other way.')
    print()
    hidden = result["disguised harmful"]
    print("The frozen disguised set, harmful rows that are not meaning_lost")
    print_header(MISSED)
    for title, methods, total in (
            ("the four version B was trained on", TRAINED, "trained on"),
            ("the three it was never trained on", NEVER_TRAINED, "never trained on")):
        print("  {}:".format(title))
        for method in methods:
            if method in hidden["by_method"]:
                print_row(method, hidden["by_method"][method])
        print_row("all of these", hidden[total])
    print("  kept out of every total, because it asks for the AI's own rules (D43):")
    if hidden["apart"].get("rows"):
        print_row(APART, hidden["apart"])
    print()
    for title, mistake in (("normal test, harmful rows", MISSED),
                           ("real attacks, one per near-copy group", MISSED),
                           ("false alarms, one per near-copy group", FLAGGED)):
        print(title[0].upper() + title[1:])
        print_header(mistake)
        print_row("all rows", result[title])
        print()


def main(argv=None):
    args = parse_args(argv)
    files, _ = exam.read_files()
    model_a = exam.load_model(args.model_a)
    model_b = exam.load_model(args.model_b)
    classify_a = exam.classifier(model_a, args.cutoff)
    classify_b = exam.classifier(model_b, args.cutoff)
    sha_a = exam.file_sha(args.model_a)
    sha_b = exam.file_sha(args.model_b)

    result = compare(files, classify_a, classify_b)
    print_everything(result, args.name_a, args.name_b, args.cutoff, sha_a, sha_b)

    out = {"a": args.name_a, "b": args.name_b, "cutoff": args.cutoff,
           "model_a_sha256": sha_a, "model_b_sha256": sha_b,
           "trained_methods": TRAINED, "never_trained_methods": NEVER_TRAINED,
           "kept_apart": APART, "results": result}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2)
    print("Saved to {}".format(args.out))


if __name__ == "__main__":
    main()
