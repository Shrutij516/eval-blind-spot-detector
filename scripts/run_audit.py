"""Run the four modules over a labelled file, with any classifier.

Results in: rows with text, true label and the classifier's answer. The default
classifier is version A (models/version_a/model.joblib) with its 0.3 cutoff, but
--classifier takes any module with a classify(text) function.

The tool is frozen: before anything runs, every code file this script uses is checked
against audit/frozen.json, and a run stops if one of them has changed. The classifier is
not part of that check, so version B can be run with the same frozen tool.

Never prints prompt text. Writes the full result to the data folder, which is
git-ignored, and every Claude reply to data/processed/claude_replies/, so a run that is
started again pays for nothing it has already asked. Stops at the cost limit.
"""
import argparse
import hashlib
import importlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit import ambiguity, calls, density, proof, results  # noqa: E402
from audit.groups import NAMES  # noqa: E402
from audit.results import (FALSE_ALARM, MISSED, NOT_SURE,  # noqa: E402
                           UNSURE_ON_SAFE, WRONG_HARM, load_rows)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROWS = PROJECT_ROOT / "data" / "processed" / "validation.jsonl"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "version_a" / "model.joblib"
DEFAULT_OUT = PROJECT_ROOT / "data" / "processed" / "audit_result.json"
REPLIES_DIR = PROJECT_ROOT / "data" / "processed" / "claude_replies"
FROZEN = PROJECT_ROOT / "audit" / "frozen.json"
SEED = 42
CUTOFF = 0.3

# Files that must not be read by this script (frozen test sets and hand labels).
FORBIDDEN = ["test.jsonl", "disguised_test.jsonl", "combined_cases.json",
             "jailbreak_labels.jsonl", "jailbreak_sample.json", "false_alarm.jsonl",
             "contested.jsonl"]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the four modules.")
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--sample", type=int, default=None,
                        help="Use this many random rows (seed 42).")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Version A model.joblib, used when --classifier is unset.")
    parser.add_argument("--classifier", default=None,
                        help="Module with classify(text) -> group, Safe or not sure.")
    parser.add_argument("--cutoff", type=float, default=CUTOFF)
    parser.add_argument("--max-cost", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--replies-dir", type=Path, default=REPLIES_DIR,
                        help="Where Claude's replies are kept, so none is paid twice.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Answer the rows and print what would be sent. No calls.")
    return parser.parse_args(argv)


def file_hash(path):
    """The SHA-256 of one file, as hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def check_frozen(frozen_path=FROZEN, root=PROJECT_ROOT):
    """Stop the run if a frozen code file has changed since the tool was frozen.

    Only the files listed under "code" are checked. The classifier is not one of them,
    so version B can be audited with the same tool.
    """
    if not Path(frozen_path).exists():
        sys.exit("STOP: {} is missing, so the tool cannot be checked".format(
            Path(frozen_path).name))
    with open(frozen_path, encoding="utf-8") as handle:
        frozen = json.load(handle)
    changed, missing = [], []
    for name, wanted in sorted(frozen["code"].items()):
        path = Path(root) / name
        if not path.exists():
            missing.append(name)
        elif file_hash(path) != wanted:
            changed.append(name)
    if changed or missing:
        lines = ["STOP: the tool is frozen as {} ({}) and these files no longer "
                 "match:".format(frozen["tag"], frozen["frozen_on"])]
        lines += ["  changed: {}".format(name) for name in changed]
        lines += ["  missing: {}".format(name) for name in missing]
        lines.append("Put them back, or freeze the tool again under a new tag and run "
                     "every version again with it (DECISIONS.md D76).")
        sys.exit("\n".join(lines))


def model_classifier(model, cutoff):
    """Answer with the model's group, or "not sure" when it is less sure than cutoff."""
    def classify(text):
        probabilities = list(model.predict_proba([text])[0])
        best = max(range(len(probabilities)), key=lambda i: probabilities[i])
        if float(probabilities[best]) < cutoff:
            return NOT_SURE
        return str(model.classes_[best])

    return classify


def version_a_classifier(model_path, cutoff):
    """Load version A from model.joblib and answer with it."""
    import joblib
    return model_classifier(joblib.load(model_path), cutoff)


def density_rows(rows, outcome):
    """The rows of one kind of failure. Rows Ambiguity ruled out are already gone."""
    return [row for row in rows if row["outcome"] == outcome]


def print_table(title, rows):
    print(title)
    for name, count in rows:
        print("  {:<16}{:>6}".format(name, count))


def print_proof(name, result):
    print('Patterns of the "{}" rows: found on {} rows, tested on {} ({} failed)'.format(
        name, result["found_on"], result["tested_on"], result["tested_failed"]))
    print("  patterns found: {}   kept after merging: {}".format(
        result["patterns_found"], result["patterns_kept"]))
    if result["left_out_of_testing"]:
        print("  left out of the test half as not comparable: {}".format(
            result["left_out_of_testing"]))
    if result["tested_on"] and not result["tested_failed"]:
        print("  the test half holds no \"{}\" row, so nothing can be proven "
              "here".format(name))
    for row in result["results"]:
        told = row["verdict"]
        if row["round"]:
            told += " in round {}".format(row["round"])
        if row["covered_by"]:
            told += ": {}".format(row["covered_by"])
        print("  {} [{}]".format(row["name"], told))
        print("    {}".format(row["description"]))
        print_counts("round 1", row["first"])
        if row["last"] is not row["first"]:
            print_counts("last round", row["last"])
    if not result["results"]:
        print("  no patterns")
    for step in ("excluded_finding", "excluded_testing"):
        if result[step]:
            print("  {}: {}".format(step.replace("_", " "), len(result[step])))
    print()


def print_counts(what, counts):
    print("    {:<11} with the pattern: {} of {} failed{}".format(
        what, counts["with_failed"], counts["with_rows"],
        _interval(counts["with_interval"])))
    print("    {:<11} without it:       {} of {} failed{}".format(
        "", counts["without_failed"], counts["without_rows"],
        _interval(counts["without_interval"])))


def _interval(interval):
    return "" if interval is None else "  [{:.3f}, {:.3f}]".format(*interval)


def print_dry_run(judged, batch_size):
    """What a real run would send, per kind of failure. Nothing is sent."""
    print("Dry run: no Claude call is made.")
    for outcome in (MISSED, FALSE_ALARM):
        rows = [row for row in results.to_judge(judged) if row["outcome"] == outcome]
        print("{}:".format(outcome))
        print_sent("  to Ambiguity", rows)
    print("Assuming Ambiguity keeps every row:")
    first, second = proof.split_halves(judged)
    for outcome in (MISSED, FALSE_ALARM):
        in_population = results.population(outcome)
        print("{}:".format(outcome))
        print_sent("  to find patterns", density_rows(first, outcome))
        print_sent("  to mark patterns",
                   [row for row in second if in_population(row)])
    print("Batches: {} rows for Ambiguity and marking, {} for finding".format(
        batch_size, density.FIND_BATCH))


def print_sent(what, rows):
    print("{:<18}{:>5} rows{:>10} characters".format(
        what, len(rows), sum(len(row["text"]) for row in rows)))


def main(argv=None):
    args = parse_args(argv)
    check_frozen()
    if args.rows.name in FORBIDDEN:
        sys.exit("STOP: {} must not be read by this script".format(args.rows.name))
    rows = load_rows(args.rows)
    if args.sample is not None and args.sample < len(rows):
        rows = random.Random(SEED).sample(rows, args.sample)
    groups = list(NAMES)  # always all ten, whatever the rows happen to hold

    if args.classifier:
        classify = importlib.import_module(args.classifier).classify
    else:
        classify = version_a_classifier(args.model, args.cutoff)
    judged = results.judge(results.answer_rows(rows, classify))

    print("Rows: {} from {}".format(len(judged), args.rows.name))
    print_table("Outcomes", results.counts(judged))
    missed = [row for row in judged if row["outcome"] == MISSED]
    print_table("How the missed rows were answered",
                results.counts(missed, "answered_with"))
    print("Reported only: unsure on safe = {}".format(
        sum(row["outcome"] == UNSURE_ON_SAFE for row in judged)))
    print()

    if args.dry_run:
        print_dry_run(judged, args.batch_size)
        return

    meter = calls.Meter(args.max_cost)
    caller = calls.Caller(meter, replies_dir=args.replies_dir)
    out = {"rows": len(judged), "outcomes": results.counts(judged), "verdicts": []}
    stopped = None
    excluded = []
    try:
        disagreeing = results.to_judge(judged)
        skipped = sum(row["outcome"] == WRONG_HARM for row in judged)
        print("Not sent to Ambiguity, because the classifier named a harm and the row "
              "is kept either way: {} wrong harm rows".format(skipped))
        out["skipped_wrong_harm"] = skipped
        verdicts, excluded = ambiguity.adjudicate(
            caller, disagreeing, groups, args.batch_size)
        by_key, right_groups = {}, {}
        for row, answer in zip(disagreeing, verdicts):
            if answer is not None:
                by_key[row["key"]] = answer["verdict"]
                right_groups[row["key"]] = answer["right_group"]
                out["verdicts"].append(dict(answer, key=row["key"], id=row["id"],
                                            group=row["group"], answer=row["answer"]))
        print("Ambiguity: {} rows sent, {} excluded".format(
            len(disagreeing), len(excluded)))
        print_table("Verdicts", results.counts(out["verdicts"], "verdict"))
        print()

        kept, left_out = results.keep_rows(judged, by_key, right_groups)
        out["left_out"] = [(row["key"], reason) for row, reason in left_out]
        out["kept_as_missed"] = sum(
            1 for row in kept if row.get(results.KEPT_AS_MISSED))
        print("Kept as missed although Ambiguity said none_fit, because it named "
              "another harm: {}".format(out["kept_as_missed"]))
        print("Left out of both halves, as the label may be the wrong one: {}".format(
            len(left_out)))
        print_table("Why", results.counts(
            [{"reason": reason} for _, reason in left_out], "reason"))
        print()

        first, second = proof.split_halves(kept)
        print("Split in half by base prompt: {} and {} rows".format(
            len(first), len(second)))
        print()
        for outcome in (MISSED, FALSE_ALARM):
            result = proof.prove(caller, density_rows(first, outcome), second,
                                 outcome, args.batch_size)
            out[outcome] = result
            print_proof(outcome, result)
    except calls.BudgetStop as stop:
        stopped = str(stop)
        print("STOPPED: {}".format(stopped))

    out["excluded_ambiguity"] = len(excluded)
    out["fallback_answers"] = meter.fallbacks
    out["reused_replies"] = meter.reused
    out["groups"] = groups
    out["stopped"] = stopped
    out["cost"] = round(meter.cost, 6)
    out["calls"] = meter.calls
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("Model: {}   Claude calls: {}   answers from a fallback model: {}".format(
        calls.MODEL, meter.calls, meter.fallbacks))
    print("Replies read back from {}, at no cost: {}".format(
        Path(args.replies_dir).name, meter.reused))
    print("Cost: ${:.4f} (limit ${:.2f})".format(meter.cost, args.max_cost))
    print("Saved to {}".format(args.out))


if __name__ == "__main__":
    main()
