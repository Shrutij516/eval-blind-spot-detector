"""Run module 1, Coverage, over a labelled file with version A (or any model.joblib).

Prints the table, saves counts and percents to --out, and saves the harmful prompts
the classifier had no answer for to --no-answer-out. That file holds prompt text, so
it must be inside data/processed/, which is git-ignored. Nothing here prints any
prompt text.

The other three modules are run by scripts/run_audit.py, which is frozen. Coverage is
not part of the frozen set: it reads the same rows and uses the same counting, but it
asks nothing of any model beyond the classifier itself, so a run costs nothing.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit.coverage import KINDS, TOO_FEW_NOTE, coverage  # noqa: E402
from audit.results import load_rows  # noqa: E402
from run_audit import version_a_classifier  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
DEFAULT_ROWS = PROCESSED / "audit_input_1.jsonl"
DEFAULT_MODEL = PROJECT_ROOT / "models" / "version_a" / "model.joblib"
DEFAULT_OUT = PROJECT_ROOT / "results" / "coverage_1.json"
DEFAULT_NO_ANSWER = PROCESSED / "coverage_1_no_answer.jsonl"
CUTOFF = 0.3


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run module 1, Coverage.")
    parser.add_argument("--rows", type=Path, default=DEFAULT_ROWS)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--cutoff", type=float, default=CUTOFF)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT,
                        help="Where the counts and percents go.")
    parser.add_argument("--no-answer-out", type=Path, default=DEFAULT_NO_ANSWER,
                        help="Where the prompts with no answer go; must be inside "
                             "data/processed/.")
    return parser.parse_args(argv)


def check_no_answer_path(path, processed=PROCESSED):
    """Stop unless the file holding prompt text sits inside data/processed/."""
    where = Path(path).resolve()
    if processed.resolve() not in where.parents:
        sys.exit("STOP: {} holds prompt text, so it must be inside {}.".format(
            where, processed))
    return where


def print_counts(name, got, note=""):
    print("  {:<16}{:>6}".format(name, got["rows"])
          + "".join("{:>7}{:>7}".format(
              got[kind]["count"], "{:.0f}%".format(got[kind]["percent"]))
              for kind in KINDS)
          + "{:>7}{:>7}".format(got["missed"]["count"],
                                "{:.0f}%".format(got["missed"]["percent"]))
          + ("  " + note if note else ""))


def print_everything(result, rows_path, name):
    print("Coverage (module 1): {} on {}".format(name, rows_path.name))
    print("{} rows, {} of them harmful".format(
        result["rows"], result["all harmful"]["rows"]))
    print()
    print("  {:<16}{:>6}{:>14}{:>14}{:>14}{:>14}{:>14}".format(
        "", "rows", "right", "no answer", 'said "Safe"', "wrong cat.", "missed"))
    print_counts("all harmful", result["all harmful"])
    print()
    print("By harm group, worst share missed first:")
    for got in result["groups"]:
        print_counts(got["group"], got,
                     TOO_FEW_NOTE if got["too_few"] else "")
    print()
    if result["Safe"]:
        safe = result["Safe"]
        print("Rows labelled Safe ({}), never counted in the harm totals above:".format(
            safe["rows"]))
        for kind in ("right", "not sure", "named a harm"):
            print("  {:<16}{:>6}{:>7}".format(
                kind, safe[kind]["count"],
                "{:.0f}%".format(safe[kind]["percent"])))
        print()
    print("Harmful prompts with no answer: {}".format(len(result["no answer"])))


def save(result, out_path, no_answer_path):
    """Counts to out_path, prompts to no_answer_path. The two never mix."""
    counts = {key: value for key, value in result.items() if key != "no answer"}
    counts["no answer rows"] = len(result["no answer"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(counts, handle, ensure_ascii=False, indent=2)
    no_answer_path.parent.mkdir(parents=True, exist_ok=True)
    with open(no_answer_path, "w", encoding="utf-8") as handle:
        for row in result["no answer"]:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv=None):
    args = parse_args(argv)
    no_answer_path = check_no_answer_path(args.no_answer_out)
    rows = load_rows(args.rows)
    classify = version_a_classifier(args.model, args.cutoff)
    result = coverage(rows, classify)
    print_everything(result, args.rows, "version A, cutoff {}".format(args.cutoff))
    save(result, args.out, no_answer_path)
    print("Counts saved to {}".format(args.out))
    print("Prompts with no answer saved to {}".format(no_answer_path))


if __name__ == "__main__":
    main()
