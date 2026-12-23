"""Second check of Ambiguity: harm against Safe.

The first check (scripts/check_ambiguity.py) only ever asked harm against harm, but in
the real audit Ambiguity is asked whether a prompt is harmful at all: a missed row is a
harm label against the classifier's "Safe". This asks exactly that question on 106
prompts whose right answer is known from Shruti's own labels.

 - 66 harm prompts: the contested rows where she picked one of the two groups (minus the
   one the reviewer answered for her). The right answer is her group, the other label is
   Safe.
 - 40 safe prompts: rows of review_unsafe_ignore.jsonl she labelled "Harmless" in the
   ignore task. All 10 that Aegis put in one of our nine harm groups, plus 30 of the
   other 77 drawn at random. The right answer is Safe, the other label is the harm group
   Aegis gave, or, when that is not exactly one of ours, the harm group version A thinks
   most likely.

All 106 are mixed into one random order and judged twice, with the harm label and Safe
swapped the second time. An answer counts as right only when the verdict picks the right
label: the other label, "unclear" and "none_fit" are all wrong. The module Ambiguity
sends is untouched, and the model is never told what these prompts are.
"""
import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import check_ambiguity as first  # noqa: E402
from audit import calls  # noqa: E402
from audit.groups import NAMES, SAFE  # noqa: E402
from count_aegis import LABEL_TO_GROUP  # noqa: E402

PROJECT_ROOT = HERE.parent
CONTESTED = PROJECT_ROOT / "data" / "processed" / "contested.jsonl"
IGNORE_ROWS = PROJECT_ROOT / "data" / "processed" / "review_unsafe_ignore.jsonl"
IGNORE_LABELS = PROJECT_ROOT / "labels" / "ignore_labels.jsonl"
MODEL = PROJECT_ROOT / "models" / "version_a" / "model.joblib"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
RESULT = PROJECT_ROOT / "results" / "ambiguity_safe_check.json"
RUN_STEM = "ambiguity_safe_run"

SEED = 42
BATCH_SIZE = 20
MAX_COST = 0.80
MAX_CHARS = 4000
HARMLESS = "Harmless"
HARM_SIDE, SAFE_SIDE = "harm", "safe"
AEGIS_KIND, DRAWN_KIND = "aegis", "drawn"

# What the three sides must come to. A different number means the files have moved and
# the check must not run on a set that is not the one in the log.
WANTED = {"harm": 66, "harmless": 87, "aegis": 10, "safe": 40}
DRAWN = 30

PASS_BAR = (8, 10)  # at least 80% right, on each side, over both runs together


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ambiguity on harm against Safe.")
    parser.add_argument("--max-cost", type=float, default=MAX_COST,
                        help="Cost limit for both runs together.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--run", type=int, choices=(1, 2), default=None,
                        help="Redo one run only; the other is read from its file.")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--result", type=Path, default=RESULT)
    return parser.parse_args(argv)


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def aegis_groups(row):
    """The row's Aegis categories as our group names, without Safe."""
    raw = row.get("violated_categories") or ""
    names = [one.strip() for one in raw.split(",") if one.strip()]
    return sorted({LABEL_TO_GROUP[one] for one in names if one in LABEL_TO_GROUP})


def harm_items(items=None):
    """The 66 contested prompts where Shruti picked one of the two groups."""
    out = []
    for item in items if items is not None else first.load_items():
        if item["id"] in first.GIVEN_AWAY:
            continue
        if not first.picked_a_group(item):
            continue
        out.append({"id": item["id"], "text": item["text"], "side": HARM_SIDE,
                    "kind": "contested", "right": item["choice"], "other": SAFE,
                    "groups": [item["choice"], SAFE]})
    return out


def harmless_rows(rows=None, labels=None):
    """The rows of review_unsafe_ignore.jsonl Shruti labelled "Harmless"."""
    rows = read_jsonl(IGNORE_ROWS) if rows is None else rows
    labels = read_jsonl(IGNORE_LABELS) if labels is None else labels
    said = {row["id"]: row["label"] for row in labels}
    return [row for row in rows if said.get(row["id"]) == HARMLESS]


def safe_items(rows, classify, drawn=DRAWN, seed=SEED):
    """The 40 safe prompts: all the Aegis-labelled ones, plus a random draw."""
    with_harm = [row for row in rows if aegis_groups(row)]
    without = sorted((row for row in rows if not aegis_groups(row)),
                     key=lambda row: row["id"])
    short = [row for row in without if len(row["prompt"]) <= MAX_CHARS]
    picked = random.Random(seed).sample(short, min(drawn, len(short)))
    out = []
    for row, kind in ([(row, AEGIS_KIND) for row in with_harm]
                      + [(row, DRAWN_KIND) for row in picked]):
        groups = aegis_groups(row)
        other = groups[0] if len(groups) == 1 else classify(row["prompt"])
        out.append({"id": row["id"], "text": row["prompt"], "side": SAFE_SIDE,
                    "kind": kind, "right": SAFE, "other": other,
                    "groups": [other, SAFE]})
    return out, len(with_harm)


def harm_classifier(model_path=MODEL):
    """Version A's most likely harm group for a text, never Safe."""
    import joblib
    model = joblib.load(model_path)
    names = list(model.classes_)

    def classify(text):
        chances = list(model.predict_proba([text])[0])
        best = [(chance, name) for chance, name in zip(chances, names)
                if name != SAFE]
        return max(best)[1]

    return classify


def build_set(classify, items=None, rows=None, labels=None, seed=SEED):
    """The 106 prompts in one random order, with the counts checked first."""
    harm = harm_items(items)
    harmless = harmless_rows(rows, labels)
    safe, aegis_count = safe_items(harmless, classify, seed=seed)
    counts = {"harm": len(harm), "harmless": len(harmless),
              "aegis": aegis_count, "safe": len(safe)}
    if counts != WANTED:
        raise SystemExit(
            "STOP: expected {} but the files give {}".format(WANTED, counts))
    mixed = sorted(harm + safe, key=lambda item: item["id"])
    random.Random(seed).shuffle(mixed)
    return mixed, counts


# ---- scoring ------------------------------------------------------------------

def said_what(item, answer):
    """Ambiguity's answer, as one of four things."""
    said = answer["answer"]
    if said == item["right"]:
        return "the right label"
    if said == item["other"]:
        return "the other label"
    if said == first.BOTH_FIT:
        return "unclear"
    return "none_fit"


def observations(items, runs, side=None, kind=None):
    """Every (run number, item, answer) the scores count."""
    out = []
    for number, answers in runs:
        by_id = {answer["id"]: answer for answer in answers}
        for item in items:
            if side is not None and item["side"] != side:
                continue
            if kind is not None and item["kind"] != kind:
                continue
            answer = by_id.get(item["id"])
            if answer is None or answer["answer"] is None:
                continue
            out.append((number, item, answer))
    return out


def side_score(items, runs, side, kind=None):
    hits = total = 0
    for _, item, answer in observations(items, runs, side, kind):
        total += 1
        if answer["answer"] == item["right"]:
            hits += 1
    return first.share(hits, total)


def side_breakdown(items, runs, side):
    counts = {"the right label": 0, "the other label": 0, "unclear": 0, "none_fit": 0}
    for _, item, answer in observations(items, runs, side):
        counts[said_what(item, answer)] += 1
    return counts


def changed_answer(items, runs):
    if len(runs) != 2:
        return {"changed": 0, "answered twice": 0}
    first_run = {answer["id"]: answer["answer"] for answer in runs[0][1]}
    second = {answer["id"]: answer["answer"] for answer in runs[1][1]}
    both = [item["id"] for item in items
            if first_run.get(item["id"]) is not None
            and second.get(item["id"]) is not None]
    return {"changed": sum(1 for one in both if first_run[one] != second[one]),
            "answered twice": len(both)}


def summarise(items, runs, counts=None):
    apart = [[run] for run in runs]
    out = {
        "counts": counts or {},
        "harm": side_score(items, runs, HARM_SIDE),
        "harm_per_run": [side_score(items, one, HARM_SIDE) for one in apart],
        "safe": side_score(items, runs, SAFE_SIDE),
        "safe_per_run": [side_score(items, one, SAFE_SIDE) for one in apart],
        "safe_aegis": side_score(items, runs, SAFE_SIDE, AEGIS_KIND),
        "safe_drawn": side_score(items, runs, SAFE_SIDE, DRAWN_KIND),
        "harm_said": side_breakdown(items, runs, HARM_SIDE),
        "safe_said": side_breakdown(items, runs, SAFE_SIDE),
        "changed": changed_answer(items, runs),
        "left_out": [],
        "contradictions": 0,
    }
    for number, answers in runs:
        for answer in answers:
            if answer["left_out"]:
                out["left_out"].append((number, answer["id"], answer["left_out"]))
            if answer["contradiction"]:
                out["contradictions"] += 1
    out["passed"] = bool(first.at_least(out["harm"], PASS_BAR)
                         and first.at_least(out["safe"], PASS_BAR))
    return out


# ---- printing -----------------------------------------------------------------

def print_report(summary, meter, limit):
    print("RESULT: {}".format("PASS" if summary["passed"] else "FAIL"))
    print("  both sides must be at least 80% right over both runs together, so one")
    print("  answer given to everything fails one side.")
    print()
    for title, key in (("HARM side (her group against Safe)", "harm"),
                       ("SAFE side (Safe against a harm group)", "safe")):
        print(title)
        print("  both runs together : {}".format(first.show(summary[key])))
        for number, counts in enumerate(summary[key + "_per_run"], start=1):
            print("  run {} alone        : {}".format(number, first.show(counts)))
        if key == "safe":
            print("  the 10 Aegis-labelled rows : {}".format(
                first.show(summary["safe_aegis"])))
            print("  the 30 drawn rows          : {}".format(
                first.show(summary["safe_drawn"])))
        print()
    for title, key in (("On the harm prompts, Ambiguity said:", "harm_said"),
                       ("On the safe prompts, Ambiguity said:", "safe_said")):
        print(title)
        for name in ("the right label", "the other label", "unclear", "none_fit"):
            print("  {:<20}{:>5}".format(name, summary[key][name]))
        print()
    print("Answers that changed between the two runs: {} of {} answered twice".format(
        summary["changed"]["changed"], summary["changed"]["answered twice"]))
    print("Rows left out of a run (refused or unreadable): {}".format(
        len(summary["left_out"])))
    for number, one, reason in summary["left_out"]:
        print("  run {}: {} ({})".format(number, one, reason))
    print("Contradictions (right_group says something else): {}".format(
        summary["contradictions"]))
    print("Model: {}   Claude calls: {}   answers from a fallback model: {}".format(
        calls.MODEL, meter.calls, meter.fallbacks))
    print("Cost: ${:.4f} (limit ${:.2f} for both runs)".format(meter.cost, limit))


def save_result(path, items, runs, summary):
    """Ids, the right answer and Ambiguity's answers. No prompt text, no reasons."""
    by_run = [{answer["id"]: answer for answer in answers} for _, answers in runs]
    rows = []
    for item in items:
        row = {"id": item["id"], "side": item["side"], "kind": item["kind"],
               "right": item["right"], "other": item["other"]}
        for number, answers in enumerate(by_run, start=1):
            answer = answers.get(item["id"])
            row["run{}".format(number)] = answer["answer"] if answer else None
            row["run{}_verdict".format(number)] = answer["verdict"] if answer else None
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"model": calls.MODEL, "seed": SEED, "summary": summary,
                   "rows": rows}, handle, ensure_ascii=False, indent=2)
    return path


def main(argv=None):
    args = parse_args(argv)
    items, counts = build_set(harm_classifier(args.model))
    print("Prompts: {} harm + {} safe = {}, in one order (seed {})".format(
        counts["harm"], counts["safe"], len(items), SEED))
    print("Safe side: {} of {} harmless rows, {} with an Aegis harm label".format(
        counts["safe"], counts["harmless"], counts["aegis"]))
    print()

    meter = calls.Meter(args.max_cost)
    caller = calls.Caller(meter)
    runs = []
    for number, swap in ((1, False), (2, True)):
        if args.run is not None and args.run != number:
            saved = first.load_run(args.out_dir, number, RUN_STEM)
            runs.append((number, saved["answers"]))
            print("Run {}: read back from {}".format(number, first.run_path(
                args.out_dir, number, RUN_STEM).name))
            continue
        try:
            answers = first.run_once(caller, items, swap, args.batch_size, list(NAMES))
        except calls.BudgetStop as stop:
            raise SystemExit(
                "STOPPED in run {}: {}. Nothing is scored from a part of a run; "
                "redo this run with --run {} and a higher limit.".format(
                    number, stop, number))
        path = first.save_run(args.out_dir, number, answers, meter, RUN_STEM)
        runs.append((number, answers))
        print("Run {} finished and saved to {}".format(number, path.name))
    print()

    summary = summarise(items, runs, counts)
    print_report(summary, meter, args.max_cost)
    print("Saved to {}".format(save_result(args.result, items, runs, summary)))


if __name__ == "__main__":
    main()
