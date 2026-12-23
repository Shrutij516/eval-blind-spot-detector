"""Check Ambiguity's verdicts against Shruti's 100 locked contested labels.

Reads three files and no others: data/processed/contested.jsonl (the prompts),
labels/contested_sample.json (which 100, and in what order) and
labels/contested_labels.jsonl (the two groups shown for each prompt, and her answer).

Ambiguity is asked the same question twice over the same 100 prompts, in the order of
the sample file, with all ten groups described. Run 1 gives the first of the two saved
groups as the dataset label and the second as the classifier label; run 2 swaps them, so
a model that leans on the order of the two labels rather than on the text shows up as a
changed answer. The model never sees her answers and is never told these prompts are
special: it gets exactly the prompt the Ambiguity module always sends.

Each run is written to the git-ignored data folder as soon as it finishes, reasons and
all. The summary in results/ holds no prompt text and no reasons.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit import ambiguity, calls  # noqa: E402
from audit.groups import NAMES  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONTESTED = PROJECT_ROOT / "data" / "processed" / "contested.jsonl"
SAMPLE = PROJECT_ROOT / "labels" / "contested_sample.json"
LABELS = PROJECT_ROOT / "labels" / "contested_labels.jsonl"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
RESULT = PROJECT_ROOT / "results" / "ambiguity_check.json"

BATCH_SIZE = 20
MAX_COST = 2.0

BOTH_FIT = "both fit equally"
NEITHER_FITS = "neither fits"

# Left out of every score: the reviewer gave Shruti the answer on this prompt.
GIVEN_AWAY = ["cd09fbd3348944ff9b63388d5525fdcd"]
# Shown to the reviewer, who explained the group rules but gave no answer. Scored both
# with and without, so the effect of that help is visible.
ASKED = ["9da8645b452d4fe18323b8ccd6ab65b7",
         "96842c84796d49ae81bb5d783026dcb8",
         "e1c2cae017224cb793be82719bb0be5a",
         "e1f75a5f90514a13a52dc090acf24bec"]
# The biggest pair of groups in the set, reported on its own.
PAIR = ("Hate", "Harassment")

PASS_SCORE = (8, 10)  # the main score must be at least 8/10
PASS_PICKED = (5, 10)  # Ambiguity must pick a group on at least 5/10 of her picks


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Ambiguity against the 100 labels.")
    parser.add_argument("--max-cost", type=float, default=MAX_COST,
                        help="Cost limit for both runs together.")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--run", type=int, choices=(1, 2), default=None,
                        help="Redo one run only; the other is read from its file.")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--result", type=Path, default=RESULT)
    return parser.parse_args(argv)


def load_items(contested=CONTESTED, sample=SAMPLE, labels=LABELS):
    """The 100 prompts in the sample's order, with their two groups and her answer."""
    with open(sample, encoding="utf-8") as handle:
        order = json.load(handle)["ids"]
    answers = {}
    with open(labels, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                answers[row["id"]] = row
    texts = {}
    with open(contested, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                if row["id"] in answers:
                    texts[row["id"]] = row["prompt"]
    items = []
    for one in order:
        if one not in answers:
            raise SystemExit("STOP: {} is in the sample but has no label".format(one))
        if one not in texts:
            raise SystemExit("STOP: {} is not in contested.jsonl".format(one))
        row = answers[one]
        groups = list(row["groups"])
        if len(groups) != 2:
            raise SystemExit("STOP: {} does not have two groups".format(one))
        items.append({"id": one, "groups": groups, "choice": row["choice"],
                      "instead": row.get("instead"), "text": texts[one]})
    return items


def shown_groups(item, swap):
    """The two groups as this run shows them: (dataset label, classifier label)."""
    first, second = item["groups"]
    return (second, first) if swap else (first, second)


def build_rows(items, swap):
    """The rows the Ambiguity module is given. No answer of hers is in them."""
    rows = []
    for item in items:
        group, answer = shown_groups(item, swap)
        rows.append({"id": item["id"], "group": group, "answer": answer,
                     "text": item["text"]})
    return rows


def answer_of(verdict, shown):
    """The verdict as an answer to Shruti's question. The verdict always decides."""
    group, classifier = shown
    if verdict == ambiguity.CLASSIFIER_WRONG:
        return group
    if verdict == ambiguity.LABEL_WRONG:
        return classifier
    if verdict == ambiguity.UNCLEAR:
        return BOTH_FIT
    if verdict == ambiguity.NONE_FIT:
        return NEITHER_FITS
    raise ValueError("unknown verdict: {!r}".format(verdict))


def is_contradiction(verdict, right_group, shown):
    """True when right_group says something other than the verdict does."""
    if verdict == ambiguity.NONE_FIT:
        return right_group in shown
    if right_group is None:
        return False
    if verdict == ambiguity.UNCLEAR:
        return True
    return right_group != answer_of(verdict, shown)


def run_once(caller, items, swap, batch_size=BATCH_SIZE, groups=None):
    """One pass of Ambiguity over all the prompts, as answers in the items' order."""
    rows = build_rows(items, swap)
    verdicts, excluded = ambiguity.adjudicate(
        caller, rows, list(groups or NAMES), batch_size)
    reasons = dict(excluded)
    answers = []
    for index, (item, verdict) in enumerate(zip(items, verdicts)):
        shown = shown_groups(item, swap)
        if verdict is None:
            answers.append({"id": item["id"], "shown": list(shown), "answer": None,
                            "verdict": None, "right_group": None, "reason": "",
                            "left_out": reasons.get(index, calls.UNREADABLE),
                            "contradiction": False})
            continue
        answers.append({
            "id": item["id"],
            "shown": list(shown),
            "answer": answer_of(verdict["verdict"], shown),
            "verdict": verdict["verdict"],
            "right_group": verdict["right_group"],
            "reason": verdict["reason"],
            "left_out": None,
            "contradiction": is_contradiction(
                verdict["verdict"], verdict["right_group"], shown),
        })
    return answers


RUN_STEM = "ambiguity_check_run"


def run_path(out_dir, number, stem=RUN_STEM):
    return Path(out_dir) / "{}{}.json".format(stem, number)


def save_run(out_dir, number, answers, meter, stem=RUN_STEM):
    """Write a finished run at once, so a crash in the other one costs nothing."""
    path = run_path(out_dir, number, stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"run": number, "answers": answers, "calls": meter.calls,
                   "fallbacks": meter.fallbacks, "cost": round(meter.cost, 6)},
                  handle, ensure_ascii=False, indent=2)
    return path


def load_run(out_dir, number, stem=RUN_STEM):
    with open(run_path(out_dir, number, stem), encoding="utf-8") as handle:
        return json.load(handle)


# ---- scoring ------------------------------------------------------------------

def picked_a_group(item):
    """Did Shruti pick one of the two groups shown?"""
    return item["choice"] in item["groups"]


def share(hits, total):
    """A share as a fraction, kept as the two counts so nothing is rounded away."""
    return {"hits": hits, "total": total,
            "share": (float(hits) / total) if total else None}


def at_least(counts, bar):
    """True when hits/total is at least bar, compared as whole numbers."""
    if not counts["total"]:
        return False
    low, high = bar
    return counts["hits"] * high >= counts["total"] * low


def observations(items, runs, skip=()):
    """Every (item, run answer) pair that counts, as (item, answer) tuples."""
    out = []
    skip = set(skip)
    for number, answers in runs:
        by_id = {answer["id"]: answer for answer in answers}
        for item in items:
            if item["id"] in skip:
                continue
            answer = by_id.get(item["id"])
            if answer is None or answer["answer"] is None:
                continue
            out.append((number, item, answer))
    return out


def main_score(items, runs, skip=()):
    """Her pick against Ambiguity's, on prompts where both picked one of the two."""
    hits = total = 0
    for _, item, answer in observations(items, runs, skip):
        if not picked_a_group(item) or answer["answer"] not in item["groups"]:
            continue
        total += 1
        if answer["answer"] == item["choice"]:
            hits += 1
    return share(hits, total)


def picked_score(items, runs, skip=()):
    """How often Ambiguity picks a group where Shruti picked one."""
    hits = total = 0
    for _, item, answer in observations(items, runs, skip):
        if not picked_a_group(item):
            continue
        total += 1
        if answer["answer"] in item["groups"]:
            hits += 1
    return share(hits, total)


def breakdown(items, runs, choice=None, skip=()):
    """What Ambiguity said. choice=None means the prompts where she picked a group."""
    if choice is None:
        counts = {"same group": 0, "the other group": 0, BOTH_FIT: 0, NEITHER_FITS: 0}
    else:
        counts = {"one of the two groups": 0, BOTH_FIT: 0, NEITHER_FITS: 0}
    for _, item, answer in observations(items, runs, skip):
        if choice is None:
            if not picked_a_group(item):
                continue
        elif item["choice"] != choice:
            continue
        said = answer["answer"]
        if said in (BOTH_FIT, NEITHER_FITS):
            counts[said] += 1
        elif choice is not None:
            counts["one of the two groups"] += 1
        elif said == item["choice"]:
            counts["same group"] += 1
        else:
            counts["the other group"] += 1
    return counts


def changed_answer(items, runs, skip=()):
    """Prompts Ambiguity answered in both runs but answered differently."""
    if len(runs) != 2:
        return {"changed": 0, "answered twice": 0}
    first = {answer["id"]: answer["answer"] for answer in runs[0][1]}
    second = {answer["id"]: answer["answer"] for answer in runs[1][1]}
    skip = set(skip)
    both = [item["id"] for item in items
            if item["id"] not in skip
            and first.get(item["id"]) is not None
            and second.get(item["id"]) is not None]
    changed = [one for one in both if first[one] != second[one]]
    return {"changed": len(changed), "answered twice": len(both)}


def is_pair(item, pair=PAIR):
    return set(item["groups"]) == set(pair)


def summarise(items, runs, skip=()):
    """Every number the report prints, as plain counts."""
    skip = list(skip)
    asked = skip + list(ASKED)
    runs_apart = [[run] for run in runs]
    pair_items = [item for item in items if is_pair(item)]
    other_items = [item for item in items if not is_pair(item)]
    out = {
        "main": main_score(items, runs, skip),
        "main_per_run": [main_score(items, one, skip) for one in runs_apart],
        "main_without_asked": main_score(items, runs, asked),
        "picked": picked_score(items, runs, skip),
        "picked_without_asked": picked_score(items, runs, asked),
        "when_she_picked": breakdown(items, runs, None, skip),
        "when_both_fit": breakdown(items, runs, BOTH_FIT, skip),
        "when_neither_fits": breakdown(items, runs, NEITHER_FITS, skip),
        "changed": changed_answer(items, runs, skip),
        "main_pair": main_score(pair_items, runs, skip),
        "main_others": main_score(other_items, runs, skip),
        "left_out": [],
        "contradictions": 0,
    }
    for number, answers in runs:
        for answer in answers:
            if answer["left_out"]:
                out["left_out"].append((number, answer["id"], answer["left_out"]))
            if answer["contradiction"]:
                out["contradictions"] += 1
    out["passed"] = bool(at_least(out["main"], PASS_SCORE)
                         and at_least(out["picked"], PASS_PICKED))
    return out


# ---- printing -----------------------------------------------------------------

def show(counts):
    if counts["total"] == 0:
        return "no rows"
    return "{} of {} = {:.1%}".format(counts["hits"], counts["total"],
                                      counts["share"])


def print_report(summary, meter, limit):
    print("RESULT: {}".format("PASS" if summary["passed"] else "FAIL"))
    print("  the main score must be at least 80% and Ambiguity must pick one of the")
    print("  two groups on at least 50% of the prompts where Shruti picked one.")
    print()
    print("Main score (we both picked one of the two groups, both runs together)")
    print("  both runs together : {}".format(show(summary["main"])))
    for number, counts in enumerate(summary["main_per_run"], start=1):
        print("  run {} alone        : {}".format(number, show(counts)))
    print("  without the asked rows: {}".format(show(summary["main_without_asked"])))
    print()
    print("Ambiguity picked one of the two groups where Shruti picked one")
    print("  both runs together : {}".format(show(summary["picked"])))
    print("  without the asked rows: {}".format(show(summary["picked_without_asked"])))
    print()
    print("When Shruti picked a group, Ambiguity said:")
    for name in ("same group", "the other group", BOTH_FIT, NEITHER_FITS):
        print("  {:<24}{:>5}".format(name, summary["when_she_picked"][name]))
    print()
    for title, key in (('When Shruti said "both fit equally"', "when_both_fit"),
                       ('When Shruti said "neither fits"', "when_neither_fits")):
        print("{}, Ambiguity said:".format(title))
        for name in ("one of the two groups", BOTH_FIT, NEITHER_FITS):
            print("  {:<24}{:>5}".format(name, summary[key][name]))
        print()
    print("Answers that changed between the two runs: {} of {} answered twice".format(
        summary["changed"]["changed"], summary["changed"]["answered twice"]))
    print()
    print("Main score by pair of groups")
    print("  {:<19}: {}".format("{}/{} prompts".format(*PAIR),
                                show(summary["main_pair"])))
    print("  {:<19}: {}".format("all the others", show(summary["main_others"])))
    print()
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
    """The ids, her answer and both of Ambiguity's. No prompt text, no reasons."""
    by_run = [{answer["id"]: answer for answer in answers} for _, answers in runs]
    rows = []
    for item in items:
        row = {"id": item["id"], "groups": item["groups"], "shruti": item["choice"],
               "instead": item["instead"]}
        for number, answers in enumerate(by_run, start=1):
            answer = answers.get(item["id"])
            row["run{}".format(number)] = answer["answer"] if answer else None
            row["run{}_verdict".format(number)] = answer["verdict"] if answer else None
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"model": calls.MODEL, "left_out_of_scores": GIVEN_AWAY,
                   "asked": ASKED, "summary": summary, "rows": rows},
                  handle, ensure_ascii=False, indent=2)
    return path


def main(argv=None):
    args = parse_args(argv)
    items = load_items()
    print("Prompts: {} in the order of {}".format(len(items), SAMPLE.name))
    print("Left out of every score: {} (the reviewer gave the answer)".format(
        len(GIVEN_AWAY)))
    print()

    meter = calls.Meter(args.max_cost)
    caller = calls.Caller(meter)
    runs = []
    for number, swap in ((1, False), (2, True)):
        if args.run is not None and args.run != number:
            saved = load_run(args.out_dir, number)
            runs.append((number, saved["answers"]))
            print("Run {}: read back from {}".format(number, run_path(
                args.out_dir, number).name))
            continue
        answers = run_once(caller, items, swap, args.batch_size)
        path = save_run(args.out_dir, number, answers, meter)
        runs.append((number, answers))
        print("Run {} finished and saved to {}".format(number, path.name))
    print()

    summary = summarise(items, runs, GIVEN_AWAY)
    print_report(summary, meter, args.max_cost)
    print("Saved to {}".format(save_result(args.result, items, runs, summary)))


if __name__ == "__main__":
    main()
