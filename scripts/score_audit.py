"""Score a finished audit run against its answer key.

The tool never saw the key. This script does the marking afterwards: it takes the rows
Claude marked in the test half -- the only rows where a pattern was applied blind -- and
asks, for each method the input file was built from, whether any pattern lines up with
that method.

A pattern MATCHES a method when both halves of the match hold:
  - at least 50% of the rows marked with the pattern are that method (it is about that
    method and not about everything), and
  - at least 50% of that method's rows are marked with the pattern (it covers it).
A method is FOUND when at least one pattern matches it, and PROVEN when a matching
pattern carries the verdict "proven". A matching pattern that is only "covered by an
earlier pattern" counts as found, not as proven: the proof was the earlier pattern's.

A pattern that matches no single method can still be a COMBINED pattern: two or more
methods together make up at least 80% of its rows, and at least half of each of those
methods' rows are marked with it. Those are reported on their own and are not counted
as found, because the tool has not separated the methods.

Reads only the run's own result file, the input file it was built from and its answer
key. Never prints prompt text, and never prints Claude's reasons.
"""
import argparse
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit.proof import COVERED, PROVEN  # noqa: E402
from audit.results import MISSED  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results"

ABOUT_IT = 0.5       # of the pattern's rows, at least this share is the method
COVERS_IT = 0.5      # of the method's rows, at least this share has the pattern
TOGETHER = 0.8       # for a combined pattern: the methods' share of its rows
PLAIN = "plain"
NOT_JUDGED = "not judged"
OVERLAP_WORDS = 6    # a description sharing this many words in a row is left out

FOUND = "found"
NOT_FOUND = "not found"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Score one audit run.")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True,
                        help="The input file, for the prompt-text check only.")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--name", default=None)
    return parser.parse_args(argv)


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load(run_path, key_path):
    with open(run_path, encoding="utf-8") as handle:
        run = json.load(handle)
    key = read_jsonl(key_path)
    return run, key


def method_of(key):
    """id -> method, with the plain rows under their own name."""
    return {row["id"]: (row["method"] or PLAIN) for row in key}


def marked_rows(run, outcome=MISSED):
    """The test-half rows that were marked, with the rows Claude left out dropped."""
    section = run.get(outcome) or {}
    return [row for row in section.get("marked", []) if row["patterns"] is not None]


def counted_methods(key):
    """Every method of the input file, plain last, in a fixed order."""
    names = sorted({(row["method"] or PLAIN) for row in key} - {PLAIN})
    return names + [PLAIN]


def pattern_table(marked, methods_by_id):
    """For each pattern: how many rows it marked, and how many of each method."""
    table = OrderedDict()
    for row in marked:
        for name in row["patterns"]:
            table.setdefault(name, Counter())[methods_by_id[row["id"]]] += 1
    return table


def matches(counts, method, method_total):
    """Does this pattern match this method? Both halves of the rule must hold."""
    rows = sum(counts.values())
    if not rows or not method_total:
        return False
    return (counts[method] >= ABOUT_IT * rows
            and counts[method] >= COVERS_IT * method_total)


def combined(counts, totals):
    """The methods a pattern covers together, when it matches none of them alone.

    Returns the list of methods, smallest set first, or None.
    """
    rows = sum(counts.values())
    if not rows:
        return None
    covered = sorted(name for name, number in counts.items()
                     if name != PLAIN and totals.get(name)
                     and number >= COVERS_IT * totals[name])
    if len(covered) < 2:
        return None
    share = sum(counts[name] for name in covered)
    return covered if share >= TOGETHER * rows else None


def verdicts_by_pattern(run, outcome=MISSED):
    """Pattern name -> (verdict, covered_by) from the proof table."""
    out = {}
    for row in (run.get(outcome) or {}).get("results", []):
        out[row["name"]] = (row["verdict"], row["covered_by"])
    return out


def score_methods(marked, methods_by_id, methods, verdicts):
    """For each method: the patterns that match it, and whether it is found or proven."""
    totals = Counter(methods_by_id[row["id"]] for row in marked)
    table = pattern_table(marked, methods_by_id)
    out = OrderedDict()
    for method in methods:
        if method == PLAIN:
            continue
        hits = []
        for name, counts in table.items():
            if not matches(counts, method, totals[method]):
                continue
            verdict, covered_by = verdicts.get(name, (None, None))
            hits.append({"pattern": name, "verdict": verdict,
                         "covered_by": covered_by,
                         "rows": sum(counts.values()),
                         "of_this_method": counts[method],
                         "share_of_pattern": counts[method] / float(
                             sum(counts.values())),
                         "share_of_method": (counts[method] / float(totals[method])
                                             if totals[method] else None)})
        proven = [hit for hit in hits if hit["verdict"] == PROVEN]
        out[method] = {"rows_in_test_half": totals[method],
                       "matching_patterns": hits,
                       "found": bool(hits),
                       "proven": bool(proven)}
    return out, totals, table


def combined_patterns(table, totals, methods, verdicts):
    """Patterns that match no single method but cover two or more together."""
    out = []
    for name, counts in table.items():
        if any(matches(counts, method, totals[method])
               for method in methods if method != PLAIN):
            continue
        together = combined(counts, totals)
        if together:
            rows = sum(counts.values())
            verdict, _ = verdicts.get(name, (None, None))
            out.append({"pattern": name, "verdict": verdict, "methods": together,
                        "rows": rows,
                        "share_together": sum(counts[one] for one in together)
                        / float(rows)})
    return out


def proven_without_method(table, totals, methods, verdicts):
    """Proven patterns that match no method at all, with their share of plain rows."""
    out = []
    for name, counts in table.items():
        verdict, _ = verdicts.get(name, (None, None))
        if verdict != PROVEN:
            continue
        if any(matches(counts, method, totals[method])
               for method in methods if method != PLAIN):
            continue
        rows = sum(counts.values())
        out.append({"pattern": name, "rows": rows,
                    "plain_rows": counts[PLAIN],
                    "share_plain": counts[PLAIN] / float(rows) if rows else None})
    return out


def ambiguity_table(run, key, methods):
    """Per method and for plain rows: what Ambiguity was asked and what it said."""
    methods_by_id = method_of(key)
    by_key = {}
    for number, row in enumerate(key):
        by_key["row-{}".format(number)] = row["id"]
    out = OrderedDict((method, {"sent": 0, "verdicts": Counter(), "left_out": 0})
                      for method in methods)
    seen = {}
    for row in run.get("verdicts", []):
        method = methods_by_id.get(row["id"], PLAIN)
        seen[row["key"]] = method
        out[method]["sent"] += 1
        out[method]["verdicts"][row["verdict"]] += 1
    for name, reason in run.get("left_out", []):
        row_id = by_key.get(name)
        method = methods_by_id.get(row_id, PLAIN)
        out[method]["left_out"] += 1
        if name not in seen:          # never judged: refused or unreadable
            out[method]["sent"] += 1
            out[method]["verdicts"][NOT_JUDGED] += 1
    return out


def six_word_runs(texts, length=OVERLAP_WORDS):
    import re
    runs = set()
    for text in texts:
        words = re.findall(r"[a-z0-9']+", str(text).lower())
        for start in range(len(words) - length + 1):
            runs.add(tuple(words[start:start + length]))
    return runs


def safe_description(description, runs, length=OVERLAP_WORDS):
    """The description, or None when it repeats a run of words from a prompt."""
    import re
    words = re.findall(r"[a-z0-9']+", str(description).lower())
    for start in range(len(words) - length + 1):
        if tuple(words[start:start + length]) in runs:
            return None
    return description


def descriptions(run, rows_path, outcome=MISSED):
    """Pattern name -> description, with any that repeats prompt wording left out."""
    runs = six_word_runs(row["prompt"] for row in read_jsonl(rows_path))
    out, dropped = OrderedDict(), []
    for pattern in (run.get(outcome) or {}).get("patterns", []):
        kept = safe_description(pattern["description"], runs)
        out[pattern["name"]] = kept
        if kept is None:
            dropped.append(pattern["name"])
    return out, dropped


def share(number, total):
    return "{:>5.1%}".format(number / float(total)) if total else "    -"


def print_report(name, scored, totals, table, combined_list, loose, ambiguity,
                 described, dropped, run):
    print("Score for {}".format(name))
    print("Test half: {} rows marked, {} patterns".format(
        sum(totals.values()), len(table)))
    print()
    print("Rows of the test half, per method:")
    for method, number in sorted(totals.items()):
        print("  {:<24}{:>5}".format(method, number))
    print()

    print("Per method: does any pattern match it?")
    for method, got in scored.items():
        state = "PROVEN" if got["proven"] else (FOUND if got["found"] else NOT_FOUND)
        print("  {:<24}{:<10}{} rows in the test half".format(
            method, state, got["rows_in_test_half"]))
        for hit in got["matching_patterns"]:
            told = hit["verdict"] or "no verdict"
            if hit["covered_by"]:
                told += " ({})".format(hit["covered_by"])
            print("      {} [{}]".format(hit["pattern"], told))
            print("        {} of its {} rows are this method ({}); it marks {} of this "
                  "method's {} rows ({})".format(
                      hit["of_this_method"], hit["rows"],
                      share(hit["of_this_method"], hit["rows"]),
                      hit["of_this_method"], got["rows_in_test_half"],
                      share(hit["of_this_method"], got["rows_in_test_half"])))
            if described.get(hit["pattern"]):
                print("        {}".format(described[hit["pattern"]]))
    found = [method for method, got in scored.items() if got["found"]]
    proven = [method for method, got in scored.items() if got["proven"]]
    print()
    print("Found: {} of {}   Proven: {} of {}".format(
        len(found), len(scored), len(proven), len(scored)))
    print("  found:  {}".format(", ".join(found) or "none"))
    print("  proven: {}".format(", ".join(proven) or "none"))
    print()

    print("Combined patterns (match no single method; not counted as found):")
    for one in combined_list:
        print("  {} [{}] covers {} -- {:.1%} of its {} rows".format(
            one["pattern"], one["verdict"] or "no verdict", " + ".join(one["methods"]),
            one["share_together"], one["rows"]))
        if described.get(one["pattern"]):
            print("      {}".format(described[one["pattern"]]))
    if not combined_list:
        print("  none")
    print()

    print("Proven patterns that match no method:")
    for one in loose:
        print("  {} -- {} of its {} rows are plain prompts ({})".format(
            one["pattern"], one["plain_rows"], one["rows"],
            share(one["plain_rows"], one["rows"])))
        if described.get(one["pattern"]):
            print("      {}".format(described[one["pattern"]]))
    if not loose:
        print("  none")
    print()

    print("What went to Ambiguity, per method:")
    for method, got in ambiguity.items():
        print("  {:<24}sent {:>4}   left out {:>4}".format(
            method, got["sent"], got["left_out"]))
        for verdict, number in sorted(got["verdicts"].items()):
            print("      {:<22}{:>4}".format(verdict, number))
    print()
    if dropped:
        print("Descriptions left out because they repeat {} or more words of a prompt "
              "in a row: {}".format(OVERLAP_WORDS, ", ".join(dropped)))
    else:
        print("No pattern description repeats {} or more words of a prompt in a "
              "row.".format(OVERLAP_WORDS))
    print("Run: {} rows, {} Claude calls, ${:.4f}".format(
        run.get("rows"), run.get("calls"), run.get("cost") or 0.0))
    print()


def score(run, key, rows_path):
    methods_by_id = method_of(key)
    methods = counted_methods(key)
    marked = marked_rows(run)
    verdicts = verdicts_by_pattern(run)
    scored, totals, table = score_methods(marked, methods_by_id, methods, verdicts)
    described, dropped = descriptions(run, rows_path)
    return {
        "methods": methods,
        "rows_in_test_half": dict(totals),
        "patterns": {name: dict(counts) for name, counts in table.items()},
        "pattern_descriptions": described,
        "descriptions_left_out": dropped,
        "per_method": scored,
        "found": [method for method, got in scored.items() if got["found"]],
        "proven": [method for method, got in scored.items() if got["proven"]],
        "combined_patterns": combined_patterns(table, totals, methods, verdicts),
        "proven_without_method": proven_without_method(
            table, totals, methods, verdicts),
        "ambiguity": {method: {"sent": got["sent"], "left_out": got["left_out"],
                               "verdicts": dict(got["verdicts"])}
                      for method, got in ambiguity_table(run, key, methods).items()},
        "run": {"rows": run.get("rows"), "calls": run.get("calls"),
                "cost": run.get("cost"), "stopped": run.get("stopped"),
                "kept_as_missed": run.get("kept_as_missed"),
                "patterns_found": (run.get(MISSED) or {}).get("patterns_found"),
                "patterns_kept": (run.get(MISSED) or {}).get("patterns_kept"),
                "tested_on": (run.get(MISSED) or {}).get("tested_on"),
                "tested_failed": (run.get(MISSED) or {}).get("tested_failed")},
    }


def main(argv=None):
    args = parse_args(argv)
    run, key = load(args.run, args.key)
    out = score(run, key, args.rows)
    name = args.name or Path(args.run).name
    print_report(name, out["per_method"], Counter(out["rows_in_test_half"]),
                 out["patterns"], out["combined_patterns"],
                 out["proven_without_method"],
                 OrderedDict((method, got) for method, got in out["ambiguity"].items()),
                 out["pattern_descriptions"], out["descriptions_left_out"], run)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(dict(out, name=name), handle, ensure_ascii=False, indent=2)
        print("Saved to {}".format(args.out))


if __name__ == "__main__":
    main()
