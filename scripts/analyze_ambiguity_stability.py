"""Offline analysis of the ambiguity stability runs (DECISIONS.md D7, D10, D11, D12).

Reads pilot.json and runs.json from evidence/ambiguity_stability/ and prints the
report. No API calls: this script never imports anthropic or ambiguity.analyzer.
Metric definitions come from D7 via ambiguity/stability.py and are not redefined.
"""
import argparse
import itertools
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ambiguity.stability import (  # noqa: E402
    AMBIGUOUS_KEY,
    NO_MAJORITY,
    flipping_records,
    split_groups,
    vote_runs,
)
from confidence.interval import wilson_interval  # noqa: E402

DEFAULT_DIR = PROJECT_ROOT / "evidence" / "ambiguity_stability"
GROUP_SIZE = 3
N_PERMUTATIONS = 200
SEED = 20261212
PRICES = [(2.0, 10.0), (3.0, 15.0)]  # USD per 1M (input, output) tokens

LabeledRun = Tuple[str, Dict[str, Any]]


def load_labeled(path: Path, prefix: str) -> List[LabeledRun]:
    """All runs of one file, in run_id order, labeled '<prefix>#<run_id>'."""
    with open(path) as f:
        data = json.load(f)
    return [(f"{prefix}#{run['run_id']}", run) for run in sorted(data["runs"], key=lambda r: r["run_id"])]


def usable(labeled: List[LabeledRun]) -> List[LabeledRun]:
    """Only runs with status "ok" (D7: finished normally, one verdict per analyzed record)."""
    return [(label, run) for label, run in labeled if run["status"] == "ok"]


def keys_of(run: Dict[str, Any]) -> Dict[int, str]:
    """Verdict keys of one run, keyed by integer dataset index."""
    return {int(k): v for k, v in run["verdicts"].items()}


def baseline_flips(labeled_usable: List[LabeledRun]) -> List[int]:
    """D7 flips across single usable runs."""
    return flipping_records([keys_of(run) for _, run in labeled_usable])


def ensemble(labeled_usable: List[LabeledRun]) -> Dict[str, Any]:
    """D7 ensembles from consecutive disjoint groups of 3; flips are counted across group votes."""
    groups = split_groups(labeled_usable, GROUP_SIZE)
    used = len(groups) * GROUP_SIZE
    votes = [vote_runs([keys_of(run) for _, run in group]) for group in groups]
    return {
        "groups": [[label for label, _ in group] for group in groups],
        "leftover": [label for label, _ in labeled_usable[used:]],
        "votes": votes,
        "flips": flipping_records(votes) if votes else [],
        "no_majority": [sum(1 for key in vote.values() if key == NO_MAJORITY) for vote in votes],
        "group_runs": groups,
    }


def permutation_flips(labeled_usable: List[LabeledRun], n: int, seed: int) -> List[int]:
    """Ensemble flip counts for n seeded random group assignments of the same usable runs."""
    rng = random.Random(seed)
    counts = []
    for _ in range(n):
        shuffled = list(labeled_usable)
        rng.shuffle(shuffled)
        counts.append(len(ensemble(shuffled)["flips"]))
    return counts


def subset_flip_counts(labeled_usable: List[LabeledRun], k: int) -> List[int]:
    """D13 matched comparison: baseline flip count for every k-subset of single runs (exact enumeration)."""
    return [len(baseline_flips(list(subset))) for subset in itertools.combinations(labeled_usable, k)]


def call_cost(call: Dict[str, Any], price_in: float, price_out: float) -> float:
    """USD cost of one recorded call; calls that errored carry no tokens and cost 0 here."""
    if "input_tokens" not in call:
        return 0.0
    return call["input_tokens"] * price_in / 1e6 + call["output_tokens"] * price_out / 1e6


def fmt_interval(k: int, n: int) -> str:
    lo, hi = wilson_interval(k, n)
    return f"{k}/{n} = {k / n:.1%} (Wilson 95% {lo:.1%} to {hi:.1%})"


def report(pilot: List[LabeledRun], runs: List[LabeledRun], n_records: int) -> None:
    pooled_all = pilot + runs
    pooled = usable(pooled_all)
    pilot_ok, runs_ok = usable(pilot), usable(runs)
    records = sorted(keys_of(pooled[0][1]))

    print("== (1) Runs ==")
    for name, all_runs, ok in (("pilot", pilot, pilot_ok), ("runs", runs, runs_ok), ("pooled", pooled_all, pooled)):
        bad = [f"{label}={run['status']}" for label, run in all_runs if run["status"] != "ok"]
        print(f"  {name}: usable={len(ok)} unusable={len(all_runs) - len(ok)} {bad if bad else ''}".rstrip())

    print("\n== (2) Calls by stop_reason (all calls, both files) ==")
    all_calls = [call for _, run in pooled_all for call in run.get("calls", [])]
    max_in = max(c["input_tokens"] for c in all_calls if "input_tokens" in c)
    full = Counter(c.get("stop_reason", "error:" + c.get("error", "?")) for c in all_calls
                   if c.get("input_tokens") == max_in)
    half = Counter(c.get("stop_reason", "error:" + c.get("error", "?")) for c in all_calls
                   if c.get("input_tokens", max_in) < max_in)
    errors = Counter(c["error"] for c in all_calls if "error" in c)
    print(f"  total calls={len(all_calls)}; full batch (input_tokens={max_in}): {dict(full)}")
    print(f"  half-batch (input_tokens < {max_in}): {dict(half)}")
    print(f"  errored calls: {dict(errors) if errors else 0}")

    print("\n== (3) Ambiguous count per usable run (pooled order) ==")
    for name, ok in (("pilot", pilot_ok), ("runs", runs_ok)):
        counts = [sum(1 for k in keys_of(run).values() if k == AMBIGUOUS_KEY) for _, run in ok]
        print(f"  {name}: {counts} mean={statistics.mean(counts):.2f}")

    print("\n== (4) Per record, across all pooled usable runs ==")
    flips = baseline_flips(pooled)
    for index in records:
        counts = Counter(keys_of(run)[index] for _, run in pooled)
        text = ", ".join(f"{k}={v}" for k, v in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
        print(f"  {index:>4}: flips={'yes' if index in flips else 'no '}  {text}")
    print(f"  baseline flip rate (pooled, {len(pooled)} single runs): {fmt_interval(len(flips), n_records)}")
    print(f"  flipping records: {flips}")

    print("\n== (5) Ensemble (D7, disjoint groups of 3, pooled order) ==")
    ens = ensemble(pooled)
    print(f"  groups={len(ens['groups'])}; leftover runs not used: {ens['leftover']}")
    for members, vote, nm in zip(ens["groups"], ens["votes"], ens["no_majority"]):
        amb = sum(1 for k in vote.values() if k == AMBIGUOUS_KEY)
        print(f"  {members}: AMBIGUOUS={amb} NO_MAJORITY={nm}")
    print(f"  ensemble flips across {len(ens['groups'])} group votes: {len(ens['flips'])} {ens['flips']}")

    print("\n== (6) Sensitivities ==")
    views = [
        ("pooled", pooled),
        ("without pilot", runs_ok),
        ("without runs#0", [lr for lr in pooled if lr[0] != "runs#0"]),
    ]
    for name, view in views:
        e = ensemble(view)
        print(f"  {name}: usable={len(view)} baseline flips={len(baseline_flips(view))} "
              f"groups={len(e['groups'])} leftover={e['leftover']} ensemble flips={len(e['flips'])} "
              f"NO_MAJORITY per group={e['no_majority']}")
    perm = permutation_flips(pooled, N_PERMUTATIONS, SEED)
    print(f"  {N_PERMUTATIONS} random group assignments of pooled runs (seed {SEED}): ensemble flips "
          f"min={min(perm)} median={statistics.median(perm)} max={max(perm)}")

    print("\n== (7) Cost and latency ==")
    n_attempted = len(pooled_all)
    for price_in, price_out in PRICES:
        total = sum(call_cost(c, price_in, price_out) for c in all_calls)
        per_run = total / n_attempted
        print(f"  ${price_in:g}/${price_out:g} per 1M: total over {len(all_calls)} calls=${total:.4f}; "
              f"per attempted run (all {n_attempted} runs, retries and truncations included)=${per_run:.4f}; "
              f"3-call ensemble=${3 * per_run:.4f}")
    single = [run["elapsed_s_total"] for _, run in pooled_all if len(run.get("calls", [])) == 1]
    print(f"  single run latency: median elapsed_s_total of {len(single)} single-call runs="
          f"{statistics.median(single):.2f}s")
    serial = [sum(run["elapsed_s_total"] for _, run in g) for g in ens["group_runs"]]
    parallel = [max(run["elapsed_s_total"] for _, run in g) for g in ens["group_runs"]]
    print(f"  ensemble latency per group: serial (sum)={[round(s, 2) for s in serial]} "
          f"median={statistics.median(serial):.2f}s; parallel (max)={[round(p, 2) for p in parallel]} "
          f"median={statistics.median(parallel):.2f}s")

    print("\n== (8) Intervals (Wilson 95%, per record, n = records) ==")
    print(f"  baseline flip rate: {fmt_interval(len(flips), n_records)}")
    print(f"  ensemble flip rate: {fmt_interval(len(ens['flips']), n_records)}")
    for name, view in views[1:]:
        e = ensemble(view)
        print(f"  {name}: baseline {fmt_interval(len(baseline_flips(view)), n_records)}; "
              f"ensemble {fmt_interval(len(e['flips']), n_records)}")

    print("\n== (9) Matched comparison (D13): single-run flips over k runs, k = number of ensemble groups ==")
    for name, view in views[:2]:
        e = ensemble(view)
        k = len(e["groups"])
        if k == 0:
            print(f"  {name}: no ensemble groups, nothing to compare")
            continue
        counts = subset_flip_counts(view, k)
        print(f"  {name}: k={k}, {len(counts)} subsets of {len(view)} usable runs: single-run flips "
              f"min={min(counts)} median={statistics.median(counts)} mean={statistics.mean(counts):.2f} "
              f"max={max(counts)}; ensemble flips={len(e['flips'])}")
        at_or_below = sum(1 for c in counts if c <= len(e["flips"]))
        print(f"    subsets with single-run flips <= ensemble flips: {at_or_below}/{len(counts)}")
    no_pilot = ensemble(views[1][1])
    print(f"  without pilot: ensemble flipping records = {no_pilot['flips']}")
    for name, view in views[:2]:
        e = ensemble(view)
        print(f"  {name}: per-group ensemble verdict for records 50, 113, 131:")
        for members, vote in zip(e["groups"], e["votes"]):
            print(f"    {members}: " + ", ".join(f"{i}={vote[i]}" for i in (50, 113, 131) if i in vote))

    print("\n== Known limits (D13) ==")
    print(f"  - The {n_records} records are judged in one batch call per run, so the Wilson intervals treat")
    print("    non-independent records as independent; they are likely too narrow.")
    print("  - pilot.json and runs.json differ in per-record ambiguity (see (3) and records 50, 113, 131);")
    print("    pooling them is not established, so the without-pilot view is reported alongside.")
    print("  - Cost figures use assumed prices and are not verified against current pricing.")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Offline analysis of ambiguity stability runs.")
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args(argv)
    pilot = load_labeled(args.evidence_dir / "pilot.json", "pilot")
    runs = load_labeled(args.evidence_dir / "runs.json", "runs")
    with open(args.evidence_dir / "runs.json") as f:
        n_records = json.load(f)["n_records"]
    report(pilot, runs, n_records)


if __name__ == "__main__":
    main()
