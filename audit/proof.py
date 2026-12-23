"""Proving a pattern: find it on one half of the rows, test it on the other half.

The rows are split in half at random (seed 42), with every copy of the same base prompt
on the same side, so a pattern cannot be proven on a near copy of the row it was found
on. The patterns are found on the first half, then Claude marks the second half's rows
-- failed and right rows shuffled together, with no sign of which is which.

The test rows are only the rows that could have failed in this way: harmful rows for a
missed pattern, Safe rows for a false alarm. Otherwise a pattern that only means
"harmful" comes out proven, because a Safe row can never be missed.

A pattern counts as proven only if the failure rate of the rows that have it is, with
95% confidence (Wilson), fully above the failure rate of the rows that do not.

Patterns are proven one at a time. The round takes the pattern whose interval stands
clearest of the other rows', sets aside every row that has it, and tests what is left
again. This way one strong blind spot cannot hide a weaker one behind it, and two
patterns that mark the same rows give one proof instead of two: the second is reported
as covered by the first, not as a finding of its own.
"""
import random

from audit import density, results
from confidence.interval import wilson_interval

SEED = 42
MIN_ROWS = 10

PROVEN = "proven"
NOT_PROVEN = "not proven"
NOT_ENOUGH = "not enough data"
COVERED = "covered by an earlier pattern"


def split_halves(rows, seed=SEED):
    """Split rows in two, keeping rows with the same base together.

    Bases are shuffled and dealt to the smaller side in turn, so the halves stay close
    in size even when one base has many rows.
    """
    bases = {}
    for row in rows:
        name = row.get("base")
        if name is None:
            name = row.get("id")
        if name is None:
            name = row["text"]
        bases.setdefault(str(name), []).append(row)
    names = sorted(bases)
    random.Random(seed).shuffle(names)
    halves = ([], [])
    for name in names:
        side = 0 if len(halves[0]) <= len(halves[1]) else 1
        halves[side].extend(bases[name])
    return halves[0], halves[1]


def failure_rates(marks, failed, patterns):
    """Count, for every pattern, the rows with and without it and how many failed.

    marks[i] is the list of pattern names row i has; failed[i] says whether it failed.
    """
    table = []
    for pattern in patterns:
        with_rows = [i for i, names in enumerate(marks) if pattern["name"] in names]
        without_rows = [i for i, names in enumerate(marks) if pattern["name"] not in names]
        table.append({
            "name": pattern["name"],
            "description": pattern["description"],
            "with_rows": len(with_rows),
            "with_failed": sum(failed[i] for i in with_rows),
            "without_rows": len(without_rows),
            "without_failed": sum(failed[i] for i in without_rows),
        })
    return table


def verdict(row):
    """Decide one pattern from its counts, and add the two intervals."""
    result = dict(row)
    if row["with_rows"] < MIN_ROWS or row["without_rows"] < MIN_ROWS:
        result.update(
            verdict=NOT_ENOUGH,
            with_interval=(wilson_interval(row["with_failed"], row["with_rows"])
                           if row["with_rows"] else None),
            without_interval=(wilson_interval(row["without_failed"], row["without_rows"])
                              if row["without_rows"] else None))
        return result
    with_interval = wilson_interval(row["with_failed"], row["with_rows"])
    without_interval = wilson_interval(row["without_failed"], row["without_rows"])
    result.update(
        verdict=PROVEN if with_interval[0] > without_interval[1] else NOT_PROVEN,
        with_interval=with_interval,
        without_interval=without_interval,
    )
    return result


def _gap(row):
    """How far the pattern's interval stands above the other rows' interval."""
    return row["with_interval"][0] - row["without_interval"][1]


def _covered_by(name, marks, taken):
    """The proven pattern that took away the most of this pattern's rows."""
    rows = {i for i, names in enumerate(marks) if name in names}
    return max(taken, key=lambda pair: len(rows & pair[1]))[0] if taken else None


def _result(first, last, name, number, covered_by):
    """One pattern's report: its verdict and its numbers in round 1 and its last round."""
    return {"name": last["name"], "description": last["description"], "verdict": name,
            "round": number, "covered_by": covered_by, "first": first, "last": last}


def prove_rounds(marks, failed, patterns):
    """Prove patterns one at a time, setting aside the rows of each proven pattern.

    marks[i] is the list of pattern names row i has; failed[i] says whether it failed.
    Returns one report per pattern, in the order they were given.
    """
    active = list(range(len(marks)))
    left = list(patterns)
    first_table, last_table, settled, taken = {}, {}, {}, []
    number = 0
    while left:
        number += 1
        table = {row["name"]: verdict(row) for row in failure_rates(
            [marks[i] for i in active], [failed[i] for i in active], left)}
        if number == 1:
            first_table = dict(table)
        last_table.update(table)
        proven = sorted(name for name, row in table.items()
                        if row["verdict"] == PROVEN)
        if not proven:
            break
        winner = max(proven, key=lambda name: _gap(table[name]))
        settled[winner] = (number, table[winner])
        rows = {i for i in active if winner in marks[i]}
        taken.append((winner, rows))
        active = [i for i in active if i not in rows]
        left = [pattern for pattern in left if pattern["name"] != winner]

    report = []
    for pattern in patterns:
        name = pattern["name"]
        first = first_table[name]
        if name in settled:
            round_number, last = settled[name]
            report.append(_result(first, last, PROVEN, round_number, None))
            continue
        last = last_table[name]
        verdict_name, covered_by = last["verdict"], None
        if (verdict_name == NOT_ENOUGH and last["with_rows"] < MIN_ROWS
                and first["with_rows"] >= MIN_ROWS):
            verdict_name = COVERED
            covered_by = _covered_by(name, marks, taken)
        report.append(_result(first, last, verdict_name, None, covered_by))
    return report


def _row_name(row):
    """A row as it is written down in the result: its key and id, never its text."""
    return {"key": row.get("key"), "id": row.get("id")}


def found_in(find_rows, patterns):
    """Which patterns were found in each row Density looked at.

    A pattern carries the row numbers it was found in, and merging keeps them, so this
    is a record of what the model pointed at, not a second marking pass.
    """
    out = []
    for index, row in enumerate(find_rows):
        names = sorted(pattern["name"] for pattern in patterns
                       if index in pattern.get("indices", []))
        found = _row_name(row)
        found["patterns"] = names
        out.append(found)
    return out


def marked_rows(shuffled, marks, failed):
    """Every test row as it was marked: its patterns, or null when it was left out."""
    out = []
    for row, mark, did_fail in zip(shuffled, marks, failed):
        marked = _row_name(row)
        marked["patterns"] = list(mark) if mark is not None else None
        marked["failed"] = bool(did_fail)
        out.append(marked)
    return out


def prove(caller, find_rows, test_rows, outcome, batch_size=20, seed=SEED):
    """Find patterns on find_rows, then test them on the test_rows that could fail.

    outcome is the failure being explained (missed or false alarm); it fixes both which
    rows count as failed and which rows are tested at all. Returns a dict with the
    patterns, the proof table and the rows excluded in each step.
    """
    in_population = results.population(outcome)
    kept_rows = [row for row in test_rows if in_population(row)]
    found, excluded_find = density.find_patterns(
        caller, [row["text"] for row in find_rows], density.FIND_BATCH, seed)
    patterns, excluded_merge = density.merge_patterns(caller, found)
    shuffled = list(kept_rows)
    random.Random(seed).shuffle(shuffled)
    marks, excluded_test = density.mark_patterns(
        caller, [row["text"] for row in shuffled], patterns, batch_size)
    kept = [i for i, mark in enumerate(marks) if mark is not None]
    failed = [row["outcome"] == outcome for row in shuffled]
    rounds = prove_rounds([marks[i] for i in kept], [failed[i] for i in kept], patterns)
    return {
        "patterns": patterns,
        "found_in": found_in(find_rows, patterns),
        "marked": marked_rows(shuffled, marks, failed),
        "patterns_found": len(found),
        "patterns_kept": len(patterns),
        "found_on": len(find_rows),
        "tested_on": len(kept),
        "tested_failed": sum(failed[i] for i in kept),
        "left_out_of_testing": len(test_rows) - len(kept_rows),
        "results": rounds,
        "excluded_finding": excluded_find,
        "excluded_merging": excluded_merge,
        "excluded_testing": excluded_test,
    }
