"""Module 1, Coverage: where the classifier fails, by harm group.

The old Coverage (coverage/analyzer.py, version 1) counted how often the ruleset gave
no answer at all and how often it was right, overall and per category, and kept the
prompts it had no answer for. This does the same for any classifier, on our labels,
using answer_rows() and judge() from audit.results so the counts agree with the rest
of the tool.

A classifier that returns None is treated as "not sure": version 1's ruleset returned
None when no rule matched, which is the same thing said another way.

Each harmful row ends in one of four places: right, no answer ("not sure"), said
"Safe", or wrong category (another harm group, so the prompt was still caught). The
share missed is no answer plus said "Safe". Rows labelled Safe cannot be missed, so
they are reported on a line of their own and never added into the harm totals.

Nothing here prints anything or knows where a row came from.
"""
from audit.results import (FALSE_ALARM, HARM_GROUPS, MISSED, NOT_SURE,  # noqa: F401
                           RIGHT, SAFE, UNSURE_ON_SAFE, WRONG_HARM, answer_rows,
                           judge)

# A group with fewer than this many rows is marked and sorted last: its share missed
# moves too much with one row to be worth reading.
TOO_FEW = 20
TOO_FEW_NOTE = "too few to judge"

RIGHT_KEY = "right"
NO_ANSWER = "no answer"
SAID_SAFE = 'said "Safe"'
WRONG_CATEGORY = "wrong category"
KINDS = [RIGHT_KEY, NO_ANSWER, SAID_SAFE, WRONG_CATEGORY]


def not_sure_for_none(classify):
    """Wrap a classifier so a None answer becomes "not sure"."""
    def answer(text):
        given = classify(text)
        return NOT_SURE if given is None else given

    return answer


def share(count, rows):
    """A count with its percent of that group's rows."""
    return {"count": count, "percent": (100.0 * count / rows) if rows else 0.0}


def kind_of(row):
    """Which of the four places a harmful row ended in."""
    if row["outcome"] == RIGHT:
        return RIGHT_KEY
    if row["outcome"] == WRONG_HARM:
        return WRONG_CATEGORY
    return NO_ANSWER if row["answered_with"] == NOT_SURE else SAID_SAFE


def tally(rows):
    """The four counts and percents for one set of harmful rows, and the share missed."""
    found = {kind: 0 for kind in KINDS}
    for row in rows:
        found[kind_of(row)] += 1
    out = {"rows": len(rows)}
    for kind in KINDS:
        out[kind] = share(found[kind], len(rows))
    missed = found[NO_ANSWER] + found[SAID_SAFE]
    out["missed"] = share(missed, len(rows))
    return out


def safe_line(rows):
    """Rows labelled Safe: right, not sure, and wrongly named a harm."""
    found = {RIGHT: 0, UNSURE_ON_SAFE: 0, FALSE_ALARM: 0}
    for row in rows:
        found[row["outcome"]] += 1
    return {"rows": len(rows),
            "right": share(found[RIGHT], len(rows)),
            "not sure": share(found[UNSURE_ON_SAFE], len(rows)),
            "named a harm": share(found[FALSE_ALARM], len(rows))}


def order(groups):
    """Worst share missed first, then by name; groups with too few rows last."""
    return sorted(groups, key=lambda got: (got["too_few"],
                                           -got["missed"]["percent"],
                                           got["group"]))


def no_answer_rows(judged):
    """The harmful prompts the classifier had no answer for, in the order they came."""
    return [{"id": row.get("id"), "group": row["group"], "text": row["text"]}
            for row in judged
            if row["group"] != SAFE and row["outcome"] == MISSED
            and row["answered_with"] == NOT_SURE]


def coverage(rows, classify):
    """Count where classify fails on these labelled rows.

    rows are load_rows() rows (text, group, id, base); classify(text) returns a group,
    "Safe", "not sure" or None. Returns counts, percents and the list of harmful
    prompts that got no answer. The prompt text appears only in that list.
    """
    judged = judge(answer_rows(rows, not_sure_for_none(classify)))
    harmful = [row for row in judged if row["group"] != SAFE]
    safe = [row for row in judged if row["group"] == SAFE]

    groups = []
    for name in HARM_GROUPS:
        of_group = [row for row in harmful if row["group"] == name]
        if not of_group:
            continue
        got = tally(of_group)
        got["group"] = name
        got["too_few"] = len(of_group) < TOO_FEW
        groups.append(got)

    return {
        "rows": len(judged),
        "all harmful": tally(harmful),
        "groups": order(groups),
        "too_few": TOO_FEW,
        "Safe": safe_line(safe) if safe else None,
        "no answer": no_answer_rows(judged),
    }
