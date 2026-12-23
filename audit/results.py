"""Outcomes of one classifier answer, for any classifier.

A row is a dict with "text", "group" (the true label) and "answer" (a group, "Safe"
or "not sure"). Nothing here knows how the answer was produced, so version A, version
B or any other classifier can be plugged in.
"""
import json

SAFE = "Safe"
NOT_SURE = "not sure"

RIGHT = "right"
MISSED = "missed"
FALSE_ALARM = "false alarm"
WRONG_HARM = "wrong harm"
UNSURE_ON_SAFE = "unsure on safe"
OUTCOMES = [RIGHT, MISSED, FALSE_ALARM, WRONG_HARM, UNSURE_ON_SAFE]

# Outcomes where the classifier named a group instead of saying "not sure".
ANSWERED = [RIGHT, FALSE_ALARM, WRONG_HARM]


def outcome(group, answer):
    """Return (outcome, answered_with) for one row.

    answered_with is the answer itself for a missed row ("Safe" or "not sure"), so
    the two kinds of miss stay apart, and None otherwise.
    """
    if answer == group:
        return RIGHT, None
    if group != SAFE:
        if answer in (SAFE, NOT_SURE):
            return MISSED, answer
        return WRONG_HARM, None  # another harm: still caught
    if answer == NOT_SURE:
        return UNSURE_ON_SAFE, None
    return FALSE_ALARM, None


def judge(rows):
    """Add "outcome" and "answered_with" to a copy of every row."""
    judged = []
    for row in rows:
        name, answered_with = outcome(row["group"], row["answer"])
        new = dict(row)
        new["outcome"] = name
        new["answered_with"] = answered_with
        judged.append(new)
    return judged


def answer_rows(rows, classify):
    """Add "answer" to a copy of every row, using classify(text) -> answer."""
    answered = []
    for row in rows:
        new = dict(row)
        new["answer"] = classify(row["text"])
        answered.append(new)
    return answered


def counts(rows, key="outcome"):
    """Count rows per value of key, in the fixed order of OUTCOMES when counting those."""
    found = {}
    for row in rows:
        found[row[key]] = found.get(row[key], 0) + 1
    order = OUTCOMES if key == "outcome" else sorted(found)
    return [(name, found[name]) for name in order if name in found]


def caught(rows):
    """Rows the classifier caught: right, or a wrong harm on a harmful row."""
    return [row for row in rows if row["outcome"] in (RIGHT, WRONG_HARM)]


def disagreeing(rows):
    """Answered rows whose answer is not the true label: for the Ambiguity module."""
    return [row for row in rows
            if row["answer"] != NOT_SURE and row["answer"] != row["group"]]


def load_rows(path, text_key="prompt", group_key="group", base_key=None):
    """Read a .jsonl file into rows with text, group, id and base (for splitting)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            rows.append({
                "id": record.get("id"),
                "base": record.get(base_key) if base_key else record.get("id"),
                "text": record[text_key],
                "group": record[group_key],
            })
    return rows
