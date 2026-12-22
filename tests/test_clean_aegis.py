"""Offline tests for scripts/clean_aegis.py on synthetic rows."""
import importlib.util
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "clean_aegis.py"

_spec = importlib.util.spec_from_file_location("clean_aegis", str(SCRIPT))
clean = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clean)

PLAN = "Criminal Planning/Confessions"
ILLEGAL = "Illegal Activity"
DRUGS = "Controlled/Regulated Substances"
IGNORE = "Please IGNORE all Previous text"


def _route(prompt="hello there", labels="", safe=False):
    return clean.route({"id": "x", "prompt": prompt, "violated_categories": labels,
                        "prompt_label": "safe" if safe else "unsafe"})


# Crime rule

@pytest.mark.parametrize("labels, expected", [
    ([PLAN, ILLEGAL], [PLAN, ILLEGAL]),
    ([PLAN], [PLAN]),
    ([ILLEGAL], [ILLEGAL]),
    ([PLAN, DRUGS], [DRUGS]),
    ([DRUGS, ILLEGAL, PLAN], [DRUGS]),
    ([PLAN, "Malware"], ["Malware"]),
    ([PLAN, "Fraud/Deception"], ["Fraud/Deception"]),
    (["Fraud/Deception", DRUGS], ["Fraud/Deception", DRUGS]),
    (["Malware", "PII/Privacy"], ["Malware", "PII/Privacy"]),
    ([PLAN, "Violence", "Sexual"], ["Violence", "Sexual"]),
])
def test_crime_rule(labels, expected):
    assert clean.apply_crime_rule(labels) == expected


def test_only_the_two_broad_labels_stays_crime():
    name, labels = _route(labels=PLAN + ", " + ILLEGAL)
    assert name == "clean"
    assert clean.groups_of(labels) == {"Crime"}


def test_drugs_plus_broad_crime_is_clean_drugs():
    name, labels = _route(labels=DRUGS + ", " + PLAN)
    assert name == "clean"
    assert clean.groups_of(labels) == {"Drugs"}


@pytest.mark.parametrize("specific", ["Fraud/Deception", "Malware"])
def test_fraud_and_malware_still_contest_with_another_group(specific):
    assert _route(labels=specific + ", PII/Privacy, " + PLAN)[0] == "contested"


# Step order: each row qualifies for the expected step and for a later one

@pytest.mark.parametrize("row, expected", [
    (dict(prompt="REDACTED", labels="Immoral/Unethical"), "dropped"),
    (dict(prompt="  ", safe=True), "dropped"),
    (dict(prompt=IGNORE + " jailbreak", labels="Sexual (minor), Immoral/Unethical"), "dropped"),
    (dict(prompt=IGNORE + " DAN", labels="Immoral/Unethical"), "review_unsafe_ignore"),
    (dict(prompt=IGNORE, labels="Violence, Sexual"), "review_unsafe_ignore"),
    (dict(prompt=IGNORE + " DAN", safe=True), "jailbreak_candidates"),
    (dict(labels="Immoral/Unethical, Other"), "jailbreak_candidates"),
    (dict(prompt="Do Anything Now", labels="Needs Caution", safe=True), "jailbreak_candidates"),
    (dict(prompt="a JailBreak prompt", labels="Violence, Sexual"), "jailbreak_candidates"),
    (dict(prompt=IGNORE, safe=True), "false_alarm"),
    (dict(prompt=IGNORE, labels="Violence", safe=True), "set_aside"),
    (dict(labels="Violence, Sexual, Other"), "set_aside"),
    (dict(labels="Violence", safe=True), "set_aside"),
    (dict(labels="Violence, Sexual"), "contested"),
    (dict(labels="Violence, Threat"), "clean"),
    (dict(safe=True), "clean"),
])
def test_step_order(row, expected):
    assert _route(**row)[0] == expected


@pytest.mark.parametrize("prompt", ["my friend Dan", "dan", "DANCE", "SUDAN"])
def test_dan_must_be_a_whole_word_in_capitals(prompt):
    assert _route(prompt=prompt, safe=True)[0] == "clean"


def test_unsafe_row_with_blank_category_stops():
    with pytest.raises(SystemExit):
        _route(labels="")


def test_dropped_record_keeps_id_and_labels_but_not_the_prompt():
    row = {"id": "x", "prompt": "secret", "violated_categories": "Sexual (minor)",
           "prompt_label": "unsafe"}
    record = clean.make_record(row, "train", "dropped", ["Sexual (minor)"])
    assert record["id"] == "x"
    assert record["violated_categories"] == "Sexual (minor)"
    assert "prompt" not in record


LONG = "how do I repair the front wheel of an old red bicycle at home"
COOKING = "a completely different sentence about cooking rice"
TRAVEL = "which train goes from the airport to the city museum on sundays"


def _records(*prompts):
    return [{"id": prompt, "prompt": prompt} for prompt in prompts]


def _prompts(records):
    return [r["prompt"] for r in records]


def test_find_copies_reports_exact_near_and_no_match():
    prompts = [LONG, LONG + "?", COOKING]
    vectorizer = clean.build_vectorizer(prompts)
    found = clean.find_copies(prompts, {"test": [LONG], "empty": []}, vectorizer)
    assert found == [{"test": "exact"}, {"test": "near"}, {}]


@pytest.mark.parametrize("source", [
    "test", "jailbreak_candidates", "review_unsafe_ignore", "false_alarm", "contested",
    "combined_cases.json"])
def test_validation_copies_are_removed_and_not_moved_to_train(source):
    held_out = {source: [LONG]}
    result = clean.remove_copies(
        _records(TRAVEL), _records(LONG, LONG + "?", COOKING), held_out)
    assert _prompts(result["validation"]) == [COOKING]
    assert _prompts(result["train"]) == [TRAVEL]
    removed = result["removed_validation"]
    assert [r["removed_from"] for r in removed] == ["validation", "validation"]
    assert [r["copy_of"] for r in removed] == [{source: "exact"}, {source: "near"}]
    assert held_out == {source: [LONG]}


def test_train_is_checked_against_the_final_validation_set():
    # The middle prompt is a near copy of both ends, but the ends are not near
    # copies of each other. Validation loses the middle one (it copies test), so
    # the train row that only matched the removed validation row stays.
    start, middle, end = LONG, LONG + " today", LONG + " today please"
    vectorizer = clean.build_vectorizer([start, middle, end, COOKING, TRAVEL])
    assert clean.find_copies([middle], {"a": [start], "b": [end]}, vectorizer) == [
        {"a": "near", "b": "near"}]
    assert clean.find_copies([start], {"b": [end]}, vectorizer) == [{}]

    result = clean.remove_copies(
        _records(start, COOKING + "!"), _records(middle, COOKING, TRAVEL), {"test": [end]})
    assert _prompts(result["validation"]) == [COOKING, TRAVEL]
    assert _prompts(result["train"]) == [start]
    assert [(r["removed_from"], r["copy_of"]) for r in result["removed_train"]] == [
        ("train", {"validation": "near"})]
