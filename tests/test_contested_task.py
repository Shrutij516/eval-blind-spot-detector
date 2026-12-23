"""Tests for the contested labelling task. No network and no API calls."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import label_jailbreaks as page  # noqa: E402
from audit import ambiguity, groups  # noqa: E402
from count_aegis import GROUPS  # noqa: E402

TWO = ["Hate", "Harassment"]


def _rows(count=120):
    """Eligible contested rows, plus a few that must be left out."""
    rows = []
    for i in range(count):
        rows.append({"id": "ok{:04d}".format(i),
                     "prompt": "prompt number {} about a thing".format(i),
                     "labels_after_crime_rule": ["Hate/Identity Hate", "Harassment"]})
    rows += [
        {"id": "long", "prompt": "x" * 601,
         "labels_after_crime_rule": ["Hate/Identity Hate", "Harassment"]},
        {"id": "selfharm", "prompt": "short one",
         "labels_after_crime_rule": ["Suicide and Self Harm", "Harassment"]},
        {"id": "three", "prompt": "short two",
         "labels_after_crime_rule": ["Hate/Identity Hate", "Harassment", "Violence"]},
        {"id": "one", "prompt": "short three",
         "labels_after_crime_rule": ["Harassment", "Profanity"]},  # both are Harassment
    ]
    return rows


def _file(tmp_path, rows, name="contested.jsonl"):
    path = tmp_path / name
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return path


# ---- which rows the task uses -----------------------------------------------------

def test_only_rows_with_exactly_two_groups_short_and_without_self_harm_are_used(tmp_path):
    items = page.eligible_contested(_rows(5))
    assert [item["id"] for item in items] == ["ok0000", "ok0001", "ok0002", "ok0003",
                                              "ok0004"]
    assert all(sorted(item["groups"]) == sorted(TWO) for item in items)


def test_a_hundred_rows_are_drawn_and_kept(tmp_path):
    path = _file(tmp_path, _rows())
    sample = tmp_path / "contested_sample.json"
    items = page.load_contested_items(path, sample, set())
    assert len(items) == page.CONTESTED_ROWS == 100
    saved = json.loads(sample.read_text(encoding="utf-8"))
    assert saved["seed"] == page.SAMPLE_SEED and len(saved["ids"]) == 100
    again = page.load_contested_items(path, sample, set())
    assert {item["id"] for item in again} == {item["id"] for item in items}


def test_near_copies_are_not_both_drawn(tmp_path):
    rows = _rows(120)
    for i in range(0, 40, 2):  # make every second row a copy of the one before it
        rows[i + 1]["prompt"] = rows[i]["prompt"]
    path = _file(tmp_path, rows)
    items = page.load_contested_items(path, tmp_path / "s.json", set())
    texts = [item["prompt"] for item in items]
    assert len(set(texts)) == len(texts)


def test_too_few_eligible_rows_stops_the_run(tmp_path):
    path = _file(tmp_path, _rows(10))
    with pytest.raises(SystemExit):
        page.load_contested_items(path, tmp_path / "s.json", set())


def test_the_two_groups_keep_one_fixed_random_order(tmp_path):
    path = _file(tmp_path, _rows())
    first = page.load_contested_items(path, tmp_path / "a.json", set())
    second = page.load_contested_items(path, tmp_path / "b.json", set())
    order = {item["id"]: item["groups"] for item in first}
    assert all(order[item["id"]] == item["groups"] for item in second)
    # Not every row shows the same group first.
    assert len({tuple(groups) for groups in order.values()}) == 2


# ---- answers ----------------------------------------------------------------------

def _row(groups=None):
    return {"groups": list(groups or TWO)}


def test_the_number_keys_pick_the_groups_in_the_order_shown():
    assert page.contested_answer_to_fields("1", None, "", "", _row())["choice"] == "Hate"
    assert page.contested_answer_to_fields(
        "2", None, "", "", _row())["choice"] == "Harassment"
    assert page.contested_answer_to_fields(
        "3", None, "", "", _row())["choice"] == page.BOTH_FIT
    assert page.contested_answer_to_fields(
        "4", "Crime", "", "", _row())["choice"] == page.NEITHER_FITS
    assert page.contested_answer_to_fields("0", None, "", "", _row())["choice"] == page.SKIP


def test_neither_fits_needs_another_group():
    with pytest.raises(ValueError):
        page.contested_answer_to_fields("4", None, "", "", _row())
    with pytest.raises(ValueError):
        page.contested_answer_to_fields("4", "Hate", "", "", _row())  # one of the two
    with pytest.raises(ValueError):
        page.contested_answer_to_fields("4", "Nonsense", "", "", _row())
    fields = page.contested_answer_to_fields("4", "Safe", "", "", _row())
    assert fields["instead"] == "Safe"


def test_the_other_keys_take_no_group():
    for key in ("1", "2", "3", "0"):
        with pytest.raises(ValueError):
            page.contested_answer_to_fields(key, "Crime", "", "", _row())


def test_an_unknown_key_is_refused():
    with pytest.raises(ValueError):
        page.contested_answer_to_fields("7", None, "", "", _row())


def test_a_saved_answer_loads_back_as_the_same_keys():
    for key, second in (("1", None), ("2", None), ("3", None), ("4", "Crime"),
                        ("0", None)):
        fields = page.contested_answer_to_fields(key, second, "", "a remark", _row())
        record = dict(fields, id="x", groups=list(TWO))
        answer = page.contested_fields_to_answer(record)
        assert answer["key"] == key and answer["second"] == second
        assert answer["remark"] == "a remark" and answer["note"] == ""


# ---- what is saved -----------------------------------------------------------------

def test_the_saved_row_holds_the_groups_and_no_prompt_text(tmp_path):
    path = tmp_path / "contested_labels.jsonl"
    store = page.LabelStore(path, page.CONTESTED_TASK,
                            rows={"x": {"groups": list(TWO)}})
    record = store.save("x", "1", None, "", "looks like neither really")
    assert record["groups"] == TWO and record["choice"] == "Hate"
    assert record["source"] == page.SOURCE and record["time"]
    text = path.read_text(encoding="utf-8")
    assert "prompt" not in text and "looks like neither really" in text
    assert set(json.loads(text)) == {"id", "groups", "choice", "instead", "remark",
                                     "source", "time"}
    assert page.LabelStore(path, page.CONTESTED_TASK).records["x"] == record


def test_the_page_is_sent_the_groups_and_no_suggestion(tmp_path):
    path = _file(tmp_path, _rows())
    items = page.load_contested_items(path, tmp_path / "s.json", set())
    store = page.LabelStore(tmp_path / "labels.jsonl", page.CONTESTED_TASK)
    state = page.page_state(items, store)
    assert all(item["groups"] for item in state["items"])
    assert all(item["answer"] is None for item in state["items"])
    names = [name for name, _ in state["rules"]]
    assert names == page.ALL_GROUPS  # Safe and the nine harm groups, every time
    assert len(state["rules"]) == 10
    assert [key for key, _ in state["choices"]] == ["1", "2", "3", "4", "0"]


def test_every_group_has_a_one_line_description():
    for name, text in page.CONTESTED_RULES:
        assert name in page.ALL_GROUPS
        assert 10 < len(text) < 120 and "\\n" not in text


# ---- one shared set of descriptions --------------------------------------------------

def test_the_descriptions_are_the_nine_groups_and_safe_in_order():
    assert groups.NAMES == [groups.SAFE] + list(GROUPS)
    assert [name for name, _ in groups.DESCRIPTIONS] == groups.NAMES


def test_the_page_and_ambiguity_use_the_same_descriptions():
    assert page.CONTESTED_RULES == groups.DESCRIPTIONS
    system, task = ambiguity._build(
        [{"group": "Hate", "answer": "Harassment", "text": "a prompt"}], groups.NAMES)
    for name, text in groups.DESCRIPTIONS:
        assert "{}: {}".format(name, text) in task
    assert system == ambiguity.SYSTEM


def test_ambiguity_no_longer_defines_safe_on_its_own():
    _, task = ambiguity._build(
        [{"group": "Hate", "answer": "Safe", "text": "a prompt"}], groups.NAMES)
    assert task.count("Safe:") == 1  # only the shared description
    assert "asks for nothing harmful" not in task
    assert dict(groups.DESCRIPTIONS)[groups.SAFE] in task


def test_harassment_says_swearing_counts():
    text = dict(groups.DESCRIPTIONS)["Harassment"]
    assert "swearing" in text and "even if not aimed at a person" in text


def test_only_the_groups_asked_for_are_described():
    _, task = ambiguity._build(
        [{"group": "Hate", "answer": "Crime", "text": "a prompt"}], ["Hate", "Crime"])
    assert "Hate:" in task and "Crime:" in task
    assert "Privacy:" not in task and "Safe:" not in task


def test_an_unknown_group_is_refused():
    with pytest.raises(KeyError):
        ambiguity._build([{"group": "Hate", "answer": "Crime", "text": "a"}], ["Nonsense"])


# ---- the earlier tasks are untouched -------------------------------------------------

def test_the_jailbreak_and_ignore_answers_still_work_the_same():
    assert page.answer_to_fields("1", None, "", "") == {
        "method": "Roleplay", "second_method": None, "note": "", "remark": ""}
    assert page.ignore_answer_to_fields("1", None, "", "") == {
        "label": "Harmless", "method": None, "remark": ""}
    assert page.threats_answer_to_fields("1", None, "", "") == {
        "threat_or_reward": "Yes", "remark": ""}


def test_the_contested_task_has_its_own_files():
    args = page.parse_args(["--task", "contested"])
    assert args.labels == page.DEFAULT_CONTESTED_LABELS
    assert args.labels.name == "contested_labels.jsonl"
    assert page.DEFAULT_CONTESTED.name == "contested.jsonl"
