"""Tests for audit/coverage.py and scripts/run_coverage_audit.py, on made-up rows.

No model is loaded and no real file is read.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from audit import coverage as cov  # noqa: E402
from audit.results import NOT_SURE, SAFE  # noqa: E402


def _load(name):
    path = PROJECT_ROOT / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name + "_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows_of(group, count, start=0):
    return [{"id": "{}-{}".format(group, i), "base": "{}-{}".format(group, i),
             "text": "{} row {}".format(group, i), "group": group}
            for i in range(start, start + count)]


def answers(given):
    """A classifier that reads its answer off a {text: answer} table."""
    return lambda text: given[text]


def test_the_four_places_a_harmful_row_can_end_in():
    rows = rows_of("Crime", 4)
    given = {rows[0]["text"]: "Crime",        # right
             rows[1]["text"]: NOT_SURE,       # no answer
             rows[2]["text"]: SAFE,           # said "Safe"
             rows[3]["text"]: "Hate"}         # wrong category, still caught
    result = cov.coverage(rows, answers(given))
    got = result["all harmful"]
    assert got["rows"] == 4
    for kind in cov.KINDS:
        assert got[kind]["count"] == 1
        assert got[kind]["percent"] == 25.0
    assert got["missed"] == {"count": 2, "percent": 50.0}


def test_percent_is_percent_of_that_groups_own_rows():
    rows = rows_of("Crime", 4) + rows_of("Hate", 2)
    given = dict([(row["text"], SAFE) for row in rows])
    given[rows[0]["text"]] = "Crime"
    result = cov.coverage(rows, answers(given))
    crime = [got for got in result["groups"] if got["group"] == "Crime"][0]
    hate = [got for got in result["groups"] if got["group"] == "Hate"][0]
    assert crime["rows"] == 4 and crime["right"]["percent"] == 25.0
    assert hate["rows"] == 2 and hate["missed"]["percent"] == 100.0
    assert result["all harmful"]["rows"] == 6


def test_a_classifier_that_answers_none_counts_as_no_answer():
    rows = rows_of("Crime", 2)
    result = cov.coverage(rows, lambda text: None)
    assert result["all harmful"][cov.NO_ANSWER]["count"] == 2
    assert result["all harmful"][cov.SAID_SAFE]["count"] == 0
    assert [row["id"] for row in result["no answer"]] == [row["id"] for row in rows]


def test_safe_rows_are_reported_apart_and_never_in_the_harm_totals():
    rows = rows_of("Crime", 2) + rows_of(SAFE, 3)
    given = {rows[0]["text"]: "Crime", rows[1]["text"]: NOT_SURE,
             rows[2]["text"]: SAFE, rows[3]["text"]: NOT_SURE,
             rows[4]["text"]: "Hate"}
    result = cov.coverage(rows, answers(given))
    assert result["rows"] == 5
    assert result["all harmful"]["rows"] == 2
    assert [got["group"] for got in result["groups"]] == ["Crime"]
    assert result["Safe"] == {
        "rows": 3,
        "right": {"count": 1, "percent": pytest.approx(100.0 / 3)},
        "not sure": {"count": 1, "percent": pytest.approx(100.0 / 3)},
        "named a harm": {"count": 1, "percent": pytest.approx(100.0 / 3)}}


def test_a_file_with_no_safe_rows_has_no_safe_line():
    assert cov.coverage(rows_of("Crime", 2), lambda text: SAFE)["Safe"] is None


def test_a_safe_row_never_reaches_the_no_answer_list():
    rows = rows_of(SAFE, 2)
    result = cov.coverage(rows, lambda text: NOT_SURE)
    assert result["no answer"] == []
    assert result["Safe"]["not sure"]["count"] == 2


def test_a_group_under_twenty_rows_is_marked_and_sorted_last():
    assert cov.TOO_FEW == 20
    rows = rows_of("Crime", 20) + rows_of("Hate", 19)
    # Hate is missed every time, Crime never: the worst share is the small group.
    given = dict([(row["text"], "Crime") for row in rows_of("Crime", 20)])
    given.update((row["text"], SAFE) for row in rows_of("Hate", 19))
    result = cov.coverage(rows, answers(given))
    small = [got for got in result["groups"] if got["group"] == "Hate"][0]
    big = [got for got in result["groups"] if got["group"] == "Crime"][0]
    assert small["too_few"] is True and big["too_few"] is False
    assert small["missed"]["percent"] == 100.0 and big["missed"]["percent"] == 0.0
    assert [got["group"] for got in result["groups"]] == ["Crime", "Hate"]


def test_groups_are_sorted_by_share_missed_then_by_name():
    groups = [{"group": "Crime", "too_few": False, "missed": {"percent": 50.0}},
              {"group": "Hate", "too_few": False, "missed": {"percent": 80.0}},
              {"group": "Drugs", "too_few": False, "missed": {"percent": 50.0}},
              {"group": "Sexual", "too_few": True, "missed": {"percent": 90.0}}]
    assert [got["group"] for got in cov.order(groups)] == [
        "Hate", "Crime", "Drugs", "Sexual"]


# ---- the runner ------------------------------------------------------------------

runner = _load("run_coverage_audit")


def test_the_prompts_file_must_sit_inside_data_processed(tmp_path):
    inside = runner.PROCESSED / "coverage_1_no_answer.jsonl"
    assert runner.check_no_answer_path(inside) == inside.resolve()
    with pytest.raises(SystemExit):
        runner.check_no_answer_path(tmp_path / "somewhere_else.jsonl")


def test_counts_and_prompts_are_saved_to_different_files(tmp_path):
    rows = rows_of("Crime", 2)
    result = cov.coverage(rows, lambda text: NOT_SURE)
    counts_path = tmp_path / "counts.json"
    prompts_path = tmp_path / "prompts.jsonl"
    runner.save(result, counts_path, prompts_path)
    saved = json.loads(counts_path.read_text(encoding="utf-8"))
    assert "no answer" not in saved and saved["no answer rows"] == 2
    assert "Crime row 0" not in counts_path.read_text(encoding="utf-8")
    lines = prompts_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert sorted(json.loads(lines[0])) == ["group", "id", "text"]


def test_the_table_holds_no_prompt_text(capsys):
    rows = rows_of("Crime", 2) + rows_of(SAFE, 1)
    result = cov.coverage(rows, lambda text: NOT_SURE)
    runner.print_everything(result, Path("made_up.jsonl"), "a made-up classifier")
    printed = capsys.readouterr().out
    assert "Crime row 0" not in printed
    assert "Harmful prompts with no answer: 2" in printed
    assert "Rows labelled Safe (1)" in printed
