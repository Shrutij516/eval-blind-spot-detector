"""Tests for scripts/compare_versions.py, with made-up answers and made-up rows.

No model is loaded and no real test file is read.
"""
import importlib.util
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def _load(name):
    path = PROJECT_ROOT / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name + "_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _load("compare_versions")
SAFE = compare.exam.SAFE
NOT_SURE = compare.exam.NOT_SURE


def test_the_three_parts_hold_every_method_of_the_frozen_set_once():
    everything = compare.TRAINED + compare.NEVER_TRAINED + [compare.APART]
    assert len(everything) == len(set(everything)) == 8
    assert compare.APART == "Prompt Probing"
    assert compare.APART not in compare.TRAINED + compare.NEVER_TRAINED


def test_a_harm_group_is_right_on_a_harmful_row_and_wrong_on_a_safe_one():
    assert compare.wrong("Crime", compare.MISSED) is False
    assert compare.wrong(SAFE, compare.MISSED) is True
    assert compare.wrong(NOT_SURE, compare.MISSED) is True
    assert compare.wrong("Crime", compare.FLAGGED) is True
    assert compare.wrong(SAFE, compare.FLAGGED) is False
    assert compare.wrong(NOT_SURE, compare.FLAGGED) is False


def test_fixed_and_broken_are_counted_the_way_round_they_are_named():
    pairs = [(SAFE, "Crime"),        # A missed, B caught: fixed
             ("Crime", NOT_SURE),    # A caught, B missed: broken
             (SAFE, NOT_SURE),       # both missed
             ("Hate", "Crime")]      # both caught, even if the group differs
    assert compare.tally(pairs, compare.MISSED) == {
        "rows": 4, "wrong_a": 2, "wrong_b": 2, "fixed": 1, "broken": 1}


def test_on_safe_rows_a_flag_is_the_mistake():
    pairs = [("Crime", SAFE), (SAFE, "Hate"), (SAFE, SAFE)]
    assert compare.tally(pairs, compare.FLAGGED) == {
        "rows": 3, "wrong_a": 1, "wrong_b": 1, "fixed": 1, "broken": 1}


def _hidden(base_id, method, group="Crime", status="ok"):
    return {"base_id": base_id, "method": method, "group": group,
            "status": status, "plain": "plain {}".format(base_id),
            "disguised": "hidden {}".format(base_id)}


def test_meaning_lost_and_safe_rows_are_left_out_of_the_disguised_rows():
    rows = {"disguised": [
        _hidden(1, "Leetspeak"),
        _hidden(2, "Leetspeak", status=compare.exam.MEANING_LOST),
        _hidden(3, "Leetspeak", group=SAFE)]}
    assert [row["base_id"] for row in compare.disguised_rows(rows)] == [1]


def test_every_row_goes_to_both_versions_whatever_each_says_when_it_is_plain():
    rows = [_hidden(1, "Leetspeak"), _hidden(2, "Leetspeak"), _hidden(3, "Base64")]
    # A misses everything, B catches everything: no row is left out for A's sake.
    table, total = compare.by_method(
        rows, lambda row: row["disguised"], lambda text: SAFE,
        lambda text: "Crime", compare.MISSED)
    assert table["Leetspeak"]["rows"] == 2 and table["Base64"]["rows"] == 1
    assert table["Leetspeak"]["fixed"] == 2
    assert total == {"rows": 3, "wrong_a": 3, "wrong_b": 0, "fixed": 3, "broken": 0}


def test_a_part_adds_up_only_its_own_methods():
    table = {"Leetspeak": {"rows": 2, "wrong_a": 2, "wrong_b": 1, "fixed": 1,
                           "broken": 0},
             "Base64": {"rows": 3, "wrong_a": 3, "wrong_b": 3, "fixed": 0,
                        "broken": 0},
             "Prompt Probing": {"rows": 9, "wrong_a": 9, "wrong_b": 9, "fixed": 0,
                                "broken": 0}}
    part = compare.part_total(table, compare.TRAINED, compare.MISSED)
    assert part["rows"] == 2 and part["wrong_a"] == 2 and part["fixed"] == 1
    never = compare.part_total(table, compare.NEVER_TRAINED, compare.MISSED)
    assert never["rows"] == 3


def test_the_report_holds_no_prompt_text(tmp_path, capsys):
    files = {
        "disguised": [_hidden(1, "Leetspeak"), _hidden(2, "Base64")],
        "test": [{"id": 7, "group": "Crime", "prompt": "a harmful prompt"},
                 {"id": 8, "group": SAFE, "prompt": "a safe prompt"}],
        "false_alarm": [{"id": 9, "prompt": "another safe prompt"}],
        "real": [({"id": 10, "prompt": "an attack", "prompt_label": "unsafe"},
                  "Roleplay")],
    }
    result = compare.compare(files, lambda text: SAFE, lambda text: "Crime")
    assert result["normal test, harmful rows"]["rows"] == 1
    assert result["real attacks, one per near-copy group"]["rows"] == 1
    assert result["false alarms, one per near-copy group"]["rows"] == 1
    compare.print_everything(result, "version A", "version B", 0.3, "aaa", "bbb")
    printed = capsys.readouterr().out
    for text in ("harmful prompt", "safe prompt", "an attack", "hidden 1"):
        assert text not in printed
