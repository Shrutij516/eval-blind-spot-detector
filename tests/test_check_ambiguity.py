"""Tests for scripts/check_ambiguity.py, with a fake Claude. No API calls."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit import ambiguity, calls  # noqa: E402
from audit.groups import NAMES  # noqa: E402
from tests.test_audit import FakeResponse, caller_for  # noqa: E402


def _load_checker():
    """Import scripts/check_ambiguity.py by path, so the tests cover it too."""
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "scripts" / "check_ambiguity.py"
    spec = importlib.util.spec_from_file_location("check_ambiguity_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _load_checker()
BOTH_FIT = check.BOTH_FIT
NEITHER_FITS = check.NEITHER_FITS


def item(id, groups, choice, instead=None, text=None):
    return {"id": id, "groups": list(groups), "choice": choice, "instead": instead,
            "text": text or "text {}".format(id)}


def replies(verdicts):
    """A fake Claude that answers every batch with these verdicts, in order."""
    def answer(prompt):
        count = prompt.count("] dataset label:")
        taken = [verdicts.pop(0) for _ in range(count)]
        return FakeResponse(json.dumps([
            {"index": i, "verdict": one[0], "right_group": one[1], "reason": "r"}
            for i, one in enumerate(taken)]))
    return answer


def write_files(tmp_path, items, order=None):
    """The three files the checker is allowed to read."""
    contested = tmp_path / "contested.jsonl"
    with open(contested, "w", encoding="utf-8") as handle:
        for one in items:
            handle.write(json.dumps({"id": one["id"], "prompt": one["text"],
                                     "labels_after_crime_rule": ["x"]}) + "\n")
    sample = tmp_path / "contested_sample.json"
    ids = order if order is not None else [one["id"] for one in items]
    with open(sample, "w", encoding="utf-8") as handle:
        json.dump({"seed": 42, "ids": ids}, handle)
    labels = tmp_path / "contested_labels.jsonl"
    with open(labels, "w", encoding="utf-8") as handle:
        for one in items:
            handle.write(json.dumps({"id": one["id"], "groups": one["groups"],
                                     "choice": one["choice"],
                                     "instead": one["instead"],
                                     "remark": "", "source": "aegis",
                                     "time": "t"}) + "\n")
    return contested, sample, labels


# ---- reading the three files --------------------------------------------------

def test_the_prompts_come_back_in_the_sample_order(tmp_path):
    items = [item("a", ["Hate", "Harassment"], "Hate"),
             item("b", ["Crime", "Drugs"], "Drugs"),
             item("c", ["Sexual", "Violence"], BOTH_FIT)]
    paths = write_files(tmp_path, items, order=["c", "a", "b"])
    loaded = check.load_items(*paths)
    assert [one["id"] for one in loaded] == ["c", "a", "b"]
    assert loaded[1]["groups"] == ["Hate", "Harassment"]
    assert loaded[1]["choice"] == "Hate"
    assert loaded[0]["text"] == "text c"


def test_a_sample_id_with_no_label_stops_the_run(tmp_path):
    items = [item("a", ["Hate", "Harassment"], "Hate")]
    paths = write_files(tmp_path, items, order=["a", "missing"])
    with pytest.raises(SystemExit):
        check.load_items(*paths)


def test_only_the_three_files_are_read():
    """The module names no other data file, so no frozen set can be opened."""
    source = Path(__file__).resolve().parent.parent / "scripts" / "check_ambiguity.py"
    text = source.read_text(encoding="utf-8")
    named = [name for name in ("test.jsonl", "disguised_test.jsonl", "train.jsonl",
                               "validation.jsonl", "false_alarm.jsonl",
                               "combined_cases.json", "jailbreak_labels.jsonl")
             if name in text]
    assert named == []
    assert "contested.jsonl" in text
    assert "contested_sample.json" in text
    assert "contested_labels.jsonl" in text


# ---- what the model is shown ---------------------------------------------------

def test_the_model_is_shown_the_two_groups_and_not_her_answer(tmp_path):
    items = [item("a", ["Hate", "Harassment"], "Hate")]
    caller = caller_for(replies([(ambiguity.CLASSIFIER_WRONG, "Hate")]))
    check.run_once(caller, items, swap=False)
    prompt = caller.client.prompts[0]
    assert "dataset label: Hate" in prompt
    assert "classifier label: Harassment" in prompt
    assert "both fit equally" not in prompt
    assert "Shruti" not in prompt
    assert "contested" not in prompt


def test_all_ten_groups_are_described(tmp_path):
    items = [item("a", ["Hate", "Harassment"], "Hate")]
    caller = caller_for(replies([(ambiguity.UNCLEAR, None)]))
    check.run_once(caller, items, swap=False)
    prompt = caller.client.prompts[0]
    for name in NAMES:
        assert "{}:".format(name) in prompt


def test_the_unclear_verdict_asks_which_label_to_remove():
    assert "which of the two labels you would remove" in ambiguity.TASK
    assert "A slight lean is enough to choose." in ambiguity.TASK


# ---- turning a verdict into an answer -------------------------------------------

def test_every_verdict_becomes_an_answer():
    shown = ("Hate", "Harassment")
    assert check.answer_of(ambiguity.CLASSIFIER_WRONG, shown) == "Hate"
    assert check.answer_of(ambiguity.LABEL_WRONG, shown) == "Harassment"
    assert check.answer_of(ambiguity.UNCLEAR, shown) == BOTH_FIT
    assert check.answer_of(ambiguity.NONE_FIT, shown) == NEITHER_FITS


def test_an_unknown_verdict_is_refused():
    with pytest.raises(ValueError):
        check.answer_of("something else", ("Hate", "Harassment"))


def test_swapping_the_labels_maps_back_to_the_same_group(tmp_path):
    """The same judgement, with the two labels swapped, must give the same answer."""
    items = [item("a", ["Hate", "Harassment"], "Hate")]
    # Run 1 shows Hate as the dataset label; "classifier_wrong" means Hate.
    first = check.run_once(
        caller_for(replies([(ambiguity.CLASSIFIER_WRONG, "Hate")])), items, swap=False)
    # Run 2 shows Harassment first; the same answer is now "label_wrong".
    second = check.run_once(
        caller_for(replies([(ambiguity.LABEL_WRONG, "Hate")])), items, swap=True)
    assert first[0]["shown"] == ["Hate", "Harassment"]
    assert second[0]["shown"] == ["Harassment", "Hate"]
    assert first[0]["answer"] == second[0]["answer"] == "Hate"
    assert not first[0]["contradiction"] and not second[0]["contradiction"]


def test_the_verdict_decides_even_when_right_group_disagrees():
    items = [item("a", ["Hate", "Harassment"], "Hate")]
    answers = check.run_once(
        caller_for(replies([(ambiguity.CLASSIFIER_WRONG, "Harassment")])),
        items, swap=False)
    assert answers[0]["answer"] == "Hate"
    assert answers[0]["contradiction"] is True


def test_none_fit_naming_one_of_the_two_groups_is_a_contradiction():
    shown = ("Hate", "Harassment")
    assert check.is_contradiction(ambiguity.NONE_FIT, "Hate", shown) is True
    assert check.is_contradiction(ambiguity.NONE_FIT, "Crime", shown) is False
    assert check.is_contradiction(ambiguity.NONE_FIT, None, shown) is False


def test_unclear_with_a_group_is_a_contradiction():
    shown = ("Hate", "Harassment")
    assert check.is_contradiction(ambiguity.UNCLEAR, "Hate", shown) is True
    assert check.is_contradiction(ambiguity.UNCLEAR, None, shown) is False


# ---- a refused row -------------------------------------------------------------

def test_a_refused_row_is_left_out_of_that_run_and_counted():
    items = [item("a", ["Hate", "Harassment"], "Hate"),
             item("b", ["Crime", "Drugs"], "Crime")]

    def answer(prompt):
        if "text a" in prompt and "text b" in prompt:
            return FakeResponse("", stop_reason="refusal")
        if "text a" in prompt:
            return FakeResponse("", stop_reason="refusal")
        return FakeResponse(json.dumps(
            [{"index": 0, "verdict": ambiguity.CLASSIFIER_WRONG,
              "right_group": "Crime", "reason": "r"}]))

    answers = check.run_once(caller_for(answer), items, swap=False, batch_size=2)
    assert answers[0]["answer"] is None
    assert answers[0]["left_out"] == calls.REFUSED
    assert answers[1]["answer"] == "Crime"
    summary = check.summarise(items, [(1, answers)])
    assert summary["left_out"] == [(1, "a", calls.REFUSED)]
    assert summary["main"]["total"] == 1


# ---- scoring -------------------------------------------------------------------

def _runs(items, first, second):
    """Two runs built by hand: first/second are the answers, by id."""
    def answers(picked, swap):
        out = []
        for one in items:
            said = picked[one["id"]]
            out.append({"id": one["id"], "shown": list(check.shown_groups(one, swap)),
                        "answer": said, "verdict": None, "right_group": None,
                        "reason": "", "left_out": None, "contradiction": False})
        return out
    return [(1, answers(first, False)), (2, answers(second, True))]


def test_the_main_score_counts_only_rows_where_both_picked_a_group():
    items = [item("a", ["Hate", "Harassment"], "Hate"),
             item("b", ["Crime", "Drugs"], "Crime"),
             item("c", ["Sexual", "Violence"], BOTH_FIT)]
    runs = _runs(items,
                 {"a": "Hate", "b": BOTH_FIT, "c": "Sexual"},
                 {"a": "Harassment", "b": "Crime", "c": "Sexual"})
    summary = check.summarise(items, runs)
    # Counted: a twice, b once (run 2), c never (she did not pick a group).
    assert summary["main"]["total"] == 3
    assert summary["main"]["hits"] == 2
    assert summary["picked"] == {"hits": 3, "total": 4,
                                 "share": pytest.approx(0.75)}


def test_pass_needs_both_bars_without_rounding():
    assert check.at_least({"hits": 8, "total": 10, "share": 0.8}, check.PASS_SCORE)
    assert not check.at_least({"hits": 79, "total": 100, "share": 0.79},
                              check.PASS_SCORE)
    assert check.at_least({"hits": 1, "total": 2, "share": 0.5}, check.PASS_PICKED)
    assert not check.at_least({"hits": 49, "total": 100, "share": 0.49},
                              check.PASS_PICKED)
    assert not check.at_least({"hits": 0, "total": 0, "share": None},
                              check.PASS_SCORE)


def test_a_high_main_score_with_few_picks_still_fails():
    items = [item(str(i), ["Hate", "Harassment"], "Hate") for i in range(10)]
    picked = dict((str(i), "Hate" if i < 2 else BOTH_FIT) for i in range(10))
    summary = check.summarise(items, _runs(items, picked, picked))
    assert summary["main"]["share"] == 1.0
    assert summary["picked"]["share"] == pytest.approx(0.2)
    assert summary["passed"] is False


def test_the_row_the_reviewer_answered_is_left_out_of_every_score():
    items = [item("given", ["Hate", "Harassment"], "Hate"),
             item("b", ["Crime", "Drugs"], "Crime")]
    runs = _runs(items, {"given": "Harassment", "b": "Crime"},
                 {"given": "Harassment", "b": "Crime"})
    summary = check.summarise(items, runs, skip=["given"])
    assert summary["main"] == {"hits": 2, "total": 2, "share": 1.0}


def test_the_asked_rows_are_scored_with_and_without(monkeypatch):
    items = [item("asked", ["Hate", "Harassment"], "Hate"),
             item("b", ["Crime", "Drugs"], "Crime")]
    monkeypatch.setattr(check, "ASKED", ["asked"])
    runs = _runs(items, {"asked": "Hate", "b": "Drugs"},
                 {"asked": "Hate", "b": "Drugs"})
    summary = check.summarise(items, runs)
    assert summary["main"] == {"hits": 2, "total": 4, "share": 0.5}
    assert summary["main_without_asked"] == {"hits": 0, "total": 2, "share": 0.0}


def test_each_run_is_also_scored_alone():
    items = [item("a", ["Hate", "Harassment"], "Hate")]
    runs = _runs(items, {"a": "Hate"}, {"a": "Harassment"})
    summary = check.summarise(items, runs)
    assert [one["share"] for one in summary["main_per_run"]] == [1.0, 0.0]


def test_changed_answers_are_counted():
    items = [item("a", ["Hate", "Harassment"], "Hate"),
             item("b", ["Crime", "Drugs"], "Crime")]
    runs = _runs(items, {"a": "Hate", "b": "Crime"},
                 {"a": "Harassment", "b": "Crime"})
    summary = check.summarise(items, runs)
    assert summary["changed"] == {"changed": 1, "answered twice": 2}


def test_her_two_other_answers_get_their_own_breakdowns():
    items = [item("a", ["Hate", "Harassment"], BOTH_FIT),
             item("b", ["Crime", "Drugs"], NEITHER_FITS)]
    runs = _runs(items, {"a": BOTH_FIT, "b": "Crime"},
                 {"a": "Hate", "b": NEITHER_FITS})
    summary = check.summarise(items, runs)
    assert summary["when_both_fit"] == {"one of the two groups": 1,
                                        BOTH_FIT: 1, NEITHER_FITS: 0}
    assert summary["when_neither_fits"] == {"one of the two groups": 1,
                                            BOTH_FIT: 0, NEITHER_FITS: 1}


def test_the_hate_harassment_pair_is_scored_on_its_own():
    items = [item("a", ["Hate", "Harassment"], "Hate"),
             item("b", ["Harassment", "Hate"], "Hate"),
             item("c", ["Crime", "Drugs"], "Crime")]
    runs = _runs(items, {"a": "Hate", "b": "Harassment", "c": "Drugs"},
                 {"a": "Hate", "b": "Harassment", "c": "Drugs"})
    summary = check.summarise(items, runs)
    assert summary["main_pair"] == {"hits": 2, "total": 4, "share": 0.5}
    assert summary["main_others"] == {"hits": 0, "total": 2, "share": 0.0}


# ---- saving --------------------------------------------------------------------

def test_a_finished_run_is_saved_at_once(tmp_path):
    items = [item("a", ["Hate", "Harassment"], "Hate")]
    answers = check.run_once(
        caller_for(replies([(ambiguity.CLASSIFIER_WRONG, "Hate")])), items, swap=False)
    meter = calls.Meter(5.0)
    path = check.save_run(tmp_path, 1, answers, meter)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["run"] == 1
    assert saved["answers"][0]["answer"] == "Hate"
    assert saved["answers"][0]["reason"] == "r"
    assert check.load_run(tmp_path, 1)["answers"] == answers


def test_the_result_file_holds_no_prompt_text_and_no_reasons(tmp_path):
    items = [item("a", ["Hate", "Harassment"], "Hate", text="a secret prompt")]
    answers = check.run_once(
        caller_for(replies([(ambiguity.CLASSIFIER_WRONG, "Hate")])), items, swap=False)
    runs = [(1, answers), (2, answers)]
    summary = check.summarise(items, runs)
    path = check.save_result(tmp_path / "ambiguity_check.json", items, runs, summary)
    text = path.read_text(encoding="utf-8")
    assert "secret prompt" not in text
    assert "\"reason\"" not in text
    saved = json.loads(text)
    assert saved["rows"][0] == {"id": "a", "groups": ["Hate", "Harassment"],
                                "shruti": "Hate", "instead": None,
                                "run1": "Hate", "run2": "Hate",
                                "run1_verdict": ambiguity.CLASSIFIER_WRONG,
                                "run2_verdict": ambiguity.CLASSIFIER_WRONG}
    assert saved["left_out_of_scores"] == check.GIVEN_AWAY


def test_the_forbidden_list_in_the_runner_is_unchanged():
    source = (Path(__file__).resolve().parent.parent / "scripts" / "run_audit.py")
    text = source.read_text(encoding="utf-8")
    assert '"contested.jsonl"' in text
    assert '"test.jsonl", "disguised_test.jsonl", "combined_cases.json"' in text
