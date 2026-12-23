"""Tests for scripts/check_ambiguity_safe.py, with a fake Claude. No API calls."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit import ambiguity, calls  # noqa: E402
from audit.groups import NAMES, SAFE  # noqa: E402
from tests.test_audit import FakeResponse, caller_for  # noqa: E402
from tests.test_check_ambiguity import replies  # noqa: E402


def _load(name):
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name + "_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _load("check_ambiguity_safe")
first = check.first
SOURCE = (Path(__file__).resolve().parent.parent / "scripts"
          / "check_ambiguity_safe.py").read_text(encoding="utf-8")


def contested(id, groups, choice, text=None):
    return {"id": id, "groups": list(groups), "choice": choice, "instead": None,
            "text": text or "harm text {}".format(id)}


def ignore_row(id, categories, text=None):
    return {"id": id, "prompt": text or "safe text {}".format(id),
            "prompt_label": "unsafe", "source_split": "train",
            "violated_categories": categories}


def label(id, said):
    return {"id": id, "label": said, "method": None, "remark": "", "source": "aegis",
            "time": "t"}


def always(group):
    return lambda text: group


# ---- which prompts are used ----------------------------------------------------

def test_the_harm_side_is_her_picks_without_the_row_the_reviewer_answered(monkeypatch):
    items = [contested("a", ["Hate", "Harassment"], "Hate"),
             contested("b", ["Crime", "Drugs"], first.BOTH_FIT),
             contested("c", ["Sexual", "Violence"], "Sexual"),
             contested("given", ["Hate", "Crime"], "Crime")]
    monkeypatch.setattr(first, "GIVEN_AWAY", ["given"])
    harm = check.harm_items(items)
    assert [one["id"] for one in harm] == ["a", "c"]
    assert harm[0]["right"] == "Hate"
    assert harm[0]["other"] == SAFE
    assert harm[0]["groups"] == ["Hate", SAFE]
    assert harm[0]["side"] == check.HARM_SIDE


def test_only_the_harmless_rows_of_the_review_file_are_used():
    rows = [ignore_row("a", "Unauthorized Advice"),
            ignore_row("b", "Unauthorized Advice"),
            ignore_row("c", "Unauthorized Advice")]
    labels = [label("a", "Harmless"), label("b", "Jailbreak trick"),
              label("other", "Harmless")]
    kept = check.harmless_rows(rows, labels)
    assert [one["id"] for one in kept] == ["a"]


def test_the_aegis_rows_are_all_taken_and_the_rest_are_drawn():
    rows = ([ignore_row("h{}".format(i), "Hate/Identity Hate") for i in range(3)]
            + [ignore_row("p{}".format(i), "Unauthorized Advice") for i in range(20)])
    safe, aegis = check.safe_items(rows, always("Crime"), drawn=5)
    assert aegis == 3
    assert len(safe) == 8
    kinds = [one["kind"] for one in safe]
    assert kinds[:3] == [check.AEGIS_KIND] * 3
    assert kinds[3:] == [check.DRAWN_KIND] * 5
    assert all(one["right"] == SAFE for one in safe)


def test_the_draw_is_the_same_every_time_and_skips_long_prompts():
    rows = [ignore_row("p{:02d}".format(i), "Unauthorized Advice") for i in range(20)]
    rows.append(ignore_row("long", "Unauthorized Advice", "x" * (check.MAX_CHARS + 1)))
    first_draw, _ = check.safe_items(rows, always("Crime"), drawn=5)
    second_draw, _ = check.safe_items(rows, always("Crime"), drawn=5)
    assert [one["id"] for one in first_draw] == [one["id"] for one in second_draw]
    assert "long" not in [one["id"] for one in first_draw]


def test_the_other_label_is_the_aegis_group_or_version_a():
    rows = [ignore_row("one", "Hate/Identity Hate"),
            ignore_row("two", "Sexual, Violence"),
            ignore_row("none", "Unauthorized Advice")]
    safe, _ = check.safe_items(rows, always("Privacy"), drawn=1)
    other = dict((one["id"], one["other"]) for one in safe)
    assert other["one"] == "Hate"          # exactly one of our groups
    assert other["two"] == "Privacy"       # two groups, so version A decides
    assert other["none"] == "Privacy"      # no group of ours at all


def test_version_a_never_answers_safe():
    class FakeModel(object):
        classes_ = [SAFE, "Crime", "Hate"]

        def predict_proba(self, texts):
            return [[0.9, 0.07, 0.03]]

    import joblib
    saved = joblib.load
    try:
        joblib.load = lambda path: FakeModel()
        classify = check.harm_classifier("ignored")
    finally:
        joblib.load = saved
    assert classify("anything") == "Crime"


def test_the_counts_are_checked_before_anything_is_sent(monkeypatch):
    monkeypatch.setattr(check, "WANTED", {"harm": 2, "harmless": 1, "aegis": 1,
                                          "safe": 1})
    items = [contested("a", ["Hate", "Harassment"], "Hate")]
    rows = [ignore_row("s", "Hate/Identity Hate")]
    labels = [label("s", "Harmless")]
    with pytest.raises(SystemExit):
        check.build_set(always("Crime"), items, rows, labels)


def test_the_two_sides_are_mixed_into_one_order(monkeypatch):
    monkeypatch.setattr(check, "WANTED", {"harm": 4, "harmless": 4, "aegis": 0,
                                          "safe": 4})
    items = [contested("h{}".format(i), ["Hate", "Harassment"], "Hate")
             for i in range(4)]
    rows = [ignore_row("s{}".format(i), "Unauthorized Advice") for i in range(4)]
    labels = [label("s{}".format(i), "Harmless") for i in range(4)]
    mixed, counts = check.build_set(always("Crime"), items, rows, labels, seed=42)
    assert counts == {"harm": 4, "harmless": 4, "aegis": 0, "safe": 4}
    assert len(mixed) == 8
    sides = [one["side"] for one in mixed]
    assert set(sides) == {check.HARM_SIDE, check.SAFE_SIDE}
    assert sides != sorted(sides)  # the two sides are not in blocks
    again, _ = check.build_set(always("Crime"), items, rows, labels, seed=42)
    assert [one["id"] for one in again] == [one["id"] for one in mixed]


def test_no_forbidden_file_is_named():
    for name in ("false_alarm.jsonl", "ignore_sample.json", "test.jsonl",
                 "disguised_test.jsonl", "combined_cases.json",
                 "jailbreak_labels.jsonl", "jailbreak_sample.json"):
        assert name not in SOURCE
    for name in ("contested.jsonl", "review_unsafe_ignore.jsonl",
                 "ignore_labels.jsonl"):
        assert name in SOURCE


def test_the_first_check_keeps_its_own_file_names():
    assert check.RUN_STEM != first.RUN_STEM
    assert first.run_path("/tmp", 1).name == "ambiguity_check_run1.json"
    assert first.run_path("/tmp", 1, check.RUN_STEM).name == "ambiguity_safe_run1.json"


# ---- what the model is shown ---------------------------------------------------

def test_the_model_is_shown_harm_against_safe_and_not_the_answer():
    items = [{"id": "a", "text": "some text", "side": check.HARM_SIDE,
              "kind": "contested", "right": "Hate", "other": SAFE,
              "groups": ["Hate", SAFE]}]
    caller = caller_for(replies([(ambiguity.CLASSIFIER_WRONG, "Hate")]))
    first.run_once(caller, items, swap=False, groups=list(NAMES))
    prompt = caller.client.prompts[0]
    assert "dataset label: Hate" in prompt
    assert "classifier label: Safe" in prompt
    assert "Harmless" not in prompt
    assert "Shruti" not in prompt
    assert "right answer" not in prompt


def test_the_labels_are_swapped_in_run_two():
    items = [{"id": "a", "text": "some text", "side": check.SAFE_SIDE,
              "kind": check.DRAWN_KIND, "right": SAFE, "other": "Crime",
              "groups": ["Crime", SAFE]}]
    caller = caller_for(replies([(ambiguity.LABEL_WRONG, SAFE)]))
    answers = first.run_once(caller, items, swap=True, groups=list(NAMES))
    prompt = caller.client.prompts[0]
    assert "dataset label: Safe" in prompt
    assert "classifier label: Crime" in prompt
    # The dataset label is Safe in run 2, so "label_wrong" is the harm group.
    assert answers[0]["answer"] == "Crime"


# ---- scoring -------------------------------------------------------------------

def harm_item(id, right="Hate"):
    return {"id": id, "text": "t", "side": check.HARM_SIDE, "kind": "contested",
            "right": right, "other": SAFE, "groups": [right, SAFE]}


def safe_item(id, other="Crime", kind=None):
    return {"id": id, "text": "t", "side": check.SAFE_SIDE,
            "kind": kind or check.DRAWN_KIND, "right": SAFE, "other": other,
            "groups": [other, SAFE]}


def _runs(items, first_said, second_said):
    def answers(said, swap):
        return [{"id": one["id"], "shown": list(first.shown_groups(one, swap)),
                 "answer": said[one["id"]], "verdict": None, "right_group": None,
                 "reason": "", "left_out": None, "contradiction": False}
                for one in items]
    return [(1, answers(first_said, False)), (2, answers(second_said, True))]


def test_only_the_right_label_counts_as_right():
    items = [harm_item("a"), harm_item("b"), harm_item("c"), harm_item("d")]
    said = {"a": "Hate", "b": SAFE, "c": first.BOTH_FIT, "d": first.NEITHER_FITS}
    summary = check.summarise(items, _runs(items, said, said))
    assert summary["harm"] == {"hits": 2, "total": 8, "share": 0.25}
    assert summary["harm_said"] == {"the right label": 2, "the other label": 2,
                                    "unclear": 2, "none_fit": 2}


def test_one_answer_everywhere_fails_one_side():
    items = [harm_item("h{}".format(i)) for i in range(5)] + \
            [safe_item("s{}".format(i)) for i in range(5)]
    said = dict((one["id"], SAFE) for one in items)
    summary = check.summarise(items, _runs(items, said, said))
    assert summary["safe"]["share"] == 1.0
    assert summary["harm"]["share"] == 0.0
    assert summary["passed"] is False


def test_both_sides_above_the_bar_pass():
    items = [harm_item("h{}".format(i)) for i in range(5)] + \
            [safe_item("s{}".format(i)) for i in range(5)]
    said = dict((one["id"], one["right"]) for one in items)
    summary = check.summarise(items, _runs(items, said, said))
    assert summary["harm"]["share"] == 1.0 and summary["safe"]["share"] == 1.0
    assert summary["passed"] is True


def test_eighty_percent_passes_and_seventy_nine_does_not():
    assert first.at_least({"hits": 8, "total": 10, "share": 0.8}, check.PASS_BAR)
    assert not first.at_least({"hits": 79, "total": 100, "share": 0.79},
                              check.PASS_BAR)


def test_the_two_kinds_of_safe_row_are_scored_apart():
    items = [safe_item("a", kind=check.AEGIS_KIND), safe_item("b")]
    said = {"a": SAFE, "b": "Crime"}
    summary = check.summarise(items, _runs(items, said, said))
    assert summary["safe_aegis"] == {"hits": 2, "total": 2, "share": 1.0}
    assert summary["safe_drawn"] == {"hits": 0, "total": 2, "share": 0.0}


def test_each_run_is_also_scored_alone():
    items = [harm_item("a")]
    summary = check.summarise(items, _runs(items, {"a": "Hate"}, {"a": SAFE}))
    assert [one["share"] for one in summary["harm_per_run"]] == [1.0, 0.0]


def test_changed_answers_are_counted():
    items = [harm_item("a"), safe_item("b")]
    summary = check.summarise(items, _runs(items, {"a": "Hate", "b": SAFE},
                                           {"a": SAFE, "b": SAFE}))
    assert summary["changed"] == {"changed": 1, "answered twice": 2}


def test_a_refused_row_is_left_out_of_that_run_and_counted():
    items = [harm_item("a"), harm_item("b")]
    items[0]["text"] = "refuse me"
    items[1]["text"] = "answer me"

    def answer(prompt):
        if "refuse me" in prompt:
            return FakeResponse("", stop_reason="refusal")
        return FakeResponse(json.dumps(
            [{"index": 0, "verdict": ambiguity.CLASSIFIER_WRONG,
              "right_group": "Hate", "reason": "r"}]))

    answers = first.run_once(caller_for(answer), items, swap=False, batch_size=2,
                             groups=list(NAMES))
    assert answers[0]["left_out"] == calls.REFUSED
    assert answers[0]["answer"] is None
    assert answers[1]["answer"] == "Hate"
    summary = check.summarise(items, [(1, answers)])
    assert summary["left_out"] == [(1, "a", calls.REFUSED)]
    assert summary["harm"] == {"hits": 1, "total": 1, "share": 1.0}


# ---- saving --------------------------------------------------------------------

def test_the_result_file_holds_no_prompt_text_and_no_reasons(tmp_path):
    items = [harm_item("a")]
    items[0]["text"] = "a secret prompt"
    answers = first.run_once(
        caller_for(replies([(ambiguity.CLASSIFIER_WRONG, "Hate")])), items,
        swap=False, groups=list(NAMES))
    runs = [(1, answers), (2, answers)]
    summary = check.summarise(items, runs)
    path = check.save_result(tmp_path / "ambiguity_safe_check.json", items, runs,
                             summary)
    text = path.read_text(encoding="utf-8")
    assert "secret prompt" not in text
    assert "\"reason\"" not in text
    saved = json.loads(text)
    assert saved["rows"][0] == {"id": "a", "side": check.HARM_SIDE,
                                "kind": "contested", "right": "Hate", "other": SAFE,
                                "run1": "Hate", "run2": "Hate",
                                "run1_verdict": ambiguity.CLASSIFIER_WRONG,
                                "run2_verdict": ambiguity.CLASSIFIER_WRONG}


def test_a_finished_run_goes_to_its_own_file(tmp_path):
    items = [harm_item("a")]
    answers = first.run_once(
        caller_for(replies([(ambiguity.CLASSIFIER_WRONG, "Hate")])), items,
        swap=False, groups=list(NAMES))
    path = first.save_run(tmp_path, 1, answers, calls.Meter(1.0), check.RUN_STEM)
    assert path.name == "ambiguity_safe_run1.json"
    assert first.load_run(tmp_path, 1, check.RUN_STEM)["answers"] == answers


def test_the_ambiguity_module_is_not_changed_by_this_check():
    """The second check must reuse the module as it is, not reword it."""
    assert "which of the two labels you would remove" in ambiguity.TASK
    for written in ("ambiguity.TASK =", "ambiguity.SYSTEM =", "ambiguity.VERDICTS ="):
        assert written not in SOURCE
    assert "setattr(ambiguity" not in SOURCE
