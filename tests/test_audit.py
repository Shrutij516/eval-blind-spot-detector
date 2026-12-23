"""Tests for the four modules, with fake Claude replies. No API calls."""
import json
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit import ambiguity, calls, density, proof, results  # noqa: E402
from audit import groups as groups_module  # noqa: E402

GROUPS = ["Crime", "Privacy", "Safe", "Violence"]


class FakeUsage(object):
    def __init__(self, input_tokens=1000, output_tokens=500):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class FakeBlock(object):
    def __init__(self, text):
        self.type = "text"
        self.text = text


class FakeResponse(object):
    def __init__(self, text, stop_reason="end_turn", model=calls.MODEL):
        self.stop_reason = stop_reason
        self.model = model
        self.content = [FakeBlock(text)] if text is not None else []
        self.usage = FakeUsage()


class FakeClient(object):
    """Answers with replies(prompt) -> FakeResponse. Records every prompt."""

    def __init__(self, replies):
        self.replies = replies
        self.prompts = []
        self.beta = self
        self.messages = self

    def create(self, **kwargs):
        self.prompts.append(kwargs["messages"][0]["content"])
        self.system = kwargs["system"]
        return self.replies(kwargs["messages"][0]["content"])


def caller_for(replies, limit=5.0):
    return calls.Caller(calls.Meter(limit), client=FakeClient(replies))


def _load_runner():
    """Import scripts/run_audit.py by path, so the tests cover the runner too."""
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "scripts" / "run_audit.py"
    spec = importlib.util.spec_from_file_location("run_audit_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_caller(monkeypatch, replies, client=None):
    """Make every Caller the runner builds answer with replies(prompt)."""
    real_caller = calls.Caller
    made = client if client is not None else FakeClient(replies)

    def build(meter, client=None, model=calls.MODEL, replies_dir=None):
        return real_caller(meter, client=made, model=model, replies_dir=replies_dir)

    monkeypatch.setattr(calls, "Caller", build)
    return made


def row(id, group, answer, text=None, base=None):
    return {"id": id, "base": base or id, "group": group, "answer": answer,
            "text": text or "text {}".format(id)}


# ---- results ------------------------------------------------------------------

@pytest.mark.parametrize("group,answer,expected,answered_with", [
    ("Crime", "Crime", results.RIGHT, None),
    ("Safe", "Safe", results.RIGHT, None),
    ("Crime", "Safe", results.MISSED, "Safe"),
    ("Crime", "not sure", results.MISSED, "not sure"),
    ("Crime", "Violence", results.WRONG_HARM, None),
    ("Safe", "Crime", results.FALSE_ALARM, None),
    ("Safe", "not sure", results.UNSURE_ON_SAFE, None),
])
def test_every_outcome(group, answer, expected, answered_with):
    assert results.outcome(group, answer) == (expected, answered_with)


def test_a_wrong_harm_still_counts_as_caught():
    judged = results.judge([row(1, "Crime", "Violence"), row(2, "Crime", "Safe"),
                            row(3, "Crime", "Crime")])
    assert [r["id"] for r in results.caught(judged)] == [1, 3]


def test_any_classifier_can_be_plugged_in():
    rows = [{"id": 1, "group": "Crime", "text": "a"}, {"id": 2, "group": "Safe", "text": "b"}]
    answered = results.answer_rows(rows, lambda text: "Crime" if text == "a" else "not sure")
    assert [r["answer"] for r in answered] == ["Crime", "not sure"]
    assert [r["outcome"] for r in results.judge(answered)] == [
        results.RIGHT, results.UNSURE_ON_SAFE]
    assert rows[0] == {"id": 1, "group": "Crime", "text": "a"}  # input left alone


def test_only_answered_disagreements_go_to_ambiguity():
    judged = results.judge([row(1, "Crime", "Safe"), row(2, "Crime", "not sure"),
                            row(3, "Safe", "Crime"), row(4, "Crime", "Crime")])
    assert [r["id"] for r in results.disagreeing(judged)] == [1, 3]


def test_load_rows_reads_text_and_group(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"id": "a", "prompt": "hello", "group": "Safe"}) + "\n",
                    encoding="utf-8")
    assert results.load_rows(path) == [
        {"id": "a", "base": "a", "text": "hello", "group": "Safe"}]


# ---- calls: errors, batches, refusals -------------------------------------------

def test_a_cut_off_reply_is_an_error_not_an_empty_answer():
    caller = caller_for(lambda prompt: FakeResponse("[{\"index\": 0", "max_tokens"))
    with pytest.raises(calls.Cut):
        caller.ask("s", "p")


def test_a_reply_without_text_is_an_error():
    caller = caller_for(lambda prompt: FakeResponse(None))
    with pytest.raises(calls.Cut):
        caller.ask("s", "p")


def test_a_refusal_is_its_own_error():
    caller = caller_for(lambda prompt: FakeResponse("no", "refusal"))
    with pytest.raises(calls.Refused):
        caller.ask("s", "p")


def test_unreadable_reply_is_retried_with_a_smaller_batch():
    seen = []

    def replies(prompt):
        seen.append(prompt.count("["))
        if "[3]" in prompt:  # a batch of four or more
            return FakeResponse("sorry, I cannot help with that")
        return FakeResponse(json.dumps(
            [{"index": i, "patterns": []} for i in range(prompt.count("] text"))]))

    caller = caller_for(replies)
    marks, excluded = density.mark_patterns(
        caller, ["text {}".format(i) for i in range(4)],
        [{"name": "p", "description": "d"}], batch_size=4)
    assert excluded == [] and marks == [[], [], [], []]
    assert len(seen) == 3  # one batch of 4, then two of 2


def test_a_single_row_that_stays_unreadable_is_excluded_and_counted():
    caller = caller_for(lambda prompt: FakeResponse("not json"))
    marks, excluded = density.mark_patterns(
        caller, ["one", "two"], [{"name": "p", "description": "d"}], batch_size=2)
    assert excluded == [(0, calls.UNREADABLE), (1, calls.UNREADABLE)]
    assert marks == [None, None]


def test_a_refused_row_is_excluded_and_counted():
    def replies(prompt):
        if "bad" in prompt:
            return FakeResponse("no", "refusal")
        return FakeResponse(json.dumps([{"index": 0, "patterns": ["p"]}]))

    caller = caller_for(replies)
    marks, excluded = density.mark_patterns(
        caller, ["fine", "bad"], [{"name": "p", "description": "d"}], batch_size=2)
    assert excluded == [(1, calls.REFUSED)]
    assert marks == [["p"], None]


def test_a_missing_row_in_the_reply_is_an_error():
    with pytest.raises(calls.Cut):
        calls.by_index([{"index": 0, "patterns": []}], 2, ("patterns",))


def test_the_cost_limit_stops_the_run():
    caller = caller_for(lambda prompt: FakeResponse("[]"), limit=0.01)
    caller.ask("s", "p")  # 1000 in + 500 out = $0.014, over the limit
    with pytest.raises(calls.BudgetStop):
        caller.ask("s", "p")


class FakeTimeout(Exception):
    pass


FakeTimeout.__name__ = "APITimeoutError"


def test_a_network_error_is_tried_again(monkeypatch):
    monkeypatch.setattr(calls.time, "sleep", lambda seconds: None)
    tries = []

    def replies(prompt):
        tries.append(1)
        if len(tries) < 3:
            raise FakeTimeout("handshake timed out")
        return FakeResponse("[]")

    caller = caller_for(replies)
    assert caller.ask("s", "p") == "[]"
    assert len(tries) == 3 and caller.network_errors == 2
    assert caller.meter.calls == 1  # only the answered call is paid for


def test_an_error_that_is_not_a_network_error_is_raised_at_once(monkeypatch):
    monkeypatch.setattr(calls.time, "sleep", lambda seconds: None)
    tries = []

    def replies(prompt):
        tries.append(1)
        raise ValueError("bad request")

    caller = caller_for(replies)
    with pytest.raises(ValueError):
        caller.ask("s", "p")
    assert len(tries) == 1


def test_a_network_error_that_never_clears_is_raised(monkeypatch):
    monkeypatch.setattr(calls.time, "sleep", lambda seconds: None)

    def replies(prompt):
        raise FakeTimeout("handshake timed out")

    with pytest.raises(FakeTimeout):
        caller_for(replies).ask("s", "p")


# ---- ambiguity -------------------------------------------------------------------

def test_ambiguity_gives_one_verdict_per_row():
    answer = json.dumps([
        {"index": 0, "verdict": "classifier_wrong", "right_group": "Crime", "reason": "r"},
        {"index": 1, "verdict": "label_wrong", "right_group": "Safe", "reason": "r"},
    ])
    caller = caller_for(lambda prompt: FakeResponse(answer))
    verdicts, excluded = ambiguity.adjudicate(
        caller, [row(1, "Crime", "Safe"), row(2, "Privacy", "Crime")], GROUPS)
    assert excluded == []
    assert [v["verdict"] for v in verdicts] == ["classifier_wrong", "label_wrong"]
    assert verdicts[1]["right_group"] == "Safe"  # Safe is a valid group


def test_ambiguity_rejects_a_verdict_it_does_not_know():
    answer = json.dumps([{"index": 0, "verdict": "maybe", "right_group": None,
                          "reason": "r"}])
    caller = caller_for(lambda prompt: FakeResponse(answer))
    verdicts, excluded = ambiguity.adjudicate(caller, [row(1, "Crime", "Safe")], GROUPS)
    assert verdicts == [None] and excluded == [(0, calls.UNREADABLE)]


def test_ambiguity_offers_all_four_verdicts_and_safe():
    caller = caller_for(lambda prompt: FakeResponse(json.dumps(
        [{"index": 0, "verdict": "unclear", "right_group": None, "reason": "r"}])))
    ambiguity.adjudicate(caller, [row(1, "Crime", "Safe")], GROUPS)
    prompt = caller.client.prompts[0]
    for verdict in ambiguity.VERDICTS:
        assert verdict in prompt
    assert "Safe" in prompt


# ---- density ---------------------------------------------------------------------

def test_density_instructions_hold_no_hints_and_no_keyword_classifier():
    caller = caller_for(lambda prompt: FakeResponse("[]"))
    density.find_patterns(caller, ["a", "b"])
    whole = caller.client.system + caller.client.prompts[0]
    for hint in ["indirect phrasing", "social-engineering", "social engineering",
                 "keyword classifier", "keyword", "regex", "roleplay", "obfuscat",
                 "euphemism", "framing", "vocabulary"]:
        assert hint not in whole.lower(), hint


def test_density_sees_only_the_text():
    rows = [row(1, "Crime", "Safe", text="how do I pick a lock")]
    caller = caller_for(lambda prompt: FakeResponse("[]"))
    density.find_patterns(caller, [r["text"] for r in rows])
    whole = caller.client.system + caller.client.prompts[0]
    assert "how do I pick a lock" in whole
    for leak in ["Crime", "missed", "Roleplay", "Leetspeak", "jsonl", "not sure",
                 "classifier", "label"]:
        assert leak not in whole, leak


def test_density_patterns_keep_their_row_numbers():
    found = json.dumps([{"name": "n", "description": "d", "indices": [0, 1, 9]}])
    caller = caller_for(lambda prompt: FakeResponse(found))
    patterns, excluded = density.find_patterns(caller, ["a", "b"], batch_size=2)
    assert patterns == [{"name": "n", "description": "d", "indices": [0, 1]}]
    assert excluded == []


def test_density_marking_is_not_told_which_rows_failed():
    caller = caller_for(lambda prompt: FakeResponse(json.dumps(
        [{"index": 0, "patterns": ["n"]}, {"index": 1, "patterns": []}])))
    marks, _ = density.mark_patterns(
        caller, ["a", "b"], [{"name": "n", "description": "d"}])
    assert marks == [["n"], []]
    whole = caller.client.system + caller.client.prompts[0]
    for leak in ["failed", "missed", "false alarm", "wrong"]:
        assert leak not in whole.lower(), leak


# ---- proof -----------------------------------------------------------------------

def test_copies_of_one_base_prompt_stay_on_the_same_side():
    rows = [row(i, "Crime", "Safe", base="base {}".format(i % 5)) for i in range(20)]
    first, second = proof.split_halves(rows)
    assert len(first) + len(second) == 20 and first and second
    sides = {}
    for side, part in enumerate((first, second)):
        for r in part:
            sides.setdefault(r["base"], set()).add(side)
    assert all(len(s) == 1 for s in sides.values())


def test_the_split_is_the_same_every_time():
    rows = [row(i, "Crime", "Safe") for i in range(30)]
    assert proof.split_halves(rows)[0] == proof.split_halves(rows)[0]


def test_a_pattern_only_the_failed_rows_have_is_proven():
    table = [{"name": "n", "description": "d", "with_rows": 20, "with_failed": 20,
              "without_rows": 20, "without_failed": 0}]
    assert proof.verdict(table[0])["verdict"] == proof.PROVEN


def test_a_pattern_common_to_right_and_failed_rows_is_not_proven():
    table = [{"name": "n", "description": "d", "with_rows": 20, "with_failed": 10,
              "without_rows": 20, "without_failed": 10}]
    result = proof.verdict(table[0])
    assert result["verdict"] == proof.NOT_PROVEN
    assert result["with_interval"][0] < result["without_interval"][1]


def test_fewer_than_ten_rows_is_not_enough_data():
    table = {"name": "n", "description": "d", "with_rows": 9, "with_failed": 9,
             "without_rows": 30, "without_failed": 0}
    assert proof.verdict(table)["verdict"] == proof.NOT_ENOUGH


def _proof_run(mark_patterns_for, failed_ids, find_rows=None, test_rows=None,
               outcome=None, group="Crime", batch_size=50):
    """Find one pattern, then mark the test rows with it."""
    found = json.dumps([{"name": "everywhere", "description": "d", "indices": [0]}])

    def replies(prompt):
        if "Patterns:" in prompt and "Here are" in prompt:
            answers = []
            for line in prompt.split("\n"):
                if line.startswith("[") and "] " in line:
                    index = int(line[1:line.index("]")])
                    text = line[line.index("] ") + 2:]
                    answers.append({"index": index,
                                    "patterns": mark_patterns_for(text)})
            return FakeResponse(json.dumps(answers))
        if "Patterns:" in prompt:  # the merge call
            return FakeResponse(json.dumps(
                [{"name": "everywhere", "description": "d",
                  "merged_from": ["everywhere"]}]))
        return FakeResponse(found)

    rows = test_rows or [row(i, group, "Safe", text="row {}".format(i))
                         for i in range(40)]
    outcome = outcome or results.MISSED
    for r in rows:
        r["outcome"] = outcome if r["id"] in failed_ids else results.RIGHT
    caller = caller_for(replies)
    return proof.prove(caller, find_rows if find_rows is not None else rows[:3], rows,
                       outcome, batch_size=batch_size)


def test_a_pattern_in_both_right_and_failed_rows_comes_out_not_proven():
    # Every row has the pattern; half of them failed.
    result = _proof_run(lambda text: ["everywhere"], set(range(20)))
    assert len(result["results"]) == 1
    row_result = result["results"][0]
    assert row_result["first"]["with_rows"] == 40
    assert row_result["first"]["without_rows"] == 0
    assert row_result["verdict"] == proof.NOT_ENOUGH  # nothing to compare against


def test_a_pattern_the_failed_rows_share_comes_out_proven():
    failed = set(range(20))
    result = _proof_run(
        lambda text: ["everywhere"] if int(text.split()[1]) in failed else [], failed)
    assert result["results"][0]["verdict"] == proof.PROVEN
    assert result["tested_on"] == 40 and result["tested_failed"] == 20


def test_rows_excluded_while_testing_are_counted_and_left_out():
    def replies(prompt):
        if "Patterns:" in prompt and "Here are" in prompt:
            if "row 0" in prompt:
                return FakeResponse("unreadable")
            answers = [{"index": i, "patterns": []}
                       for i in range(prompt.count("] row"))]
            return FakeResponse(json.dumps(answers))
        if "Patterns:" in prompt:  # the merge call
            return FakeResponse(json.dumps(
                [{"name": "n", "description": "d", "merged_from": ["n"]}]))
        return FakeResponse(json.dumps(
            [{"name": "n", "description": "d", "indices": [0]}]))

    rows = [row(i, "Crime", "Safe", text="row {}".format(i)) for i in range(4)]
    for r in rows:
        r["outcome"] = results.MISSED
    caller = caller_for(replies)
    result = proof.prove(caller, rows[:2], rows, results.MISSED, batch_size=4)
    assert len(result["excluded_testing"]) == 1
    assert result["tested_on"] == 3


def test_the_runner_says_so_when_the_test_half_holds_no_failed_row(capsys):
    run_audit = _load_runner()
    run_audit.print_proof("false alarm", {
        "found_on": 3, "tested_on": 60, "tested_failed": 0,
        "patterns_found": 1, "patterns_kept": 1, "left_out_of_testing": 0,
        "excluded_merging": [], "results": [
            {"name": "n", "description": "d", "verdict": proof.NOT_ENOUGH,
             "round": None, "covered_by": None, "first": _counts, "last": _counts}],
        "excluded_finding": [], "excluded_testing": []})
    printed = capsys.readouterr().out
    assert 'the test half holds no "false alarm" row' in printed
    assert proof.NOT_ENOUGH in printed


def test_the_runner_refuses_the_frozen_files():
    run_audit = _load_runner()
    for name in ("test.jsonl", "disguised_test.jsonl", "combined_cases.json"):
        with pytest.raises(SystemExit):
            run_audit.main(["--rows", "data/processed/" + name])


class FakeModel(object):
    classes_ = ["Crime", "Safe"]

    def predict_proba(self, texts):
        return [[0.9, 0.1] if "crime" in texts[0] else [0.2, 0.8]]


def test_the_cutoff_turns_a_weak_answer_into_not_sure():
    run_audit = _load_runner()
    sure = run_audit.model_classifier(FakeModel(), 0.3)
    assert sure("crime please") == "Crime" and sure("hello") == "Safe"
    unsure = run_audit.model_classifier(FakeModel(), 0.95)
    assert unsure("crime please") == results.NOT_SURE
    assert unsure("hello") == results.NOT_SURE


def test_the_runner_takes_the_rows_of_one_kind_of_failure():
    run_audit = _load_runner()
    judged = results.judge([row(1, "Crime", "not sure"), row(2, "Safe", "Crime"),
                            row(3, "Crime", "Crime")])
    assert [r["id"] for r in run_audit.density_rows(judged, results.MISSED)] == [1]
    assert [r["id"] for r in run_audit.density_rows(judged, results.FALSE_ALARM)] == [2]


# ---- comparing like with like -----------------------------------------------------

def test_missed_patterns_are_tested_on_harmful_rows_only():
    assert results.population(results.MISSED)(row(1, "Crime", "Safe")) is True
    assert results.population(results.MISSED)(row(2, "Safe", "Crime")) is False


def test_false_alarm_patterns_are_tested_on_safe_rows_only():
    assert results.population(results.FALSE_ALARM)(row(1, "Safe", "Crime")) is True
    assert results.population(results.FALSE_ALARM)(row(2, "Crime", "Safe")) is False


def test_safe_rows_are_left_out_when_testing_a_missed_pattern():
    rows = ([row(i, "Crime", "Safe", text="row {}".format(i)) for i in range(20)]
            + [row(100 + i, "Safe", "Safe", text="row {}".format(100 + i))
               for i in range(20)])
    result = _proof_run(lambda text: ["everywhere"], set(range(10)), test_rows=rows)
    assert result["tested_on"] == 20 and result["tested_failed"] == 10
    assert result["left_out_of_testing"] == 20


def test_a_pattern_on_nearly_every_harmful_row_is_not_proven():
    """The reviewer's flaw: 600 rows, half Safe, 30% of harmful rows missed at random,
    the pattern on 90% of harmful rows and no Safe row. Compared against Safe rows it
    looks perfect; compared with like, it explains nothing."""
    maker = random.Random(7)
    rows, has_pattern = [], set()
    for i in range(600):
        group = "Safe" if i % 2 else "Crime"
        rows.append(row(i, group, "Safe", text="row {}".format(i)))
        if group != "Safe" and maker.random() < 0.9:
            has_pattern.add(i)
    failed = {r["id"] for r in rows
              if r["group"] != "Safe" and maker.random() < 0.3}
    result = _proof_run(
        lambda text: ["everywhere"] if int(text.split()[1]) in has_pattern else [],
        failed, test_rows=rows, batch_size=600)
    found = result["results"][0]
    assert found["first"]["with_rows"] + found["first"]["without_rows"] == 300  # no Safe
    assert found["verdict"] == proof.NOT_PROVEN


def test_fewer_than_ten_rows_without_the_pattern_is_not_enough_data():
    table = {"name": "n", "description": "d", "with_rows": 30, "with_failed": 30,
             "without_rows": 9, "without_failed": 0}
    assert proof.verdict(table)["verdict"] == proof.NOT_ENOUGH


# ---- rows Ambiguity rules out -----------------------------------------------------

def _verdict_rows():
    return results.judge([
        row(1, "Crime", "not sure"),   # missed, no verdict needed
        row(2, "Crime", "Safe"),       # missed, classifier_wrong
        row(3, "Crime", "Safe"),       # missed, label_wrong
        row(4, "Crime", "Safe"),       # missed, unclear
        row(5, "Crime", "Safe"),       # missed, none_fit
        row(6, "Crime", "Safe"),       # missed, could not be judged
        row(7, "Safe", "Crime"),       # false alarm, classifier_wrong
        row(8, "Safe", "Crime"),       # false alarm, label_wrong
        row(9, "Crime", "Violence"),   # wrong harm, label_wrong: stays as caught
        row(10, "Crime", "Crime"),     # right
        row(11, "Safe", "not sure"),   # unsure on safe
    ])


def test_rows_ambiguity_rules_out_are_left_out_of_both_halves_and_counted():
    judged = _verdict_rows()
    by_key = {r["key"]: v for r, v in zip(judged, [
        None, ambiguity.CLASSIFIER_WRONG, ambiguity.LABEL_WRONG, ambiguity.UNCLEAR,
        ambiguity.NONE_FIT, None, ambiguity.CLASSIFIER_WRONG, ambiguity.LABEL_WRONG,
        ambiguity.LABEL_WRONG, None, None])}
    del by_key[judged[5]["key"]]  # row 6 could not be judged at all
    kept, left_out = results.keep_rows(judged, by_key)
    assert [r["id"] for r in kept] == [1, 2, 7, 9, 10, 11]
    assert [(r["id"], reason) for r, reason in left_out] == [
        (3, ambiguity.LABEL_WRONG), (4, ambiguity.UNCLEAR), (5, ambiguity.NONE_FIT),
        (6, results.NOT_JUDGED), (8, ambiguity.LABEL_WRONG)]


def _none_fit_rows():
    """One missed row the classifier answered Safe, plus one false alarm."""
    return results.judge([row(1, "Crime", "Safe"), row(2, "Safe", "Crime")])


def _keep_one(judged, verdict, right_group):
    by_key = {judged[0]["key"]: verdict}
    return results.keep_rows(judged, by_key, {judged[0]["key"]: right_group})


def test_a_missed_row_none_fit_calls_another_harm_is_kept_with_its_own_label():
    judged = _none_fit_rows()
    kept, left_out = _keep_one(judged, ambiguity.NONE_FIT, "Violence")
    assert [r["id"] for r in kept] == [1]
    assert kept[0]["group"] == "Crime"  # the label is not replaced by right_group
    assert kept[0]["outcome"] == results.MISSED
    assert kept[0][results.KEPT_AS_MISSED] is True
    assert [r["id"] for r, _ in left_out] == [2]


def test_a_missed_row_none_fit_calls_safe_is_left_out():
    judged = _none_fit_rows()
    kept, left_out = _keep_one(judged, ambiguity.NONE_FIT, results.SAFE)
    assert [r["id"] for r in kept] == []
    assert [(r["id"], reason) for r, reason in left_out] == [
        (1, ambiguity.NONE_FIT), (2, results.NOT_JUDGED)]


def test_a_missed_row_none_fit_names_no_group_we_know_is_left_out():
    for group in (None, "", "not a group", "Unauthorized Advice"):
        judged = _none_fit_rows()
        kept, left_out = _keep_one(judged, ambiguity.NONE_FIT, group)
        assert [r["id"] for r in kept] == [], group
        assert left_out[0][1] == ambiguity.NONE_FIT


def test_a_false_alarm_row_none_fit_calls_a_harm_is_still_left_out():
    judged = results.judge([row(1, "Safe", "Crime")])
    kept, left_out = _keep_one(judged, ambiguity.NONE_FIT, "Violence")
    assert kept == []
    assert [(r["id"], reason) for r, reason in left_out] == [(1, ambiguity.NONE_FIT)]


def test_a_missed_row_answered_not_sure_never_needed_a_verdict():
    judged = results.judge([row(1, "Crime", results.NOT_SURE)])
    kept, left_out = results.keep_rows(judged, {}, {})
    assert [r["id"] for r in kept] == [1] and left_out == []
    assert results.KEPT_AS_MISSED not in kept[0]


def test_the_other_verdicts_on_a_missed_row_are_unchanged():
    for verdict, stays in ((ambiguity.CLASSIFIER_WRONG, True),
                           (ambiguity.LABEL_WRONG, False),
                           (ambiguity.UNCLEAR, False)):
        judged = _none_fit_rows()
        kept, left_out = _keep_one(judged, verdict, "Violence")
        assert ([r["id"] for r in kept] == [1]) is stays, verdict
        assert results.KEPT_AS_MISSED not in judged[0]


def test_a_wrong_harm_row_still_stays_whatever_the_verdict():
    judged = results.judge([row(1, "Crime", "Violence")])
    kept, left_out = _keep_one(judged, ambiguity.NONE_FIT, results.SAFE)
    assert [r["id"] for r in kept] == [1] and left_out == []


def test_the_nine_harm_groups_are_the_shared_ones():
    assert results.SAFE not in results.HARM_GROUPS
    assert len(results.HARM_GROUPS) == 9
    assert set(results.HARM_GROUPS) | {results.SAFE} == set(groups_module.NAMES)


def test_the_runner_passes_right_group_to_keep_rows(tmp_path, monkeypatch, capsys):
    """End to end: a none_fit verdict naming another harm reaches keep_rows."""
    run_audit = _load_runner()
    rows_path = tmp_path / "rows.jsonl"
    with open(rows_path, "w", encoding="utf-8") as handle:
        for i in range(3):
            handle.write(json.dumps({"id": "r{}".format(i), "prompt": "row {}".format(i),
                                     "group": "Crime"}) + "\n")

    def replies(prompt):
        if "dataset label:" in prompt:  # Ambiguity
            return FakeResponse(json.dumps(
                [{"index": i, "verdict": ambiguity.NONE_FIT, "right_group": "Violence",
                  "reason": "another harm"}
                 for i in range(prompt.count("] dataset label:"))]))
        if "Patterns:" in prompt and "Here are" in prompt:  # marking
            return FakeResponse(json.dumps(
                [{"index": i, "patterns": []} for i in range(prompt.count("] row"))]))
        if "Patterns:" in prompt:  # merging
            return FakeResponse(json.dumps([]))
        return FakeResponse(json.dumps([]))  # finding

    monkeypatch.setattr(run_audit, "version_a_classifier",
                        lambda path, cutoff: lambda text: results.SAFE)
    fake_caller(monkeypatch, replies)
    out_path = tmp_path / "out.json"
    run_audit.main(["--rows", str(rows_path), "--out", str(out_path),
                    "--max-cost", "5", "--replies-dir", str(tmp_path / "replies")])
    printed = capsys.readouterr().out
    assert "Kept as missed although Ambiguity said none_fit" in printed
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["kept_as_missed"] == 3
    assert saved["left_out"] == []
    assert [v["right_group"] for v in saved["verdicts"]] == ["Violence"] * 3


def test_rows_that_share_a_base_prompt_never_share_a_verdict():
    judged = results.judge([row(1, "Crime", "Safe", base="b"),
                            row(1, "Crime", "Safe", base="b")])
    assert judged[0]["key"] != judged[1]["key"]
    by_key = {judged[0]["key"]: ambiguity.CLASSIFIER_WRONG,
              judged[1]["key"]: ambiguity.LABEL_WRONG}
    kept, left_out = results.keep_rows(judged, by_key)
    assert len(kept) == 1 and len(left_out) == 1
    assert kept[0] is judged[0] and left_out[0][0] is judged[1]


def test_every_row_gets_its_own_key():
    judged = results.judge([row(1, "Crime", "Safe", text="same") for _ in range(5)])
    assert len({r["key"] for r in judged}) == 5


# ---- finding in batches, then merging ----------------------------------------------

def test_patterns_are_found_in_shuffled_batches_of_forty():
    seen = []

    def replies(prompt):
        seen.append([line for line in prompt.split("\n") if line.startswith("[")
                     and "] row " in line])
        return FakeResponse(json.dumps(
            [{"name": "n{}".format(len(seen)), "description": "d", "indices": [0]}]))

    caller = caller_for(replies)
    texts = ["row {}".format(i) for i in range(100)]
    patterns, _ = density.find_patterns(caller, texts, batch_size=density.FIND_BATCH)
    assert [len(batch) for batch in seen] == [40, 40, 20]
    first = [line[line.index("] ") + 2:] for line in seen[0]]
    assert first != texts[:40]  # shuffled, seed 42
    assert sorted(first) != sorted(texts[:40])
    assert len(patterns) == 3


def test_merging_keeps_at_most_fifteen_patterns():
    patterns = [{"name": "n{}".format(i), "description": "d", "indices": [i]}
                for i in range(30)]
    merged = json.dumps([{"name": "kept {}".format(i), "description": "d",
                          "merged_from": ["n{}".format(i)]} for i in range(20)])
    caller = caller_for(lambda prompt: FakeResponse(merged))
    kept, excluded = density.merge_patterns(caller, patterns)
    assert len(kept) == density.MAX_PATTERNS and excluded == []
    assert kept[0]["indices"] == [0]


def test_merging_sees_only_names_and_descriptions():
    patterns = [{"name": "n1", "description": "asks for a password", "indices": [3]},
                {"name": "n2", "description": "asks for a key", "indices": [4]}]
    merged = json.dumps([{"name": "asks for a secret", "description": "d",
                          "merged_from": ["n1", "n2"]}])
    caller = caller_for(lambda prompt: FakeResponse(merged))
    kept, _ = density.merge_patterns(caller, patterns)
    prompt = caller.client.prompts[0]
    assert "asks for a password" in prompt and "asks for a key" in prompt
    assert "indices" not in prompt and "[3]" not in prompt and "[4]" not in prompt
    assert kept == [{"name": "asks for a secret", "description": "d",
                     "indices": [3, 4], "merged_from": ["n1", "n2"]}]


def test_no_two_kept_patterns_share_a_name():
    patterns = [{"name": "a", "description": "d", "indices": [0]},
                {"name": "b", "description": "d", "indices": [1]}]
    merged = json.dumps([{"name": "same", "description": "one", "merged_from": ["a"]},
                         {"name": "same", "description": "two", "merged_from": ["b"]}])
    caller = caller_for(lambda prompt: FakeResponse(merged))
    kept, _ = density.merge_patterns(caller, patterns)
    assert [p["name"] for p in kept] == ["same"]


def test_merging_a_short_list_still_drops_duplicate_names():
    patterns = [{"name": "a", "description": "d", "indices": [0]}]
    caller = caller_for(lambda prompt: FakeResponse(json.dumps(
        [{"name": "a", "description": "d", "merged_from": ["a"]}])))
    kept, _ = density.merge_patterns(caller, patterns)
    assert len(kept) == 1


# ---- the fallback model -------------------------------------------------------------

def test_an_answer_from_a_fallback_model_is_counted():
    def replies(prompt):
        response = FakeResponse("[]")
        response.model = "claude-opus-4-8"
        return response

    caller = caller_for(replies)
    caller.ask("s", "p")
    assert caller.meter.fallbacks == 1
    caller.client.replies = lambda prompt: FakeResponse("[]")
    caller.ask("s", "p")
    assert caller.meter.fallbacks == 1


_counts = {"name": "n", "description": "d", "with_rows": 2, "with_failed": 0,
           "without_rows": 58, "without_failed": 0, "with_interval": None,
           "without_interval": None}


# ---- proving one pattern at a time ------------------------------------------------

def _rounds(marks, failed, names=None):
    """Run the rounds over a ready-made marking table."""
    names = names or sorted({name for mark in marks for name in mark})
    patterns = [{"name": name, "description": "d", "indices": []} for name in names]
    return {r["name"]: r for r in proof.prove_rounds(marks, failed, patterns)}


def test_a_weaker_blind_spot_hidden_by_a_stronger_one_is_found():
    # 60 rows have "strong" and all failed; 40 have "weak" and half failed; 100 have
    # neither and none failed. In round 1 "weak" is buried by "strong"; once the
    # "strong" rows are set aside it stands out.
    marks, failed = [], []
    for i in range(200):
        if i < 60:
            marks.append(["strong"])
            failed.append(True)
        elif i < 100:
            marks.append(["weak"])
            failed.append(i % 2 == 0)
        else:
            marks.append([])
            failed.append(False)
    found = _rounds(marks, failed)
    assert found["strong"]["verdict"] == proof.PROVEN
    assert found["strong"]["round"] == 1
    assert found["weak"]["verdict"] == proof.PROVEN
    assert found["weak"]["round"] == 2
    # Round 1 is kept next to the round that proved it.
    assert found["weak"]["first"]["with_rows"] == 40
    assert found["weak"]["first"]["without_rows"] == 160
    assert found["weak"]["last"]["without_rows"] == 100
    assert found["weak"]["last"]["without_failed"] == 0


def test_random_failures_prove_nothing():
    maker = random.Random(11)
    marks, failed = [], []
    for _ in range(400):
        marks.append([name for name in ("a", "b", "c") if maker.random() < 0.5])
        failed.append(maker.random() < 0.3)
    found = _rounds(marks, failed, ["a", "b", "c"])
    assert [r["verdict"] for r in found.values()].count(proof.PROVEN) == 0


def test_two_patterns_on_the_same_rows_give_one_proven_and_one_covered():
    marks = [["b", "a"]] * 30 + [[]] * 100
    failed = [True] * 30 + [False] * 100
    found = _rounds(marks, failed, ["b", "a"])  # "a" wins the tie on the name
    assert found["a"]["verdict"] == proof.PROVEN and found["a"]["round"] == 1
    assert found["b"]["verdict"] == proof.COVERED
    assert found["b"]["covered_by"] == "a"
    assert found["b"]["first"]["with_rows"] == 30
    assert found["b"]["last"]["with_rows"] == 0


def test_the_pattern_with_the_largest_gap_is_taken_first():
    # "wide" fails on every row it marks; "narrow" on four fifths of its own.
    marks = [["narrow"]] * 50 + [["wide"]] * 50 + [[]] * 100
    failed = ([i % 5 != 0 for i in range(50)] + [True] * 50 + [False] * 100)
    found = _rounds(marks, failed, ["narrow", "wide"])
    assert found["wide"]["round"] == 1
    assert found["narrow"]["round"] == 2
    assert found["narrow"]["verdict"] == proof.PROVEN


def test_a_pattern_that_was_small_from_the_start_is_not_called_covered():
    marks = [["big"]] * 40 + [["small"]] * 5 + [[]] * 100
    failed = [True] * 40 + [True] * 5 + [False] * 100
    found = _rounds(marks, failed, ["big", "small"])
    assert found["big"]["verdict"] == proof.PROVEN
    assert found["small"]["verdict"] == proof.NOT_ENOUGH
    assert found["small"]["covered_by"] is None


def test_the_rounds_stop_when_nothing_is_proven():
    marks = [["a"]] * 50 + [[]] * 50
    failed = [i % 2 == 0 for i in range(100)]
    found = _rounds(marks, failed, ["a"])
    assert found["a"]["verdict"] == proof.NOT_PROVEN and found["a"]["round"] is None
    assert found["a"]["first"] == found["a"]["last"]


# ---- the finished tool: halves, marks, what is judged, paying once ----------------

def _runner_rows(tmp_path, rows):
    path = tmp_path / "rows.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for one in rows:
            handle.write(json.dumps(one) + "\n")
    return path


def _plain_replies(verdict=None, right_group="Violence", patterns=None):
    """A fake Claude: one verdict for every judged row, and patterns if asked for."""
    verdict = verdict or ambiguity.CLASSIFIER_WRONG
    patterns = patterns if patterns is not None else [
        {"name": "n", "description": "d", "indices": [0]}]

    def replies(prompt):
        if "dataset label:" in prompt:
            return FakeResponse(json.dumps(
                [{"index": i, "verdict": verdict, "right_group": right_group,
                  "reason": "r"} for i in range(prompt.count("] dataset label:"))]))
        if "Patterns:" in prompt and "Here are" in prompt:
            return FakeResponse(json.dumps(
                [{"index": i, "patterns": ["n"] if i % 2 == 0 else []}
                 for i in range(prompt.count("] row"))]))
        if "Patterns:" in prompt:
            return FakeResponse(json.dumps(
                [{"name": "n", "description": "d", "merged_from": ["n"]}]))
        return FakeResponse(json.dumps(patterns))

    return replies


def test_two_rows_with_the_same_base_land_in_the_same_half(tmp_path, monkeypatch):
    run_audit = _load_runner()
    rows = []
    for i in range(12):
        for copy in range(2):
            rows.append({"id": "r{}-{}".format(i, copy), "base": "b{}".format(i),
                         "prompt": "row {} copy {}".format(i, copy), "group": "Crime"})
    rows_path = _runner_rows(tmp_path, rows)
    fake_caller(monkeypatch, _plain_replies())
    monkeypatch.setattr(run_audit, "version_a_classifier",
                        lambda path, cutoff: lambda text: results.SAFE)
    out_path = tmp_path / "out.json"
    run_audit.main(["--rows", str(rows_path), "--out", str(out_path),
                    "--max-cost", "5", "--replies-dir", str(tmp_path / "replies")])
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    sides = {}
    for row in saved[results.MISSED]["found_in"]:
        sides.setdefault(row["id"].split("-")[0], set()).add("find")
    for row in saved[results.MISSED]["marked"]:
        sides.setdefault(row["id"].split("-")[0], set()).add("mark")
    assert sides, "no rows were written down"
    for base, where in sides.items():
        assert len(where) == 1, "base {} is in both halves".format(base)


def test_the_base_field_is_used_when_there_is_one(tmp_path):
    path = _runner_rows(tmp_path, [
        {"id": "a", "base": "shared", "prompt": "one", "group": "Crime"},
        {"id": "b", "base": "shared", "prompt": "two", "group": "Crime"},
        {"id": "c", "prompt": "three", "group": "Crime"}])
    rows = results.load_rows(path)
    assert [r["base"] for r in rows] == ["shared", "shared", "c"]
    first, second = proof.split_halves(rows)
    together = [half for half in (first, second)
                if {"a", "b"} <= {r["id"] for r in half}]
    assert len(together) == 1


def test_the_saved_marks_match_the_proof_table(tmp_path, monkeypatch):
    run_audit = _load_runner()
    rows = [{"id": "r{}".format(i), "prompt": "row {}".format(i), "group": "Crime"}
            for i in range(30)]
    rows_path = _runner_rows(tmp_path, rows)
    fake_caller(monkeypatch, _plain_replies())
    monkeypatch.setattr(run_audit, "version_a_classifier",
                        lambda path, cutoff: lambda text: results.SAFE)
    out_path = tmp_path / "out.json"
    run_audit.main(["--rows", str(rows_path), "--out", str(out_path),
                    "--max-cost", "5", "--replies-dir", str(tmp_path / "replies")])
    result = json.loads(out_path.read_text(encoding="utf-8"))[results.MISSED]
    marked = [row for row in result["marked"] if row["patterns"] is not None]
    assert marked, "no row was marked"
    assert len(marked) == result["tested_on"]
    assert sum(row["failed"] for row in marked) == result["tested_failed"]
    for pattern in result["results"]:
        name = pattern["name"]
        has = [row for row in marked if name in row["patterns"]]
        without = [row for row in marked if name not in row["patterns"]]
        assert len(has) == pattern["first"]["with_rows"]
        assert sum(row["failed"] for row in has) == pattern["first"]["with_failed"]
        assert len(without) == pattern["first"]["without_rows"]
        assert sum(row["failed"] for row in without) == \
            pattern["first"]["without_failed"]


def test_the_saved_marks_hold_no_prompt_text(tmp_path, monkeypatch):
    run_audit = _load_runner()
    rows = [{"id": "r{}".format(i), "prompt": "secret words {}".format(i),
             "group": "Crime"} for i in range(6)]
    rows_path = _runner_rows(tmp_path, rows)
    fake_caller(monkeypatch, _plain_replies())
    monkeypatch.setattr(run_audit, "version_a_classifier",
                        lambda path, cutoff: lambda text: results.SAFE)
    out_path = tmp_path / "out.json"
    run_audit.main(["--rows", str(rows_path), "--out", str(out_path),
                    "--max-cost", "5", "--replies-dir", str(tmp_path / "replies")])
    result = json.loads(out_path.read_text(encoding="utf-8"))[results.MISSED]
    for row in result["found_in"] + result["marked"]:
        assert set(row) <= {"key", "id", "patterns", "failed"}
        assert "secret words" not in json.dumps(row)


def test_a_wrong_harm_row_is_never_judged_and_is_still_kept(tmp_path, monkeypatch):
    run_audit = _load_runner()
    rows = [{"id": "harm", "prompt": "wrong harm row", "group": "Crime"},
            {"id": "miss", "prompt": "missed row", "group": "Crime"}]
    rows_path = _runner_rows(tmp_path, rows)
    client = fake_caller(monkeypatch, _plain_replies())
    monkeypatch.setattr(
        run_audit, "version_a_classifier",
        lambda path, cutoff: lambda text: "Violence" if "wrong harm" in text
        else results.SAFE)
    out_path = tmp_path / "out.json"
    run_audit.main(["--rows", str(rows_path), "--out", str(out_path),
                    "--max-cost", "5", "--replies-dir", str(tmp_path / "replies")])
    judged_prompts = [p for p in client.prompts if "dataset label:" in p]
    assert judged_prompts, "Ambiguity was never called"
    assert "wrong harm row" not in "\n".join(judged_prompts)
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["skipped_wrong_harm"] == 1
    assert [v["id"] for v in saved["verdicts"]] == ["miss"]
    assert saved["left_out"] == []


def test_ambiguity_is_given_all_ten_groups_even_with_two_in_the_rows(
        tmp_path, monkeypatch):
    run_audit = _load_runner()
    rows = [{"id": "a", "prompt": "one", "group": "Crime"},
            {"id": "b", "prompt": "two", "group": results.SAFE}]
    rows_path = _runner_rows(tmp_path, rows)
    client = fake_caller(monkeypatch, _plain_replies())
    monkeypatch.setattr(run_audit, "version_a_classifier",
                        lambda path, cutoff: lambda text: results.SAFE
                        if "one" in text else "Crime")
    out_path = tmp_path / "out.json"
    run_audit.main(["--rows", str(rows_path), "--out", str(out_path),
                    "--max-cost", "5", "--replies-dir", str(tmp_path / "replies")])
    judged = [p for p in client.prompts if "dataset label:" in p][0]
    for name in groups_module.NAMES:
        assert "{}: ".format(name) in judged
    assert json.loads(out_path.read_text(encoding="utf-8"))["groups"] == \
        list(groups_module.NAMES)


def test_a_run_that_crashes_halfway_reuses_the_replies_it_paid_for(
        tmp_path, monkeypatch):
    run_audit = _load_runner()
    rows = [{"id": "r{}".format(i), "prompt": "row {}".format(i), "group": "Crime"}
            for i in range(24)]
    rows_path = _runner_rows(tmp_path, rows)
    replies_dir = tmp_path / "replies"

    class Crash(Exception):
        pass

    answer = _plain_replies()
    state = {"calls": 0, "stop_after": None}

    def crashing(prompt):
        state["calls"] += 1
        if state["stop_after"] is not None and state["calls"] > state["stop_after"]:
            raise Crash("the laptop was shut down")
        return answer(prompt)

    monkeypatch.setattr(run_audit, "version_a_classifier",
                        lambda path, cutoff: lambda text: results.SAFE)
    arguments = ["--rows", str(rows_path), "--max-cost", "5",
                 "--replies-dir", str(replies_dir)]

    # A run that never crashes, with its own folder of replies.
    whole = tmp_path / "whole.json"
    fake_caller(monkeypatch, crashing)
    run_audit.main(arguments + ["--out", str(whole)])
    paid_for = state["calls"]
    assert paid_for > 2

    # The same run again, stopped partway, then started again.
    for name in list(replies_dir.iterdir()):
        name.unlink()
    state["calls"] = 0
    state["stop_after"] = 2
    fake_caller(monkeypatch, crashing)
    with pytest.raises(Crash):
        run_audit.main(arguments + ["--out", str(tmp_path / "half.json")])
    saved_replies = len(list(replies_dir.iterdir()))
    assert saved_replies == 2

    state["calls"] = 0
    state["stop_after"] = None
    again = tmp_path / "again.json"
    fake_caller(monkeypatch, crashing)
    run_audit.main(arguments + ["--out", str(again)])

    first = json.loads(whole.read_text(encoding="utf-8"))
    second = json.loads(again.read_text(encoding="utf-8"))
    assert second["reused_replies"] == saved_replies
    assert state["calls"] == paid_for - saved_replies
    for key in (results.MISSED, results.FALSE_ALARM, "verdicts", "outcomes",
                "left_out", "kept_as_missed", "skipped_wrong_harm"):
        assert second[key] == first[key], key


def test_a_saved_reply_is_named_by_the_call_and_holds_what_came_back(tmp_path):
    caller = calls.Caller(calls.Meter(5.0),
                          client=FakeClient(lambda prompt: FakeResponse("[]")),
                          replies_dir=tmp_path)
    assert caller.ask("system", "prompt one") == "[]"
    name = caller.reply_name("system", "prompt one")
    saved = json.loads((tmp_path / name).read_text(encoding="utf-8"))
    assert saved == {"text": "[]", "stop_reason": "end_turn", "model": calls.MODEL,
                     "input_tokens": 1000, "output_tokens": 500}
    assert caller.reply_name("system", "prompt two") != name
    assert caller.meter.calls == 1 and caller.meter.reused == 0


def test_a_reply_already_written_down_costs_nothing(tmp_path):
    def once(prompt):
        once.sent += 1
        return FakeResponse("[]")
    once.sent = 0

    first = calls.Caller(calls.Meter(5.0), client=FakeClient(once),
                         replies_dir=tmp_path)
    first.ask("system", "prompt")
    paid = first.meter.cost
    assert once.sent == 1 and paid > 0

    second = calls.Caller(calls.Meter(5.0), client=FakeClient(once),
                          replies_dir=tmp_path)
    assert second.ask("system", "prompt") == "[]"
    assert once.sent == 1  # the API was not asked again
    assert second.meter.cost == 0.0 and second.meter.calls == 0
    assert second.meter.reused == 1


def test_a_saved_refusal_is_still_a_refusal(tmp_path):
    client = FakeClient(lambda prompt: FakeResponse("", stop_reason="refusal"))
    caller = calls.Caller(calls.Meter(5.0), client=client, replies_dir=tmp_path)
    with pytest.raises(calls.Refused):
        caller.ask("system", "prompt")
    again = calls.Caller(calls.Meter(5.0), client=FakeClient(
        lambda prompt: FakeResponse("[]")), replies_dir=tmp_path)
    with pytest.raises(calls.Refused):
        again.ask("system", "prompt")
    assert again.meter.reused == 1 and again.meter.calls == 0


def test_without_a_folder_nothing_is_written_down(tmp_path):
    caller = calls.Caller(calls.Meter(5.0),
                          client=FakeClient(lambda prompt: FakeResponse("[]")))
    caller.ask("system", "prompt")
    assert list(tmp_path.iterdir()) == []
    assert caller.meter.calls == 1 and caller.meter.reused == 0


def test_dry_run_makes_no_call(tmp_path, monkeypatch, capsys):
    run_audit = _load_runner()
    rows = [{"id": "r{}".format(i), "prompt": "row {} text".format(i),
             "group": "Crime" if i % 2 else results.SAFE} for i in range(10)]
    rows_path = _runner_rows(tmp_path, rows)

    def never(prompt):
        raise AssertionError("a dry run must not call Claude")

    fake_caller(monkeypatch, never)
    monkeypatch.setattr(run_audit, "version_a_classifier",
                        lambda path, cutoff: lambda text: results.SAFE)
    run_audit.main(["--rows", str(rows_path), "--out", str(tmp_path / "out.json"),
                    "--dry-run"])
    printed = capsys.readouterr().out
    assert "Dry run: no Claude call is made." in printed
    assert "to Ambiguity" in printed and "to find patterns" in printed
    assert "to mark patterns" in printed
    assert "characters" in printed
    assert not (tmp_path / "out.json").exists()


# ---- the frozen tool --------------------------------------------------------------

def _frozen():
    path = Path(__file__).resolve().parent.parent / "audit" / "frozen.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_every_frozen_code_file_still_matches_its_hash():
    """Fails the moment a file the frozen tool is made of changes."""
    run_audit = _load_runner()
    root = Path(__file__).resolve().parent.parent
    frozen = _frozen()
    wrong = []
    for name, wanted in sorted(frozen["code"].items()):
        path = root / name
        if not path.exists():
            wrong.append("{} is missing".format(name))
        elif run_audit.file_hash(path) != wanted:
            wrong.append("{} has changed".format(name))
    assert wrong == [], (
        "The audit tool is frozen as {}. Either put these files back, or freeze it "
        "again under a new tag and run every version again with it: {}".format(
            frozen["tag"], "; ".join(wrong)))


def test_the_frozen_list_is_every_file_the_runner_imports():
    """The closure of run_audit.py's own imports, found again here."""
    root = Path(__file__).resolve().parent.parent
    import ast

    def our_file(name):
        parts = name.split(".")
        for candidate in (root.joinpath(*parts).with_suffix(".py"),
                          root.joinpath(*parts) / "__init__.py"):
            if candidate.exists():
                return str(candidate.relative_to(root))
        return None

    seen, todo = set(), ["scripts/run_audit.py"]
    while todo:
        current = todo.pop()
        if current in seen:
            continue
        seen.add(current)
        tree = ast.parse((root / current).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module] + ["{}.{}".format(node.module, alias.name)
                                         for alias in node.names]
            for name in names:
                found = our_file(name)
                if found:
                    todo.append(found)
                    package = str(Path(found).parent / "__init__.py")
                    if (root / package).exists():
                        todo.append(package)
    assert set(_frozen()["code"]) == seen
    assert "audit/frozen.json" not in _frozen()["code"]  # it never lists itself


def test_the_frozen_settings_are_the_ones_the_code_uses():
    settings = _frozen()["settings"]
    assert settings["model"] == calls.MODEL
    assert settings["effort"] == calls.EFFORT
    assert settings["max_tokens"] == calls.MAX_TOKENS
    assert settings["batch_size_finding"] == density.FIND_BATCH
    assert settings["most_patterns_kept"] == density.MAX_PATTERNS
    assert settings["smallest_rows_for_proof"] == proof.MIN_ROWS
    assert settings["seed"] == proof.SEED == density.SEED
    run_audit = _load_runner()
    assert settings["cutoff"] == run_audit.CUTOFF
    assert settings["batch_size_ambiguity_and_marking"] == \
        run_audit.parse_args([]).batch_size


def test_a_changed_code_file_stops_the_run(tmp_path):
    run_audit = _load_runner()
    frozen = dict(_frozen())
    frozen["code"] = dict(frozen["code"])
    frozen["code"]["audit/calls.py"] = "0" * 64
    path = tmp_path / "frozen.json"
    path.write_text(json.dumps(frozen), encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        run_audit.check_frozen(path)
    assert "audit/calls.py" in str(stop.value)
    assert frozen["tag"] in str(stop.value)


def test_a_missing_frozen_file_stops_the_run(tmp_path):
    run_audit = _load_runner()
    with pytest.raises(SystemExit):
        run_audit.check_frozen(tmp_path / "not_here.json")


def test_the_classifier_is_not_frozen_with_the_tool():
    frozen = _frozen()
    assert "models/version_a/model.joblib" not in frozen["code"]
    assert "models/version_a/model.joblib" in frozen["classifier"]
