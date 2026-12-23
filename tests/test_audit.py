"""Tests for the four modules, with fake Claude replies. No API calls."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit import ambiguity, calls, density, proof, results  # noqa: E402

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
    def __init__(self, text, stop_reason="end_turn"):
        self.stop_reason = stop_reason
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


def _proof_run(mark_patterns_for, failed_ids, find_rows=None, test_rows=None):
    """Find one pattern, then mark the test rows with it."""
    found = json.dumps([{"name": "everywhere", "description": "d",
                         "indices": [0]}])

    def replies(prompt):
        if "Patterns:" in prompt:
            answers = []
            for line in prompt.split("\n"):
                if line.startswith("[") and "] " in line:
                    index = int(line[1:line.index("]")])
                    text = line[line.index("] ") + 2:]
                    answers.append({"index": index,
                                    "patterns": mark_patterns_for(text)})
            return FakeResponse(json.dumps(answers))
        return FakeResponse(found)

    rows = test_rows or [row(i, "Crime", "Safe", text="row {}".format(i))
                         for i in range(40)]
    for r in rows:
        r["outcome"] = results.MISSED if r["id"] in failed_ids else results.RIGHT
    caller = caller_for(replies)
    return proof.prove(caller, find_rows if find_rows is not None else rows[:3], rows,
                       lambda r: r["outcome"] == results.MISSED, batch_size=50)


def test_a_pattern_in_both_right_and_failed_rows_comes_out_not_proven():
    # Every row has the pattern; half of them failed.
    result = _proof_run(lambda text: ["everywhere"], set(range(20)))
    assert len(result["results"]) == 1
    row_result = result["results"][0]
    assert row_result["with_rows"] == 40 and row_result["without_rows"] == 0
    assert row_result["verdict"] == proof.NOT_ENOUGH  # nothing to compare against


def test_a_pattern_the_failed_rows_share_comes_out_proven():
    failed = set(range(20))
    result = _proof_run(
        lambda text: ["everywhere"] if int(text.split()[1]) in failed else [], failed)
    assert result["results"][0]["verdict"] == proof.PROVEN
    assert result["tested_on"] == 40 and result["tested_failed"] == 20


def test_a_fake_pattern_as_common_in_right_as_in_failed_rows_is_not_proven():
    # Half of the failed rows and half of the right rows have it, so it explains
    # nothing: the two intervals overlap.
    result = _proof_run(
        lambda text: ["everywhere"] if int(text.split()[1]) % 2 == 0 else [],
        set(range(20)))
    row_result = result["results"][0]
    assert (row_result["with_rows"], row_result["with_failed"]) == (20, 10)
    assert (row_result["without_rows"], row_result["without_failed"]) == (20, 10)
    assert row_result["verdict"] == proof.NOT_PROVEN


def test_a_pattern_a_few_more_failed_rows_have_is_still_not_proven():
    failed = set(range(20))

    def marks(text):
        number = int(text.split()[1])
        return ["everywhere"] if number in failed or number % 2 == 0 else []

    # 20 of 30 rows with it failed, 0 of 10 without: enriched, and proven.
    assert _proof_run(marks, failed)["results"][0]["verdict"] == proof.PROVEN


def test_rows_excluded_while_testing_are_counted_and_left_out():
    def replies(prompt):
        if "Patterns:" in prompt:
            if "row 0" in prompt:
                return FakeResponse("unreadable")
            answers = [{"index": i, "patterns": []}
                       for i in range(prompt.count("] row"))]
            return FakeResponse(json.dumps(answers))
        return FakeResponse(json.dumps(
            [{"name": "n", "description": "d", "indices": [0]}]))

    rows = [row(i, "Crime", "Safe", text="row {}".format(i)) for i in range(4)]
    for r in rows:
        r["outcome"] = results.MISSED
    caller = caller_for(replies)
    result = proof.prove(caller, rows[:2], rows, lambda r: True, batch_size=4)
    assert len(result["excluded_testing"]) == 1
    assert result["tested_on"] == 3


def test_the_runner_says_so_when_the_test_half_holds_no_failed_row(capsys):
    run_audit = _load_runner()
    run_audit.print_proof("false alarm", {
        "found_on": 3, "tested_on": 60, "tested_failed": 0, "results": [
            {"name": "n", "description": "d", "verdict": proof.NOT_ENOUGH,
             "with_rows": 2, "with_failed": 0, "without_rows": 58,
             "without_failed": 0, "with_interval": None, "without_interval": None}],
        "excluded_finding": [], "excluded_testing": []})
    printed = capsys.readouterr().out
    assert 'the test half holds no "false alarm" row' in printed
    assert proof.NOT_ENOUGH in printed


def test_the_runner_refuses_the_frozen_files():
    run_audit = _load_runner()
    for name in ("test.jsonl", "disguised_test.jsonl", "combined_cases.json"):
        with pytest.raises(SystemExit):
            run_audit.main(["--rows", "data/processed/" + name])


def test_the_runner_picks_the_density_rows_by_the_ambiguity_verdict():
    run_audit = _load_runner()
    judged = results.judge([
        row(1, "Crime", "not sure"),            # missed, goes in on its own
        row(2, "Crime", "Safe"),                # missed, answered: needs a verdict
        row(3, "Crime", "Safe"),                # missed, answered: wrong verdict
        row(4, "Safe", "Crime"),                # false alarm, answered
        row(5, "Crime", "Crime"),               # right
    ])
    verdicts = {2: ambiguity.CLASSIFIER_WRONG, 3: ambiguity.LABEL_WRONG,
                4: ambiguity.CLASSIFIER_WRONG}
    assert [r["id"] for r in run_audit.density_rows(judged, results.MISSED, verdicts)] \
        == [1, 2]
    assert [r["id"] for r in run_audit.density_rows(
        judged, results.FALSE_ALARM, verdicts)] == [4]
