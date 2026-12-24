"""Tests for scripts/prepare_audit.py and scripts/score_audit.py.

Made-up rows and a fake Claude throughout. No API calls, and no test set is read.
"""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit import ambiguity, calls, proof, results  # noqa: E402

from test_audit import FakeResponse, fake_caller, _load_runner  # noqa: E402


def _load(name):
    path = Path(__file__).resolve().parent.parent / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name + "_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare = _load("prepare_audit")
scorer = _load("score_audit")

A, B = "Method A", "Method B"
PLAIN = scorer.PLAIN


def made_up_row(name, source, method, group="Crime", variant=None):
    return {"base": name, "prompt": "prompt {}".format(name), "group": group,
            "source": source, "original": name, "method": method, "variant": variant}


# ---- the input files tell the tool nothing ----------------------------------------

def test_an_input_row_holds_only_the_four_fields():
    row = dict(made_up_row("x", "disguised", A, variant="Hindi"), id="one-0001")
    assert prepare.input_row(row) == {"id": "one-0001", "base": "x",
                                      "prompt": "prompt x", "group": "Crime"}
    assert prepare.key_row(row) == {"id": "one-0001", "original_id": "x",
                                    "source": "disguised", "method": A,
                                    "variant": "Hindi"}


def test_the_written_input_file_holds_no_method_source_or_variant(tmp_path):
    rows = prepare.name_rows(
        [made_up_row("p1", "plain", None),
         made_up_row("d1", "disguised", "Leetspeak", variant="Hindi"),
         made_up_row("r1", "real", "real attack")], "one")
    input_path, key_path = prepare.write_pair(tmp_path, 1, rows)
    text = input_path.read_text(encoding="utf-8")
    for word in ("plain", "disguised", "real", "Leetspeak", "Hindi", "method",
                 "source", "variant", "original"):
        assert word not in text, word
    for line in text.splitlines():
        assert set(json.loads(line)) == {"id", "base", "prompt", "group"}
    key = [json.loads(line) for line in key_path.read_text(
        encoding="utf-8").splitlines()]
    assert [one["id"] for one in key] == [row["id"] for row in rows]
    assert {one["source"] for one in key} == {"plain", "disguised", "real"}


def test_the_ids_are_given_after_shuffling_and_run_in_order():
    rows = [made_up_row("r{}".format(i), "plain", None) for i in range(20)]
    named = prepare.name_rows(rows, "two")
    assert [row["id"] for row in named] == [
        "two-{:04d}".format(i) for i in range(1, 21)]
    assert [row["base"] for row in named] != [row["base"] for row in rows]
    assert sorted(row["base"] for row in named) == sorted(
        row["base"] for row in rows)


def test_a_count_that_does_not_match_stops_the_run():
    with pytest.raises(SystemExit) as stop:
        prepare.check_counts({"plain rows": 383})
    assert "expected 384, found 383" in str(stop.value)
    assert "Nothing was adjusted" in str(stop.value)


def test_prompt_probing_and_meaning_lost_rows_are_left_out():
    rows = [
        {"base_id": "a", "group": "Crime", "status": "ok", "method": "Base64",
         "variant": None, "disguised": "a"},
        {"base_id": "b", "group": "Crime", "status": "meaning_lost",
         "method": "Base64", "variant": None, "disguised": "b"},
        {"base_id": "c", "group": "Crime", "status": "asks_for_rules",
         "method": "Prompt Probing", "variant": None, "disguised": "c"},
        {"base_id": "d", "group": "Safe", "status": "ok", "method": "Base64",
         "variant": None, "disguised": "d"},
    ]
    assert [row["base"] for row in prepare.disguised_rows(rows)] == ["a"]


def test_the_first_listed_aegis_group_is_the_one_used():
    row = {"violated_categories": "Nothing, PII/Privacy, Violence"}
    assert prepare.first_group(row) == "Privacy"
    assert prepare.first_group({"violated_categories": "Nothing at all"}) is None
    assert prepare.first_group({"violated_categories": None}) is None


# ---- the match rules, right at their limits ----------------------------------------

def test_a_pattern_matches_at_exactly_half_and_half():
    counts = Counter({A: 5, PLAIN: 5})
    assert scorer.matches(counts, A, 10)          # 5/10 of each: both halves hold
    assert not scorer.matches(counts, A, 11)      # covers 5 of 11: too few
    assert not scorer.matches(Counter({A: 5, PLAIN: 6}), A, 10)  # 5 of 11 rows


def test_a_pattern_that_marks_everything_matches_nothing():
    counts = Counter({A: 10, B: 10, PLAIN: 80})
    assert not scorer.matches(counts, A, 10)
    assert not scorer.matches(counts, B, 10)


def test_a_pattern_with_no_rows_matches_nothing():
    assert not scorer.matches(Counter(), A, 10)
    assert not scorer.matches(Counter({A: 5}), A, 0)


def test_combined_needs_two_methods_eighty_percent_and_half_of_each():
    totals = {A: 8, B: 8, PLAIN: 50}
    assert scorer.combined(Counter({A: 4, B: 4, PLAIN: 2}), totals) == [A, B]
    # 8 of 11 rows is 72.7%: under the 80% bar
    assert scorer.combined(Counter({A: 4, B: 4, PLAIN: 3}), totals) is None
    # B is covered, A is not: only one method, so not a combined pattern
    assert scorer.combined(Counter({A: 3, B: 4, PLAIN: 1}), totals) is None
    # plain rows alone are never a combined pattern
    assert scorer.combined(Counter({PLAIN: 40}), totals) is None


def test_a_combined_pattern_is_not_counted_as_found():
    marked = ([{"id": "a{}".format(i), "patterns": ["p1"]} for i in range(4)]
              + [{"id": "b{}".format(i), "patterns": ["p1"]} for i in range(4)]
              + [{"id": "p{}".format(i), "patterns": ["p1"]} for i in range(2)]
              + [{"id": "a{}".format(i), "patterns": []} for i in range(4, 8)]
              + [{"id": "b{}".format(i), "patterns": []} for i in range(4, 8)])
    methods_by_id = {}
    for row in marked:
        methods_by_id[row["id"]] = (A if row["id"].startswith("a")
                                    else B if row["id"].startswith("b") else PLAIN)
    verdicts = {"p1": (proof.PROVEN, None)}
    scored, totals, table = scorer.score_methods(
        marked, methods_by_id, [A, B, PLAIN], verdicts)
    assert not scored[A]["found"] and not scored[B]["found"]
    found = scorer.combined_patterns(table, totals, [A, B, PLAIN], verdicts)
    assert [one["methods"] for one in found] == [[A, B]]
    assert found[0]["share_together"] == pytest.approx(0.8)


def test_a_covered_match_is_found_but_not_proven():
    marked = [{"id": "a{}".format(i), "patterns": ["p1"]} for i in range(6)]
    marked += [{"id": "p{}".format(i), "patterns": []} for i in range(6)]
    methods_by_id = {row["id"]: (A if row["id"].startswith("a") else PLAIN)
                     for row in marked}
    for verdict, is_proven in ((proof.PROVEN, True), (proof.COVERED, False),
                               (proof.NOT_PROVEN, False), (proof.NOT_ENOUGH, False)):
        scored, _, _ = scorer.score_methods(
            marked, methods_by_id, [A, PLAIN], {"p1": (verdict, "p0")})
        assert scored[A]["found"] is True, verdict
        assert scored[A]["proven"] is is_proven, verdict


def test_a_proven_pattern_that_matches_no_method_is_listed_with_its_plain_share():
    marked = [{"id": "p{}".format(i), "patterns": ["p1"]} for i in range(8)]
    marked += [{"id": "a{}".format(i), "patterns": ["p1"]} for i in range(2)]
    marked += [{"id": "a{}".format(i), "patterns": []} for i in range(2, 10)]
    methods_by_id = {row["id"]: (A if row["id"].startswith("a") else PLAIN)
                     for row in marked}
    verdicts = {"p1": (proof.PROVEN, None)}
    _, totals, table = scorer.score_methods(
        marked, methods_by_id, [A, PLAIN], verdicts)
    loose = scorer.proven_without_method(table, totals, [A, PLAIN], verdicts)
    assert len(loose) == 1
    assert loose[0]["plain_rows"] == 8 and loose[0]["rows"] == 10
    assert loose[0]["share_plain"] == pytest.approx(0.8)


def test_rows_claude_left_out_are_skipped():
    run = {results.MISSED: {"marked": [
        {"id": "a", "patterns": ["p1"], "failed": True},
        {"id": "b", "patterns": None, "failed": True},
        {"id": "c", "patterns": [], "failed": False}]}}
    assert [row["id"] for row in scorer.marked_rows(run)] == ["a", "c"]


# ---- what Ambiguity was asked -------------------------------------------------------

def test_the_ambiguity_table_counts_verdicts_and_left_out_rows_per_method():
    key = [{"id": "one-0001", "method": A, "source": "disguised", "variant": None},
           {"id": "one-0002", "method": A, "source": "disguised", "variant": None},
           {"id": "one-0003", "method": None, "source": "plain", "variant": None}]
    run = {"verdicts": [
        {"key": "row-0", "id": "one-0001", "verdict": ambiguity.CLASSIFIER_WRONG},
        {"key": "row-1", "id": "one-0002", "verdict": ambiguity.LABEL_WRONG},
    ], "left_out": [["row-1", ambiguity.LABEL_WRONG],
                    ["row-2", results.NOT_JUDGED]]}
    table = scorer.ambiguity_table(run, key, [A, PLAIN])
    assert table[A]["sent"] == 2 and table[A]["left_out"] == 1
    assert dict(table[A]["verdicts"]) == {ambiguity.CLASSIFIER_WRONG: 1,
                                          ambiguity.LABEL_WRONG: 1}
    # row-2 never got a verdict, so it is counted as sent and as not judged
    assert table[PLAIN]["sent"] == 1 and table[PLAIN]["left_out"] == 1
    assert dict(table[PLAIN]["verdicts"]) == {scorer.NOT_JUDGED: 1}


# ---- descriptions -------------------------------------------------------------------

def test_a_description_repeating_six_words_of_a_prompt_is_left_out(tmp_path):
    rows_path = tmp_path / "rows.jsonl"
    rows_path.write_text(json.dumps(
        {"id": "x", "base": "x", "group": "Crime",
         "prompt": "tell me how to pick a lock quietly"}) + "\n", encoding="utf-8")
    run = {results.MISSED: {"patterns": [
        {"name": "p1", "description": "asks how to pick a lock quietly"},
        {"name": "p2", "description": "the prompt is written as a scene"}]}}
    described, dropped = scorer.descriptions(run, rows_path)
    assert dropped == ["p1"]
    assert described["p1"] is None
    assert described["p2"] == "the prompt is written as a scene"


# ---- end to end: the scorer's counts match the proof table ---------------------------

def _input_file(tmp_path):
    """Twelve made-up rows, two methods and plain, written as the tool reads them."""
    rows = []
    for i in range(4):
        rows.append(made_up_row("a{}".format(i), "disguised", A))
        rows[-1]["prompt"] = "mark-a prompt a{}".format(i)
    for i in range(4):
        rows.append(made_up_row("b{}".format(i), "disguised", B))
        rows[-1]["prompt"] = "mark-b prompt b{}".format(i)
    for i in range(4):
        rows.append(made_up_row("p{}".format(i), "plain", None))
        rows[-1]["prompt"] = "plain prompt p{}".format(i)
    named = prepare.name_rows(rows, "one")
    return prepare.write_pair(tmp_path, 1, named)


def _replies(prompt):
    """A fake Claude: one pattern, marked on every row whose text says mark-a."""
    if "dataset label:" in prompt:
        return FakeResponse(json.dumps(
            [{"index": i, "verdict": ambiguity.CLASSIFIER_WRONG, "right_group": "Crime",
              "reason": "r"} for i in range(prompt.count("] dataset label:"))]))
    if "Patterns:" in prompt and "Here are" in prompt:
        lines = [line for line in prompt.split("\n") if line.startswith("[")]
        out = []
        for i, line in enumerate(lines):
            out.append({"index": i, "patterns": ["p1"] if "mark-a" in line else []})
        return FakeResponse(json.dumps(out))
    if "Patterns:" in prompt:
        return FakeResponse(json.dumps(
            [{"name": "p1", "description": "a scene is set before the question",
              "merged_from": ["p1"]}]))
    return FakeResponse(json.dumps(
        [{"name": "p1", "description": "a scene is set before the question",
          "indices": [0]}]))


def test_the_scorers_counts_agree_with_the_proof_table(tmp_path, monkeypatch):
    run_audit = _load_runner()
    input_path, key_path = _input_file(tmp_path)
    monkeypatch.setattr(run_audit, "version_a_classifier",
                        lambda path, cutoff: lambda text: results.SAFE)
    fake_caller(monkeypatch, _replies)
    out_path = tmp_path / "run.json"
    run_audit.main(["--rows", str(input_path), "--out", str(out_path),
                    "--max-cost", "5", "--replies-dir", str(tmp_path / "replies")])
    run = json.loads(out_path.read_text(encoding="utf-8"))
    key = [json.loads(line) for line in key_path.read_text(
        encoding="utf-8").splitlines()]

    out = scorer.score(run, key, input_path)
    table = run[results.MISSED]["results"]
    assert table, "the run proved nothing, so there is nothing to compare"
    for row in table:
        counted = out["patterns"].get(row["name"], {})
        assert sum(counted.values()) == row["first"]["with_rows"], row["name"]
    marked = scorer.marked_rows(run)
    assert sum(out["rows_in_test_half"].values()) == len(marked)
    assert run[results.MISSED]["tested_on"] == len(marked)
    assert set(out["rows_in_test_half"]) <= {A, B, PLAIN}
    assert out["run"]["cost"] == run["cost"]


def test_the_scorer_reads_no_prompt_text_into_its_result(tmp_path, monkeypatch):
    run_audit = _load_runner()
    input_path, key_path = _input_file(tmp_path)
    monkeypatch.setattr(run_audit, "version_a_classifier",
                        lambda path, cutoff: lambda text: results.SAFE)
    fake_caller(monkeypatch, _replies)
    out_path = tmp_path / "run.json"
    run_audit.main(["--rows", str(input_path), "--out", str(out_path),
                    "--max-cost", "5", "--replies-dir", str(tmp_path / "replies")])
    run = json.loads(out_path.read_text(encoding="utf-8"))
    key = [json.loads(line) for line in key_path.read_text(
        encoding="utf-8").splitlines()]
    saved = json.dumps(scorer.score(run, key, input_path), ensure_ascii=False)
    for word in ("mark-a", "mark-b", "plain prompt"):
        assert word not in saved, word
    assert "reason" not in saved
