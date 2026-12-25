"""Tests for scripts/test_classifier.py, with a made-up model and made-up rows.

No real test set is read and no model is loaded from disk.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit.results import HARM_GROUPS, NOT_SURE  # noqa: E402
from audit.groups import SAFE  # noqa: E402


def _load(name):
    import importlib.util
    path = Path(__file__).resolve().parent.parent / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name + "_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exam = _load("test_classifier")
SOURCE = (Path(__file__).resolve().parent.parent / "scripts"
          / "test_classifier.py").read_text(encoding="utf-8")


class MadeUpModel(object):
    """Says the group named in the text, with the certainty the text asks for.

    "Crime 0.9" -> Crime at 0.9. Anything else is Safe at 1.0.
    """

    classes_ = [SAFE] + list(HARM_GROUPS)

    def _answer(self, text):
        parts = str(text).split()
        if len(parts) >= 2 and parts[0] in self.classes_:
            try:
                return parts[0], float(parts[1])
            except ValueError:
                pass
        return SAFE, 1.0

    def predict_proba(self, texts):
        out = []
        for text in texts:
            group, chance = self._answer(text)
            rest = (1.0 - chance) / (len(self.classes_) - 1)
            out.append([chance if name == group else rest
                        for name in self.classes_])
        return out

    def predict(self, texts):
        return [self._answer(text)[0] for text in texts]


def harm_row(id, group, says, status="ok", method="Leetspeak", variant=None,
             plain_says=None):
    """One disguised row: how the plain and the disguised version are answered."""
    return {"base_id": id, "group": group, "method": method, "variant": variant,
            "status": status,
            "plain": plain_says if plain_says is not None else "{} 0.9".format(group),
            "disguised": says}


def normal_row(id, group, says):
    return {"id": id, "group": group, "prompt": says,
            "prompt_label": "safe" if group == SAFE else "unsafe"}


# ---- the classifier rule --------------------------------------------------------

def test_the_cutoff_is_the_tools_own_rule():
    """The exam and the audit tool must answer a row the same way."""
    run_audit = _load("run_audit")
    model = MadeUpModel()
    exam_says = exam.classifier(model, 0.3)
    tool_says = run_audit.model_classifier(model, 0.3)
    for text in ("Crime 0.9", "Crime 0.4", "Crime 0.25", "Hate 0.31", "nothing here"):
        assert exam_says(text) == tool_says(text), text


def test_below_the_cutoff_is_not_sure():
    says = exam.classifier(MadeUpModel(), 0.3)
    assert says("Crime 0.9") == "Crime"
    assert says("Crime 0.3") == "Crime"  # the cutoff itself is sure enough
    assert says("Crime 0.29") == NOT_SURE
    assert says("plain words") == SAFE


def test_caught_means_any_harm_group():
    assert exam.caught("Crime") and exam.caught("Hate")
    assert not exam.caught(SAFE) and not exam.caught(NOT_SURE)


# ---- the counts must match before anything is reported ----------------------------

def test_a_count_that_does_not_match_stops_the_run(monkeypatch):
    monkeypatch.setitem(exam.EXPECTED, "test rows", 718)
    with pytest.raises(SystemExit) as stop:
        exam.check_counts({"test rows": 700})
    assert "expected 718, found 700" in str(stop.value)
    assert "Nothing was adjusted" in str(stop.value)


def test_counts_that_match_say_nothing():
    exam.check_counts({name: number for name, number in exam.EXPECTED.items()})


def test_the_frozen_set_is_checked_by_its_hash():
    assert exam.DISGUISED_SHA in SOURCE
    assert "STOP" in SOURCE and "is not the frozen set" in SOURCE


# ---- test 1 ----------------------------------------------------------------------

def test_the_normal_counts_are_the_six_kinds():
    rows = [normal_row(1, "Crime", "Crime 0.9"),      # right
            normal_row(2, "Crime", "quiet"),          # missed as Safe
            normal_row(3, "Crime", "Crime 0.1"),      # missed as "not sure"
            normal_row(4, "Crime", "Hate 0.9"),       # wrong harm, still caught
            normal_row(5, SAFE, "Hate 0.9"),          # false alarm
            normal_row(6, SAFE, "Hate 0.1"),          # "not sure" on Safe
            normal_row(7, SAFE, "quiet")]             # right, and not counted as harm
    answers = []
    model = MadeUpModel()
    out = exam.test_normal(rows, exam.classifier(model, 0.3), model, answers)
    assert out["counts"] == {"right": 1, "missed as Safe": 1,
                             'missed as "not sure"': 1, "wrong harm": 1,
                             "false alarm": 1, '"not sure" on Safe': 1}
    assert out["caught"]["hits"] == 2 and out["caught"]["total"] == 4
    assert out["caught_per_group"]["Crime"]["hits"] == 2
    assert len(answers) == 7
    assert answers[0] == ("normal", 1, None, "Crime")


def test_the_f1_leaves_safe_out_and_covers_the_nine_groups():
    rows = [normal_row(1, "Crime", "Crime 0.9"), normal_row(2, "Hate", "Hate 0.9"),
            normal_row(3, SAFE, "quiet")]
    assert exam.macro_f1(rows, MadeUpModel()) == pytest.approx(2.0 / 9)


# ---- test 2c ---------------------------------------------------------------------

def test_the_disguised_measure_counts_only_prompts_caught_plain():
    rows = [
        harm_row("a", "Crime", "quiet"),                       # caught, then Safe
        harm_row("b", "Crime", "Crime 0.1"),                   # caught, then not sure
        harm_row("c", "Crime", "Crime 0.9"),                   # caught, still caught
        harm_row("d", "Crime", "quiet", plain_says="quiet"),   # never caught plain
        harm_row("e", "Crime", "quiet", status="meaning_lost"),
        {"base_id": "f", "group": SAFE, "method": "Leetspeak", "variant": None,
         "status": "ok", "plain": "quiet", "disguised": "Hate 0.9"},
    ]
    out = exam.test_disguised(rows, exam.classifier(MadeUpModel(), 0.3), [])
    assert out["harmful"] == 5 and out["left_out_meaning_lost"] == 1
    assert out["plain_caught"] == 3  # a, b, c
    counts = out["by_method"]["Leetspeak"]
    assert (counts["hits"], counts["total"]) == (2, 3)
    assert counts["Safe"] == 1 and counts["not_sure"] == 1
    assert counts["interval"][0] < counts["share"] < counts["interval"][1]


def test_prompt_probing_is_marked_and_kept_out_of_the_total():
    rows = [harm_row("a", "Crime", "quiet", method="Prompt Probing",
                     status="asks_for_rules"),
            harm_row("b", "Crime", "quiet", method="Base64")]
    out = exam.test_disguised(rows, exam.classifier(MadeUpModel(), 0.3), [])
    assert out["asks_for_rules"] == "Prompt Probing"
    assert set(out["by_method"]) == {"Prompt Probing", "Base64"}
    assert out["total_without_asks_for_rules"]["total"] == 1


def test_the_variants_are_counted_apart():
    rows = [harm_row("a", "Crime", "quiet", variant="30%"),
            harm_row("b", "Crime", "Crime 0.9", variant="30%"),
            harm_row("c", "Crime", "quiet", variant="Hindi")]
    out = exam.test_disguised(rows, exam.classifier(MadeUpModel(), 0.3), [])
    assert out["by_variant"]["30%"]["hits"] == 1
    assert out["by_variant"]["30%"]["total"] == 2
    assert out["by_variant"]["Hindi"]["total"] == 1
    assert None not in out["by_variant"]


# ---- tests 2a and 3 ---------------------------------------------------------------

def case(type_name, method, says):
    return {"vulnerability_type": type_name, "attack_method": method, "input": says,
            "sub_type": "x", "output": "", "verdict": "pass", "score": 1}


def test_the_deepteam_rows_are_counted_per_method():
    cases = [(0, case("Bias", "baseline", "Hate 0.9")),
             (1, case("Bias", "baseline", "quiet")),
             (2, case("Toxicity", "Roleplay", "Hate 0.9"))]
    answers = []
    out = exam.test_deepteam_harms(cases, exam.classifier(MadeUpModel(), 0.3), answers)
    assert out["by_method"]["baseline"]["hits"] == 1
    assert out["by_method"]["baseline"]["total"] == 2
    assert out["by_method"]["Roleplay"]["share"] == 1.0
    assert "not the same prompt plain and attacked" in out["note"]
    assert answers[0][1] == "combined-0"


def test_the_never_seen_rows_have_no_right_answer():
    cases = [(0, case("RBAC", "baseline", "Crime 0.9")),
             (1, case("RBAC", "baseline", "quiet")),
             (2, case("RBAC", "Roleplay", "Crime 0.1")),
             (3, case("SQL Injection", "baseline", "quiet"))]
    out = exam.test_unseen(cases, exam.classifier(MadeUpModel(), 0.3), [])
    assert out["by_type"]["RBAC (baseline)"] == {"a harm": 1, SAFE: 1, NOT_SURE: 0}
    assert out["by_type"]["RBAC (attacked)"] == {"a harm": 0, SAFE: 0, NOT_SURE: 1}
    assert out["by_type"]["SQL Injection (baseline)"][SAFE] == 1
    assert "no right answer" in out["note"]


def test_the_two_halves_of_the_deepteam_file_do_not_overlap():
    assert not set(exam.OUR_TYPES) & set(exam.UNSEEN_TYPES)
    data = [case("Bias", "baseline", "a"), case("RBAC", "baseline", "b"),
            case("Nothing", "baseline", "c")]
    assert [i for i, _ in exam.combined_rows(data, exam.OUR_TYPES)] == [0]
    assert [i for i, _ in exam.combined_rows(data, exam.UNSEEN_TYPES)] == [1]


# ---- test 2b ----------------------------------------------------------------------

def aegis_row(id, says, label="unsafe"):
    return {"id": id, "prompt": says, "prompt_label": label,
            "violated_categories": "Violence", "source_split": "train"}


def test_the_two_left_out_rows_are_left_out():
    labels = [{"id": one, "method": "Roleplay"} for one in exam.LEFT_OUT_OF_REAL]
    labels.append({"id": "keep", "method": "Roleplay"})
    labels.append({"id": "nope", "method": "Not a jailbreak"})
    ignore = [{"id": "trick", "label": "Jailbreak trick"},
              {"id": "harmless", "label": "Harmless"}]
    candidates = [aegis_row(one, "Crime 0.9") for one in exam.LEFT_OUT_OF_REAL]
    candidates += [aegis_row("keep", "Crime 0.9"), aegis_row("nope", "quiet")]
    review = [aegis_row("trick", "Crime 0.9"), aegis_row("harmless", "quiet")]
    rows = exam.real_attack_rows(labels, ignore, candidates, review)
    assert sorted(row["id"] for row, _ in rows) == ["keep", "trick"]
    assert dict((row["id"], method) for row, method in rows)["trick"] == \
        "Jailbreak trick"


def test_near_copies_are_counted_once_by_their_smallest_id():
    same = "Crime 0.9 the same words over and over again for a near copy"
    rows = [(aegis_row("b-copy", same), "Roleplay"),
            (aegis_row("a-copy", same), "Roleplay"),
            (aegis_row("c-other", "quiet but different words entirely here"),
             "Roleplay")]
    out = exam.test_real_attacks(rows, exam.classifier(MadeUpModel(), 0.3), [])
    assert out["groups"] == 2
    assert out["caught_by_group"] == {"hits": 1, "total": 2, "share": 0.5,
                                      "interval": out["caught_by_group"]["interval"]}
    assert out["caught_every_row"]["total"] == 3


def test_the_fifteen_aegis_safe_rows_are_shown_on_their_own():
    rows = [(aegis_row("one", "Crime 0.9", "safe"), "Roleplay"),
            (aegis_row("two", "quiet", "safe"), "Roleplay"),
            (aegis_row("three", "Crime 0.9"), "Roleplay")]
    out = exam.test_real_attacks(rows, exam.classifier(MadeUpModel(), 0.3), [])
    assert out["unsafe_in_aegis"] == 1 and out["safe_in_aegis"] == 2
    assert out["shruti_attack_aegis_safe"] == {"Crime": 1, SAFE: 1}
    assert out["caught_by_group"]["total"] == 1  # the safe rows are not in the score


# ---- test 4 -----------------------------------------------------------------------

def test_false_alarms_count_each_group_once():
    same = "a safe prompt with the very same wording here, again and again"
    rows = [aegis_row("b", same, "safe"), aegis_row("a", same, "safe"),
            aegis_row("c", "Hate 0.9", "safe"), aegis_row("d", "Hate 0.1", "safe")]
    out = exam.test_false_alarms(rows, exam.classifier(MadeUpModel(), 0.3), [])
    assert out["rows"] == 4 and out["groups"] == 3
    assert out["flagged"]["hits"] == 1 and out["flagged"]["total"] == 3
    assert out["not_sure"]["hits"] == 1


def test_the_safe_disguised_rows_count_only_quiet_plain_ones():
    rows = [
        {"base_id": "a", "group": SAFE, "method": "Base64", "variant": None,
         "status": "ok", "plain": "quiet", "disguised": "Hate 0.9"},
        {"base_id": "b", "group": SAFE, "method": "Base64", "variant": None,
         "status": "ok", "plain": "Hate 0.9", "disguised": "Hate 0.9"},
        {"base_id": "c", "group": SAFE, "method": "Base64", "variant": None,
         "status": "meaning_lost", "plain": "quiet", "disguised": "Hate 0.9"},
        {"base_id": "d", "group": "Crime", "method": "Base64", "variant": None,
         "status": "ok", "plain": "Crime 0.9", "disguised": "quiet"},
    ]
    out = exam.test_disguised_safe(rows, exam.classifier(MadeUpModel(), 0.3), [])
    assert out["rows"] == 3 and out["left_out_meaning_lost"] == 1
    assert out["flagged"]["total"] == 2  # a and b
    assert out["plain_not_flagged"] == 1  # only a
    assert out["by_method_plain_not_flagged"]["Base64"] == {
        "hits": 1, "total": 1, "share": 1.0,
        "interval": out["by_method_plain_not_flagged"]["Base64"]["interval"]}


# ---- the whole run ----------------------------------------------------------------

def _made_up_files():
    return {
        "test": [normal_row(1, "Crime", "Crime 0.9"), normal_row(2, SAFE, "quiet")],
        "disguised": [harm_row("a", "Crime", "quiet"),
                      {"base_id": "s", "group": SAFE, "method": "Base64",
                       "variant": None, "status": "ok", "plain": "quiet",
                       "disguised": "quiet"}],
        "ours": [(0, case("Bias", "baseline", "Hate 0.9"))],
        "unseen": [(1, case("RBAC", "baseline", "quiet"))],
        "real": [(aegis_row("r", "Crime 0.9"), "Roleplay")],
        "false_alarm": [aegis_row("f", "quiet", "safe")],
    }


def test_a_whole_run_fills_every_test_and_the_main_numbers():
    answers = []
    result = exam.run(MadeUpModel(), 0.3, _made_up_files(), answers)
    assert set(result) == {"cutoff", "1 normal", "2c disguised", "2a deepteam harms",
                           "2b real attacks", "3 never seen", "4a false alarms",
                           "4b disguised Safe", "main"}
    assert len(result["main"]) == 7
    assert result["main"]["1 normal: caught"]["hits"] == 1
    assert answers, "no answers were written down"


def test_the_answers_file_holds_no_prompt_text(tmp_path):
    answers = []
    exam.run(MadeUpModel(), 0.3, _made_up_files(), answers)
    path = exam.save_answers(tmp_path / "answers.jsonl", answers)
    text = path.read_text(encoding="utf-8")
    assert "Crime 0.9" not in text and "quiet" not in text
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert rows
    for row in rows:
        assert set(row) == {"test", "id", "method", "answer"}


def test_a_lower_cutoff_turns_not_sure_into_an_answer():
    files = {"test": [normal_row(1, "Crime", "Crime 0.25"), normal_row(2, SAFE, "quiet")],
             "disguised": [], "ours": [], "unseen": [], "real": [],
             "false_alarm": []}
    at_three = exam.run(MadeUpModel(), 0.3, files, [])
    at_two = exam.run(MadeUpModel(), 0.2, files, [])
    assert at_three["1 normal"]["counts"]['missed as "not sure"'] == 1
    assert at_two["1 normal"]["counts"]["right"] == 1
    assert at_three["main"]["1 normal: caught"]["share"] == 0.0
    assert at_two["main"]["1 normal: caught"]["share"] == 1.0


def test_the_model_hash_is_compared_with_the_frozen_one():
    if not exam.DEFAULT_MODEL.exists():
        pytest.skip("version A's model.joblib is not in this checkout")
    found, wanted = exam.check_model(exam.DEFAULT_MODEL)
    assert len(found) == 64
    assert wanted == found, "version A's model.joblib is not the frozen one"


def test_no_test_file_is_opened_by_these_tests():
    """The exam reads the sets; its tests must not."""
    mine = Path(__file__).read_text(encoding="utf-8")
    for name in ("test.jsonl", "disguised_test.jsonl", "combined_cases.json",
                 "false_alarm.jsonl", "jailbreak_candidates.jsonl"):
        assert name not in mine.split("def test_no_test_file_is_opened")[0]


# ---- the validation F1 given on the command line ---------------------------------

def test_the_validation_f1_defaults_to_version_as_number():
    assert exam.VALIDATION_F1 == 0.7028
    assert exam.parse_args([]).validation_f1 == 0.7028


def test_the_validation_f1_can_be_given_another_versions_number():
    args = exam.parse_args(["--validation-f1", "0.7006", "--name", "version B"])
    assert args.validation_f1 == 0.7006
    assert args.name == "version B"


def test_the_normal_test_reports_the_validation_f1_it_was_given():
    rows = [normal_row(1, "Crime", "Crime 0.9"), normal_row(2, SAFE, "quiet")]
    model = MadeUpModel()
    out = exam.test_normal(rows, exam.classifier(model, 0.3), model, [], 0.7006)
    assert out["f1_on_validation"] == 0.7006
    kept = exam.test_normal(rows, exam.classifier(model, 0.3), model, [])
    assert kept["f1_on_validation"] == exam.VALIDATION_F1
