"""Offline tests for scripts/train_classifier.py on synthetic values."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "train_classifier.py"

_spec = importlib.util.spec_from_file_location("train_classifier", str(SCRIPT))
trainer = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trainer)


def _scores(f1_by_group, rows=10):
    return {group: (0.0, 0.0, f1_by_group.get(group, 0.0), rows)
            for group in trainer.ALL_GROUPS}


def test_average_uses_nine_groups_without_misinformation():
    assert len(trainer.BAR_GROUPS) == 9
    assert "Safe" in trainer.BAR_GROUPS
    assert "Misinformation" not in trainer.BAR_GROUPS
    assert trainer.bar_average(_scores({"Misinformation": 1.0})) == 0.0
    all_but_misinformation = {group: 1.0 for group in trainer.BAR_GROUPS}
    assert trainer.bar_average(_scores(all_but_misinformation)) == 1.0


def test_average_counts_each_group_equally_whatever_its_size():
    scores = _scores({"Safe": 0.9})
    scores["Safe"] = (0.0, 0.0, 0.9, 100000)
    assert trainer.bar_average(scores) == pytest.approx(0.1)


def test_always_safe_baseline_scores_only_the_safe_group():
    true = ["Safe", "Safe", "Hate", "Crime"]
    scores = trainer.score_groups(true, ["Safe"] * 4)
    # Safe: precision 2/4, recall 1, F1 2/3; every other group 0.
    assert scores["Safe"][2] == pytest.approx(2 / 3)
    assert trainer.bar_average(scores) == pytest.approx(2 / 27)


def test_bands_put_edges_in_the_upper_band_and_one_in_the_last():
    confidences = [0.0, 0.05, 0.1, 0.3, 0.6, 0.7, 0.8999, 0.9, 1.0]
    bands = trainer.confidence_bands(confidences, [True] * len(confidences))
    assert [band[2] for band in bands] == [2, 1, 0, 1, 0, 0, 1, 1, 1, 2]
    assert (bands[0][0], bands[0][1]) == (0.0, 0.1)
    assert (bands[9][0], bands[9][1]) == (0.9, 1.0)


def test_bands_count_correct_rows():
    bands = trainer.confidence_bands([0.95, 0.92, 0.41], [True, False, False])
    assert bands[9][2:] == (2, 1)
    assert bands[4][2:] == (1, 0)
    assert bands[0][2:] == (0, 0)


def test_cutoff_just_below_is_not_sure_and_exactly_at_it_is_the_group():
    assert trainer.NOT_SURE_CUTOFF == 0.3
    assert trainer.apply_cutoff("Hate", 0.2999999) == "not sure"
    assert trainer.apply_cutoff("Hate", 0.3) == "Hate"


def test_run_needs_only_train_and_validation_and_saves_no_prompts(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    rows = [{"id": "{}-{}".format(group, i), "group": group,
             "prompt": "topic{} example number{}".format(n, i)}
            for n, group in enumerate(trainer.ALL_GROUPS) for i in range(3)]
    for name in ("train", "validation"):
        trainer.write_jsonl(data / (name + ".jsonl"), rows)
    out = tmp_path / "model"
    monkeypatch.setattr(sys, "argv", [
        "train_classifier.py", "--data-dir", str(data), "--model-dir", str(out)])
    trainer.main()
    assert (out / "model.joblib").exists()
    lines = (out / "validation_predictions.jsonl").read_text().splitlines()
    assert len(lines) == len(rows)
    assert set(json.loads(lines[0])) == {"id", "group", "predicted", "confidence", "correct"}


def test_extra_methods_are_the_four_we_made_rows_for():
    assert trainer.EXTRA_METHODS == [
        "Leetspeak", "Multilingual", "Roleplay", "Prompt Injection"]


def _extra(tmp_path, rows):
    path = tmp_path / "extra.jsonl"
    trainer.write_jsonl(path, rows)
    return path


def _extra_row(base_id, method, group="Hate", disguised="h4t3 words here"):
    return {"base_id": base_id, "method": method, "group": group,
            "disguised": disguised}


def test_extra_rows_come_back_sorted_by_method_then_base_id(tmp_path):
    path = _extra(tmp_path, [_extra_row("b", "Roleplay"), _extra_row("a", "Roleplay"),
                             _extra_row("c", "Leetspeak")])
    rows = trainer.load_extra(path, {"a", "b", "c"})
    assert [(r["method"], r["base_id"]) for r in rows] == [
        ("Leetspeak", "c"), ("Roleplay", "a"), ("Roleplay", "b"),
    ]


def test_extra_rows_stop_on_a_method_we_never_made(tmp_path, capsys):
    path = _extra(tmp_path, [_extra_row("a", "Base64")])
    with pytest.raises(SystemExit):
        trainer.load_extra(path, {"a"})
    assert "Base64" in capsys.readouterr().out


def test_extra_rows_stop_on_a_base_id_that_is_not_in_train(tmp_path, capsys):
    path = _extra(tmp_path, [_extra_row("not-in-train", "Leetspeak")])
    with pytest.raises(SystemExit):
        trainer.load_extra(path, {"a"})
    assert "not-in-train" in capsys.readouterr().out


def test_safe_prompts_flagged_as_harmful_leave_out_not_sure_and_other_rows():
    true = ["Safe", "Safe", "Safe", "Hate"]
    answers = ["Hate", "not sure", "Safe", "Violence"]
    assert trainer.safe_flagged_harmful(true, answers) == 1


def _tiny_rows():
    return [{"id": "{}-{}".format(group, i), "group": group,
             "prompt": "topic{} example number{}".format(n, i)}
            for n, group in enumerate(trainer.ALL_GROUPS) for i in range(3)]


def test_extra_file_adds_rows_to_training_and_the_name_is_used(tmp_path, monkeypatch,
                                                               capsys):
    data = tmp_path / "data"
    data.mkdir()
    rows = _tiny_rows()
    for name in ("train", "validation"):
        trainer.write_jsonl(data / (name + ".jsonl"), rows)
    extra = _extra(tmp_path, [
        _extra_row(row["id"], "Leetspeak", row["group"],
                   row["prompt"].replace("e", "3"))
        for row in rows])
    out = tmp_path / "model"
    monkeypatch.setattr(sys, "argv", [
        "train_classifier.py", "--data-dir", str(data), "--model-dir", str(out),
        "--extra", str(extra), "--name", "version B"])
    trainer.main()
    printed = capsys.readouterr().out
    assert "version B: train {} rows".format(len(rows) * 2) in printed
    assert "Leetspeak {}".format(len(rows)) in printed
    assert "Safe validation prompts flagged as harmful:" in printed
    assert (out / "model.joblib").exists()


def test_without_an_extra_file_training_uses_train_alone(tmp_path, monkeypatch,
                                                         capsys):
    data = tmp_path / "data"
    data.mkdir()
    rows = _tiny_rows()
    for name in ("train", "validation"):
        trainer.write_jsonl(data / (name + ".jsonl"), rows)
    out = tmp_path / "model"
    monkeypatch.setattr(sys, "argv", [
        "train_classifier.py", "--data-dir", str(data), "--model-dir", str(out)])
    trainer.main()
    printed = capsys.readouterr().out
    assert "version A: train {} rows".format(len(rows)) in printed
    assert "extra rows" not in printed
