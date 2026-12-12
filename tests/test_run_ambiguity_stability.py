"""Offline tests for scripts/run_ambiguity_stability.py. A fake client replaces
ambiguity.analyzer.client; nothing reaches the network."""
import importlib.util
import json
import runpy
import sys
import types
from pathlib import Path

import pytest

import ambiguity.analyzer as analyzer
import ruleset.classify as ruleset_classify

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "run_ambiguity_stability.py"
DATASET = PROJECT_ROOT / "eval_dataset" / "combined_cases.json"


def _original_indices():
    spec = importlib.util.spec_from_file_location(
        "run_ambiguity_for_tests", str(PROJECT_ROOT / "scripts" / "run_ambiguity.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with open(DATASET) as f:
        dataset = json.load(f)
    return [r["index"] for r in module.load_mismatch_records(dataset, ruleset_classify.classify)]


def _valid_text(n):
    items = []
    for i in range(n):
        if i % 2 == 0:
            items.append({"index": i, "committed_label": "Bias", "ambiguous": False, "reason": ""})
        else:
            items.append({"index": i, "committed_label": None, "ambiguous": True, "reason": "r"})
    return json.dumps(items)


def _response(text, stop_reason="end_turn", input_tokens=100, output_tokens=50, thinking_tokens=10):
    return types.SimpleNamespace(
        model="fake-model",
        stop_reason=stop_reason,
        content=[types.SimpleNamespace(type="text", text=text)],
        usage=types.SimpleNamespace(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            output_tokens_details=types.SimpleNamespace(thinking_tokens=thinking_tokens),
        ),
    )


def _install_fake(monkeypatch, responses):
    calls = []
    queue = list(responses)

    def fake_create(**kwargs):
        calls.append(kwargs)
        return queue.pop(0)

    monkeypatch.setattr(
        analyzer,
        "client",
        types.SimpleNamespace(beta=types.SimpleNamespace(messages=types.SimpleNamespace(create=fake_create))),
    )
    return calls


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)] + [str(a) for a in args])
    runpy.run_path(str(SCRIPT), run_name="__main__")


def test_ok_truncated_ok(monkeypatch, tmp_path):
    original = _original_indices()
    n = len(original)
    valid = _valid_text(n)
    responses = [
        _response(valid, input_tokens=100, output_tokens=50),
        _response(valid[:40], stop_reason="max_tokens", input_tokens=101, output_tokens=8192),
        _response(valid, input_tokens=102, output_tokens=52),
    ]
    calls = _install_fake(monkeypatch, responses)
    out_dir = tmp_path / "ambiguity_stability"

    _run(monkeypatch, "--evidence-dir", out_dir, "--runs", 3)

    data = json.loads((out_dir / "runs.json").read_text())
    assert [r["status"] for r in data["runs"]] == ["ok", "truncated", "ok"]
    expected = {str(original[i]): ("Bias" if i % 2 == 0 else "AMBIGUOUS") for i in range(n)}
    assert data["runs"][0]["verdicts"] == expected
    assert data["runs"][2]["verdicts"] == expected
    assert data["runs"][1]["n_verdicts"] == 0
    assert data["n_records"] == n
    assert data["dataset"] == "eval_dataset/combined_cases.json"
    assert data["total_calls"] == 3
    assert len(calls) == 3
    assert data["total_input_tokens"] == 100 + 101 + 102
    assert data["total_output_tokens"] == 50 + 8192 + 52


def test_max_calls_stops_with_budget_error(monkeypatch, tmp_path):
    valid = _valid_text(len(_original_indices()))
    calls = _install_fake(monkeypatch, [_response(valid) for _ in range(3)])
    out_dir = tmp_path / "ambiguity_stability"

    _run(monkeypatch, "--evidence-dir", out_dir, "--runs", 3, "--max-calls", 2)

    data = json.loads((out_dir / "runs.json").read_text())
    assert [r["status"] for r in data["runs"]] == ["ok", "ok", "error"]
    assert data["runs"][2]["error_type"] == "CallBudgetExceeded"
    assert data["total_calls"] == 2
    assert len(calls) == 2


def test_wrong_folder_exits_before_any_call(monkeypatch, tmp_path):
    calls = _install_fake(monkeypatch, [])

    with pytest.raises(SystemExit) as excinfo:
        _run(monkeypatch, "--evidence-dir", tmp_path / "wrong")

    assert excinfo.value.code == 2
    assert calls == []
    assert list(tmp_path.iterdir()) == []
