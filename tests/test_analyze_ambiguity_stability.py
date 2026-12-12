"""Offline tests for scripts/analyze_ambiguity_stability.py on a small synthetic fixture."""
import importlib.util
import json
from pathlib import Path

from ambiguity.stability import AMBIGUOUS_KEY, NO_MAJORITY

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "analyze_ambiguity_stability.py"

_spec = importlib.util.spec_from_file_location("analyze_ambiguity_stability", str(SCRIPT))
analyze = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analyze)


def _run(run_id, status, verdicts, elapsed=10.0, input_tokens=1000, output_tokens=500):
    return {
        "run_id": run_id,
        "status": status,
        "verdicts": {str(k): v for k, v in verdicts.items()},
        "calls": [{"stop_reason": "max_tokens" if status == "truncated" else "end_turn",
                   "input_tokens": input_tokens, "output_tokens": output_tokens}],
        "elapsed_s_total": elapsed,
    }


# Record 1 is stable; record 2 flips (AMBIGUOUS vs B); record 3 gets three different keys.
FIXTURE = [
    ("runs#0", _run(0, "ok", {1: "A", 2: AMBIGUOUS_KEY, 3: "X"})),
    ("runs#1", _run(1, "truncated", {})),
    ("runs#2", _run(2, "ok", {1: "A", 2: "B", 3: "Y"})),
    ("runs#3", _run(3, "ok", {1: "A", 2: AMBIGUOUS_KEY, 3: "Z"})),
]


def test_truncated_run_is_excluded():
    ok = analyze.usable(FIXTURE)
    assert [label for label, _ in ok] == ["runs#0", "runs#2", "runs#3"]


def test_stable_and_flipping_records():
    assert analyze.baseline_flips(analyze.usable(FIXTURE)) == [2, 3]


def test_ensemble_majority_and_no_majority():
    ens = analyze.ensemble(analyze.usable(FIXTURE))
    assert ens["groups"] == [["runs#0", "runs#2", "runs#3"]]
    assert ens["leftover"] == []
    assert ens["votes"] == [{1: "A", 2: AMBIGUOUS_KEY, 3: NO_MAJORITY}]
    assert ens["no_majority"] == [1]
    assert ens["flips"] == []


def test_leftover_runs_are_reported():
    four = analyze.usable(FIXTURE) + [("runs#4", _run(4, "ok", {1: "A", 2: "B", 3: "X"}))]
    ens = analyze.ensemble(four)
    assert len(ens["groups"]) == 1
    assert ens["leftover"] == ["runs#4"]


def test_subset_enumeration_count_and_values():
    five = analyze.usable(FIXTURE) + [
        ("runs#4", _run(4, "ok", {1: "A", 2: "B", 3: "X"})),
        ("runs#5", _run(5, "ok", {1: "A", 2: "B", 3: "X"})),
    ]
    counts = analyze.subset_flip_counts(five, 3)
    assert len(counts) == 10  # C(5, 3)
    # Record 1 never flips; record 2 always flips unless all three picks agree on it.
    assert max(counts) == 2
    assert all(0 <= c <= 2 for c in counts)


def test_subset_of_identical_runs_has_no_flips():
    same = [(f"runs#{i}", _run(i, "ok", {1: "A", 2: "B"})) for i in range(4)]
    assert analyze.subset_flip_counts(same, 2) == [0] * 6  # C(4, 2)


def test_report_runs_end_to_end(tmp_path, capsys):
    pilot = {"n_records": 3, "runs": [_run(0, "ok", {1: "A", 2: "B", 3: "X"})]}
    runs = {"n_records": 3, "runs": [run for _, run in FIXTURE]}
    (tmp_path / "pilot.json").write_text(json.dumps(pilot))
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    analyze.main(["--evidence-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "pooled: usable=4 unusable=1" in out
    assert "groups=1; leftover runs not used: ['runs#3']" in out
    assert "Matched comparison (D13)" in out
    assert "Known limits (D13)" in out


def test_script_does_not_import_the_api_client():
    import_lines = [line.strip() for line in SCRIPT.read_text().splitlines()
                    if line.strip().startswith(("import ", "from "))]
    assert not any("anthropic" in line for line in import_lines)
    assert not any("ambiguity.analyzer" in line for line in import_lines)
