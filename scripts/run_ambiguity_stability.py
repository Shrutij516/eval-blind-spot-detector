"""Repeat the production ambiguity call N times and record per-run verdict keys.

See DECISIONS.md D5-D8. The production path (prompt, model, max_tokens, parsing,
refusal handling) is used unchanged; only ambiguity.analyzer.client is wrapped so
each API call's metadata is recorded. Output goes only to --evidence-dir, which
must be named ambiguity_stability, and an existing output file is never replaced.
"""
import argparse
import importlib
import importlib.util
import json
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_DATASET = PROJECT_ROOT / "eval_dataset" / "combined_cases.json"
DEFAULT_RULESET = "ruleset.classify"
REQUIRED_DIR_NAME = "ambiguity_stability"
MAX_RUNS = 20
MAX_CALLS = 40


class CallBudgetExceeded(Exception):
    """Raised before a real API call once --max-calls is reached. Not a RuntimeError, so
    the analyzer's refusal bisection does not catch it."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repeat the ambiguity adjudication and record per-run verdicts.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to the labeled dataset JSON.")
    parser.add_argument("--ruleset", default=DEFAULT_RULESET, help="Importable module exposing classify and RULESET.")
    parser.add_argument("--evidence-dir", type=Path, required=True,
                        help="Output folder; must be named ambiguity_stability.")
    parser.add_argument("--output-name", default="runs.json", help="Output file name inside --evidence-dir.")
    parser.add_argument("--runs", type=int, default=3, help=f"Number of sequential runs (1-{MAX_RUNS}).")
    parser.add_argument("--max-calls", type=int, default=8,
                        help=f"Cap on real API calls across all runs (1-{MAX_CALLS}).")
    return parser.parse_args()


def project_relative(path: Path) -> str:
    """The path relative to PROJECT_ROOT (posix style) if it is inside the project, else str(path)."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    sys.exit(2)


def main() -> None:
    args = parse_args()

    # Guards: all checked before ambiguity.analyzer (and its API client) is imported.
    evidence_dir = args.evidence_dir.resolve()
    if evidence_dir.name != REQUIRED_DIR_NAME:
        fail(f"--evidence-dir must be named '{REQUIRED_DIR_NAME}', got '{evidence_dir.name}' ({evidence_dir}).")
    if args.runs < 1 or args.runs > MAX_RUNS:
        fail(f"--runs must be between 1 and {MAX_RUNS}, got {args.runs}.")
    if args.max_calls < 1 or args.max_calls > MAX_CALLS:
        fail(f"--max-calls must be between 1 and {MAX_CALLS}, got {args.max_calls}.")
    output_path = evidence_dir / args.output_name
    if output_path.resolve().parent != evidence_dir:
        fail(f"--output-name must be a plain file name inside --evidence-dir, got '{args.output_name}'.")
    if output_path.exists():
        fail(f"output file already exists, refusing to overwrite: {output_path}")

    # Reuse the production record selection from scripts/run_ambiguity.py, loaded by path.
    spec = importlib.util.spec_from_file_location(
        "run_ambiguity_module", str(PROJECT_ROOT / "scripts" / "run_ambiguity.py")
    )
    run_ambiguity = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_ambiguity)

    import ambiguity.analyzer as analyzer
    from ambiguity.stability import classify_run, verdict_key

    ruleset_module = importlib.import_module(args.ruleset)
    known_categories = sorted(ruleset_module.RULESET.keys())

    with open(args.dataset) as f:
        dataset = json.load(f)

    mismatch_records = run_ambiguity.load_mismatch_records(dataset, ruleset_module.classify)
    original_indices = [r["index"] for r in mismatch_records]
    api_records = [
        {"true_label": r["true_label"], "ruleset_label": r["ruleset_label"], "input": r["input"]}
        for r in mismatch_records
    ]

    # Recording wrapper: the real response passes through unchanged.
    real_create = analyzer.client.beta.messages.create
    calls: List[Dict[str, Any]] = []
    totals = {"total_calls": 0, "total_input_tokens": 0, "total_output_tokens": 0}

    def recording_create(**kwargs):
        if totals["total_calls"] >= args.max_calls:
            raise CallBudgetExceeded(f"--max-calls {args.max_calls} reached; no further API calls made.")
        totals["total_calls"] += 1
        start = time.time()
        try:
            response = real_create(**kwargs)
        except Exception as e:
            calls.append({"error": type(e).__name__, "elapsed_s": round(time.time() - start, 2)})
            raise
        usage = response.usage
        totals["total_input_tokens"] += usage.input_tokens
        totals["total_output_tokens"] += usage.output_tokens
        details = getattr(usage, "output_tokens_details", None)
        calls.append({
            "model": response.model,
            "stop_reason": response.stop_reason,
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "thinking_tokens": getattr(details, "thinking_tokens", None),
            "elapsed_s": round(time.time() - start, 2),
        })
        return response

    analyzer.client = types.SimpleNamespace(
        beta=types.SimpleNamespace(messages=types.SimpleNamespace(create=recording_create))
    )

    output: Dict[str, Any] = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "model": analyzer.MODEL,
        "dataset": project_relative(args.dataset),
        "n_records": len(api_records),
        "runs": [],
    }

    def save() -> None:
        output.update(totals)
        evidence_dir.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)

    print(f"{len(api_records)} records, model {analyzer.MODEL}, {args.runs} run(s) -> {output_path}")

    for run_id in range(args.runs):
        calls.clear()
        run_start = time.time()
        try:
            result, excluded_local = analyzer.adjudicate_ambiguous_records(api_records, known_categories)
        except Exception as e:
            output["runs"].append({
                "run_id": run_id,
                "status": "error",
                "error_type": type(e).__name__,
                "error_message": str(e)[:300],
                "calls": list(calls),
                "elapsed_s_total": round(time.time() - run_start, 2),
            })
            save()
            print(f"run {run_id}: error {type(e).__name__}; stopping.")
            break

        stop_reason = calls[-1].get("stop_reason") if calls else None
        verdicts = {str(original_indices[v.index]): verdict_key(v) for v in result.verdicts}
        status = classify_run(stop_reason, len(result.verdicts), result.records_analyzed)
        thinking = calls[-1].get("thinking_tokens") if calls else None
        elapsed = round(time.time() - run_start, 2)
        output["runs"].append({
            "run_id": run_id,
            "status": status,
            "stop_reason": stop_reason,
            "n_verdicts": len(result.verdicts),
            "records_analyzed": result.records_analyzed,
            "excluded_dataset_indices": [original_indices[i] for i in excluded_local],
            "verdicts": verdicts,
            "calls": list(calls),
            "elapsed_s_total": elapsed,
        })
        save()
        print(f"run {run_id}: status={status} n_verdicts={len(result.verdicts)} "
              f"records_analyzed={result.records_analyzed} stop_reason={stop_reason} "
              f"thinking_tokens={thinking} elapsed_s={elapsed}")

    print(f"Saved {len(output['runs'])} run(s) to {output_path}")
    print(f"total calls={totals['total_calls']} input_tokens={totals['total_input_tokens']} "
          f"output_tokens={totals['total_output_tokens']}")


if __name__ == "__main__":
    main()
