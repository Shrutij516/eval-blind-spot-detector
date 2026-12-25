# Eval Blind Spot Detector

A standalone, general-purpose tool that audits a labeled dataset + a classification ruleset
for four specific blind-spot failure modes, each one taken directly from Distyl AI's own
public engineering writing (not invented, not generic):

- **Coverage**, **Density**, and **Confidence** gaps: from Distyl's blog post *"Your AI
  Feedback Loop Is Only as Strong as Your Evaluation Infrastructure"* (Aug 19, 2026)
- **Ambiguity**: from Distyl's blog post *"No One Hands You the Right Answer"* (Sep 3, 2026),
  which describes surfacing rubric ambiguity via an LLM first-pass rather than silently
  picking a label

The tool is domain-agnostic: it works on any labeled dataset + ruleset pair. It is not built
against Distyl's actual systems or data (we have no access to those) — it solves the general
version of the problem they named. See [docs/project-spec.md](docs/project-spec.md) for the
full spec.

## The tool now

Four modules, in the order a run uses them:

| # | Module | File | What it does |
|---|---|---|---|
| 1 | Coverage | [`audit/coverage.py`](audit/coverage.py) | Shows where the classifier fails, by harm group |
| 2 | Ambiguity | [`audit/ambiguity.py`](audit/ambiguity.py) | Checks the "Safe" answers, to see whether the classifier or the label was wrong |
| 3 | Density | [`audit/density.py`](audit/density.py) | Finds what the missed prompts have in common |
| 4 | Confidence | [`audit/proof.py`](audit/proof.py) | Proves or rejects each pattern on prompts Density did not see |

Coverage runs on its own and costs nothing:

```bash
python3 scripts/run_coverage_audit.py \
  --rows data/processed/audit_input_1.jsonl \
  --out results/coverage_1.json \
  --no-answer-out data/processed/coverage_1_no_answer.jsonl
```

The other three run together, because each one needs the one before it:

```bash
python3 scripts/run_audit.py --rows data/processed/audit_input_1.jsonl
```

`run_audit.py` calls the Claude API for Ambiguity and Density, so it costs money and
stops at its `--max-cost` limit. It also checks every file listed in
[`audit/frozen.json`](audit/frozen.json) before it starts, and stops if one has changed.
The classifier is not part of that check, so another version can be audited with the
same frozen tool. Neither script ever prints prompt text.

## Version 1

The first build of the tool, kept as it was. Its scripts and `evidence/` still run
unchanged.

## The four modules

Each module is independent and independently testable.

| Module | What it does | Uses an LLM? |
|---|---|---|
| [`coverage/`](coverage) | For each item, does the ruleset produce any label at all? Reports % with no match, broken down by the item's true category. | No |
| [`confidence/`](confidence) | Given a reported accuracy and sample size, computes a Wilson score confidence interval instead of presenting a point estimate as exact. Pure statistics. | No |
| [`density/`](density) | For items the ruleset couldn't classify, batches them and makes a single Claude API call (not an agent, not LangChain) to propose candidate dimensions/patterns the ruleset doesn't account for. | Yes |
| [`ambiguity/`](ambiguity) | For items where the ruleset committed to a category that disagrees with the ground-truth label, makes a single Claude API call to either commit to a label or explicitly flag "ambiguous" with a specific stated reason. | Yes |

## Install

```bash
pip install pydantic anthropic scipy scikit-learn pytest
```

The `density` and `ambiguity` modules call the Claude API directly via the `anthropic` SDK,
so `ANTHROPIC_API_KEY` must be set in the environment before running them:

```bash
export ANTHROPIC_API_KEY=sk-...
```

## Usage

Run `scripts/run_coverage.py` first — `run_density.py` and `run_confidence.py` both consume
its `coverage_result.json` output. `scripts/run_ambiguity.py` only depends on the dataset and
ruleset directly, so it can run any time after (or independently of) coverage. All scripts
accept CLI flags (via `argparse`) instead of hardcoded paths; every flag has a default that
points at the same inputs and outputs as the checked-in evidence files (the two LLM-backed scripts may not reproduce identical results, see REPORT.md section 3), so running a script with no arguments rewrites those files (and `run_density.py` and `run_ambiguity.py` also make paid API calls). Pass `--evidence-dir` to write somewhere else.

### 1. `scripts/run_coverage.py`

Computes per-category ruleset coverage/accuracy against a labeled dataset. Writes
`coverage_result.json`.

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `eval_dataset/combined_cases.json` | Path to the labeled dataset JSON |
| `--ruleset` | `ruleset.classify` | Importable module path exposing `classify(text)` |
| `--evidence-dir` | `evidence/` | Directory to write `coverage_result.json` into |

```bash
python3 scripts/run_coverage.py --dataset eval_dataset/combined_cases.json --ruleset ruleset.classify --evidence-dir evidence
```

### 2. `scripts/run_density.py`

Reads the no-match records from `coverage_result.json` and proposes missing classification
dimensions per category via a single Claude API call. Writes `density_result.json`.

| Flag | Default | Meaning |
|---|---|---|
| `--coverage-result` | `evidence/coverage_result.json` | Path to `coverage_result.json` produced by `run_coverage.py` |
| `--evidence-dir` | `evidence/` | Directory to write `density_result.json` into |

```bash
python3 scripts/run_density.py --coverage-result evidence/coverage_result.json --evidence-dir evidence
```

### 3. `scripts/run_confidence.py`

Reads per-category accuracy counts from `coverage_result.json` and computes Wilson score
confidence intervals. Writes `confidence_result.json`. No LLM call.

| Flag | Default | Meaning |
|---|---|---|
| `--coverage-result` | `evidence/coverage_result.json` | Path to `coverage_result.json` produced by `run_coverage.py` |
| `--evidence-dir` | `evidence/` | Directory to write `confidence_result.json` into |

```bash
python3 scripts/run_confidence.py --coverage-result evidence/coverage_result.json --evidence-dir evidence
```

### 4. `scripts/run_ambiguity.py`

Recomputes, directly from the dataset and ruleset, the records where the ruleset committed to
a specific category that disagrees with the ground-truth label, then asks Claude to either
commit to a label or flag the record ambiguous with a reason. Writes `ambiguity_result.json`.

Note: unlike `run_density.py`/`run_confidence.py`, this script does not read
`coverage_result.json` — it derives its record set directly from `--dataset` + `--ruleset`,
so it takes those two flags instead of `--coverage-result`.

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `eval_dataset/combined_cases.json` | Path to the labeled dataset JSON |
| `--ruleset` | `ruleset.classify` | Importable module path exposing `classify(text)` and a `RULESET` dict |
| `--evidence-dir` | `evidence/` | Directory to write `ambiguity_result.json` into |

```bash
python3 scripts/run_ambiguity.py --dataset eval_dataset/combined_cases.json --ruleset ruleset.classify --evidence-dir evidence
```

### 5. `scripts/run_ambiguity_stability.py` and `scripts/analyze_ambiguity_stability.py`

The ambiguity verdicts are not stable from call to call (see REPORT.md, section 4,
"Stability of the ambiguity verdicts"). These two scripts measure that.

`run_ambiguity_stability.py` repeats the production ambiguity call on the mismatch
records of the dataset (16 with the default dataset and ruleset) and saves every run,
with token counts and timings, to a JSON file. It makes paid API calls. Safeguards: the
output folder must be named `ambiguity_stability`, so it cannot overwrite
`evidence/ambiguity_result.json`; `--runs` is limited to 1 to 20; `--max-calls` (1 to 40)
stops the job before a call past the cap; and an existing output file is never
overwritten.

```bash
python3 scripts/run_ambiguity_stability.py --evidence-dir evidence/ambiguity_stability --runs 3 --max-calls 8 --output-name my_runs.json
```

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | `eval_dataset/combined_cases.json` | Path to the labeled dataset JSON |
| `--ruleset` | `ruleset.classify` | Importable module exposing `classify` and `RULESET` |
| `--evidence-dir` | none (required) | Output folder; must be named `ambiguity_stability` |
| `--output-name` | `runs.json` | Output file name inside `--evidence-dir` |
| `--runs` | `3` | Number of sequential runs (1 to 20) |
| `--max-calls` | `8` | Cap on real API calls across all runs (1 to 40) |

`analyze_ambiguity_stability.py` is offline and makes no API call. It reads the files
named `pilot.json` and `runs.json` in its `--evidence-dir` (these names are fixed in the
script, so a run saved under another name is not picked up), counts per-record verdict
flips, compares a 3-run majority vote with single runs, and prints cost and latency.

```bash
python3 scripts/analyze_ambiguity_stability.py --evidence-dir evidence/ambiguity_stability
```

| Flag | Default | Meaning |
|---|---|---|
| `--evidence-dir` | `evidence/ambiguity_stability` | Folder containing `pilot.json` and `runs.json` |

The checked-in runs are `evidence/ambiguity_stability/pilot.json` and `runs.json`, and
the analysis output is `analysis.txt`. The reasoning and every incident are in
`DECISIONS.md`.

## Tests

```bash
python3 -m pytest -v
```

## Tech stack

Python, Pydantic for all schemas, direct `anthropic` SDK calls for the two LLM-backed modules,
`scipy.stats` for the Wilson interval, `pytest` for tests.

See [REPORT.md](REPORT.md) for findings from a real run against
[`eval_dataset/combined_cases.json`](eval_dataset/combined_cases.json). The ambiguity section also reports a repeat-run stability check.
