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
pip install pydantic anthropic scipy pytest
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
reproduces the checked-in evidence files, so running any script with no arguments is safe.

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

## Tests

```bash
python3 -m pytest -v
```

## Tech stack

Python, Pydantic for all schemas, direct `anthropic` SDK calls for the two LLM-backed modules,
`scipy.stats` for the Wilson interval, `pytest` for tests.

See [REPORT.md](REPORT.md) for findings from a real run against
[`eval_dataset/combined_cases.json`](eval_dataset/combined_cases.json).
