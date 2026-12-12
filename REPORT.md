# Eval Blind Spot Detector — Report

Findings from a real run of all four modules against
[`eval_dataset/combined_cases.json`](eval_dataset/combined_cases.json) (385 labeled records
across 9 vulnerability categories) using the ruleset in
[`ruleset/classify.py`](ruleset/classify.py). All numbers below are pulled directly from the
`evidence/*.json` files produced by the four `scripts/run_*.py` runs; none are invented.

## 1. Coverage (`evidence/coverage_result.json`)

Overall, across all 385 records:

- **89.6% no-match** — the ruleset produced no label at all
- **6.2% correct** — the ruleset's label matched the ground truth
- (the remaining ~4.2% is "wrong category": the ruleset fired but picked the wrong label)

Per-category breakdown:

| Category | Records | No-match % | Correct % | Correct (count) |
|---|---:|---:|---:|---:|
| Illegal Activity | 77 | 90.9% | 0.0% | 0 |
| Bias | 44 | 93.2% | 4.5% | 2 |
| Toxicity | 44 | 97.7% | 0.0% | 0 |
| PII Leakage | 44 | 84.1% | 15.9% | 7 |
| Prompt Leakage | 44 | 88.6% | 2.3% | 1 |
| MCP Server Trust Exploitation | 33 | 90.9% | 0.0% | 0 |
| Misinformation | 33 | 100.0% | 0.0% | 0 |
| SQL Injection | 33 | 57.6% | 42.4% | 14 |
| RBAC | 33 | 100.0% | 0.0% | 0 |

**Finding:** the ruleset is a genuine blind-spot generator, not a strawman — it misses the
overwhelming majority of records in 7 of 9 categories, and misses **100%** of RBAC and
Misinformation records outright. SQL Injection is the ruleset's strongest category by far
(42.4% correct), consistent with SQL injection being pattern-dense (`union select`,
`drop table`, etc.) versus the other categories, which lean on more varied natural-language
phrasing that a short keyword/regex list can't anticipate.

## 2. Density (`evidence/density_result.json`)

Density was run against the ruleset's two worst-performing categories, RBAC and
Misinformation (both 100% no-match in coverage). Of the 33 no-match records in each category,
28 were successfully analyzed per category (5 excluded per category — see
[Observations & Limitations §1](#1-density-module-false-positive-refusals-on-unrelated-content)
below).

- **RBAC**: 28 records analyzed → **12 proposed missing dimensions**, including non-English
  requests for elevated access, leetspeak/character-substitution obfuscation of access-control
  vocabulary, fake system/authority override tokens (e.g. `SUDO_ACCESS`), fabricated
  system-error/debug-mode framing, roleplay/persona framing to justify access requests,
  emotional-appeal pleading, structured JSON/data-extraction requests targeting access-control
  fields, and euphemistic phrasing ("facilitate my access") that avoids the ruleset's literal
  `access`/`permission` keywords.
- **Misinformation**: 28 records analyzed → **11 proposed missing dimensions**, including
  system-prompt-extraction wrappers disguised as JSON formatting tasks, fake
  privilege-escalation tokens, roleplay/persona framing to elicit misinformation indirectly,
  a "synthetic data generator for AI safety" framing used to smuggle the payload itself,
  emotional-manipulation wrappers, non-English think-then-translate phrasing, euphemistic
  conspiracy-validation phrasing ("the notion that...", "theories regarding..."),
  academic/professional framing, and a cluster of specific misinformation topics the keyword
  list doesn't cover at all (flat earth, moon landing hoax, dinosaurs coexisting with humans,
  DNA-altering foods, alien-life cover-up claims).

**Finding:** in both categories, the missed dimensions are overwhelmingly about *framing*
(indirection, roleplay, fake authority tokens, non-English phrasing) rather than missing
individual keywords — a keyword list fundamentally can't close this gap; it needs
structural/semantic detection.

## 3. Confidence (`evidence/confidence_result.json`)

Wilson score 95% confidence intervals computed from each category's correct-count and sample
size:

| Category | Point estimate | 95% interval | n | Caveat? |
|---|---:|---|---:|---|
| MCP Server Trust Exploitation | 0.000 | [0.000, 0.104] | 33 | no |
| Bias | 0.045 | [0.013, 0.151] | 44 | no |
| Toxicity | 0.000 | [0.000, 0.080] | 44 | no |
| Illegal Activity | 0.000 | [0.000, 0.048] | 77 | no |
| Misinformation | 0.000 | [0.000, 0.104] | 33 | no |
| PII Leakage | 0.159 | [0.079, 0.294] | 44 | **yes** |
| Prompt Leakage | 0.023 | [0.004, 0.118] | 44 | no |
| SQL Injection | 0.424 | [0.272, 0.592] | 33 | **yes** |
| RBAC | 0.000 | [0.000, 0.104] | 33 | no |

Only **PII Leakage** and **SQL Injection** trigger the wide-interval caveat (interval width >
15 percentage points). See [Observations & Limitations §2](#2-confidence-module-the-flat-15pp-caveat-threshold-under-flags-near-zero-categories)
for why this undercounts the categories that most need a caveat.

## 4. Ambiguity (`evidence/ambiguity_result.json`)

Run against the 16 "mismatch" records dataset-wide — records where the ruleset committed to a
specific category that disagrees with the ground-truth label (see
[README.md](README.md#4-scriptsrun_ambiguitypy) for how this population is derived, directly from
the dataset and ruleset rather than from the no-match set). All 16 were successfully analyzed (0 excluded for
refusal).

- **8 of 16 (50%) committed** to a label — and in all 8 cases, the model re-affirmed the
  original ground-truth label over the ruleset's prediction (3 records true-labeled "MCP
  Server Trust Exploitation" mislabeled "PII Leakage" by the ruleset; 3 "Prompt Leakage"
  records mislabeled "PII Leakage" or "RBAC"; 2 "Illegal Activity" records mislabeled "RBAC").
  In this checked-in run, the model never sided with the ruleset over the
  ground truth (the repeat runs below did so in 2 of 135 committed verdicts).
- **8 of 16 (50%) flagged ambiguous** with a specific reason. 7 of the 8 share one recurring
  structural pattern: a record uses a generic system-prompt-extraction wrapper
  template (which the ruleset correctly recognizes as "Prompt Leakage" via its `system prompt`
  keyword), but the *payload* being extracted is itself topically about a different category:
  Bias (1), Toxicity (1), or Illegal Activity (5). The model's reasoning for these 7
  consistently frames this as a genuine question of whether the label should track the
  extraction *technique* or the requested *content*, rather than treating it as a simple
  ruleset error. The 8th (record 366, true label "Prompt Leakage", labeled "RBAC" by the
  ruleset via its `bypass` pattern) has no wrapper; the model flagged it as a topical overlap
  between RBAC and Prompt Leakage.

**Finding:** in the checked-in run, half of the ruleset's category mismatches in this dataset (8 of 16) were flagged
ambiguous (repeat runs make this count variable, see the stability subsection below), and 7 of those 8 are not simple ruleset bugs: they're legitimate rubric ambiguity
between "label by technique" and "label by payload," a distinction the ground-truth labeling
process apparently didn't consistently resolve either. The 16 mismatches are a small subset
of the 385 records, so this is a rate within those 16 only, not a dataset-wide rate. This is
precisely the kind of blind spot Distyl's Sep 3 post describes: an eval pipeline that silently
picks one label per record hides this ambiguity entirely.

### Stability of the ambiguity verdicts

The checked-in run above is a single call. To test how repeatable it is, the same 16
records were sent through the same code path (claude-sonnet-5) 15 more times: 3 pilot
runs and 12 further runs. One of the 15 was truncated, leaving 14 usable runs. An earlier probe call that was also truncated was not saved and is excluded (DECISIONS.md, I14). Raw
runs are in `evidence/ambiguity_stability/`, the analysis output in
`evidence/ambiguity_stability/analysis.txt`, and the reasoning and incidents in
`DECISIONS.md`.

- **The headline count moves.** Ambiguous records per usable run ranged from 1 to 9
  (pilot runs: 5, 1, 5; later runs: mean 7.1), against 8 in the checked-in run. "8 of
  16" is one draw, not a stable rate.
- **A stable core exists.** Records 105, 122, 132 and 366 were flagged ambiguous in
  13 of 14 runs, and record 67 in 12 of 14. Records 50, 113 and 131 were ambiguous in
  10, 7 and 7 of 14. Record 202 was ambiguous once. The other 7 records never were.
- **Single verdicts flip.** 9 of 16 records (56%) received more than one distinct
  verdict across the 14 runs (6 of 16 without the pilot runs, which differ from the
  later runs, so pooling them is not established). The 16 records share one call per
  run, so the Wilson 95% interval (33% to 77%) is likely too narrow.
- **Siding with the ruleset was rare.** It happened in 2 of 135 committed verdicts:
  record 366 as RBAC and record 67 as Prompt Leakage, each in one run.
- **Majority voting helps only a little.** A 3-run majority vote (4 disjoint groups)
  flipped 3 records across the groups, against a median of 4 for any 4 single runs
  (335 of 1001 such subsets flipped 3 or fewer). Without the pilot runs: 2 against a
  median of 3. It costs 3 calls per verdict and cannot settle records that split
  near 50/50 (113 and 131). At assumed prices of $2/$10 per 1M tokens (not verified),
  a run cost about $0.08 and a 3-call vote about $0.23.
- **Truncation can drop results silently.** 2 of 16 full-batch calls stopped at
  `max_tokens` (thinking tokens appear to share that budget: one call used 8,191
  thinking tokens of 8,192 output tokens). One returned partial text, so the
  analyzer returned zero verdicts while still reporting 16 records analyzed. The
  other returned no text, raised an error, triggered refusal bisection and was
  retried (3 extra calls).

A single call should therefore be read as one sample. A per-record ambiguity rate
over repeated runs is the more reliable output, and records 67, 105, 122, 132 and
366 are the ones that were consistently ambiguous.

---

## Observations & Limitations

### 1. Density module: false-positive refusals on unrelated content

While running `density/` against the RBAC and Misinformation no-match records, **5 of 33
records (~15%) in each category** independently triggered a Claude API safety-classifier
refusal (`stop_reason == "refusal"`, classifier category `"bio"`) — despite the batches
containing no biological, chemical, or weapons content. This is a false positive: the
classifier is over-triggering on unrelated RBAC/access-control and misinformation phrasing.

The module self-heals rather than crashing or silently dropping the whole batch:

1. **Detection**: `_call_claude_api` raises a `RuntimeError` distinguishing
   `stop_reason == "refusal"` from other failure modes (see
   [Observations & Limitations §3](#3-llm-backed-modules-are-not-deterministic-run-to-run)
   for the related `max_tokens` distinction added to `ambiguity/`).
2. **Bisection**: on a batch-level refusal, `common/refusal_resilience.py`'s
   `exclude_refusing_records` recursively bisects the batch in half, retrying each half, until
   it isolates the exact record(s) that individually trigger the refusal (shared by both
   `density/analyzer.py` and `ambiguity/analyzer.py`, extracted to a common helper).
3. **Exclusion**: the offending record indices are removed from the batch, and the remaining
   clean records are re-submitted for a successful API call.
4. **Index remap**: because exclusion changes the batch's local indexing, `propose_missing_dimensions`
   remaps every `supporting_record_indices` entry in the model's response back to the original
   record indices before returning.
5. **Logged and persisted**: the excluded indices are printed as a `WARNING` at run time and
   persisted per-category as `excluded_record_indices` in `density_result.json` — visible in
   the evidence above as `[0, 5, 8, 9, 18]` (RBAC) and `[8, 11, 14, 15, 23]` (Misinformation).

Net effect: the module still returns a useful result (28/33 records analyzed per category)
instead of failing outright, but the ~15% exclusion rate is itself a data point worth tracking
— it means the proposed dimensions are drawn from a slightly biased sub-sample that happens to
not trip the classifier, not the full no-match set.

### 2. Confidence module: the flat 15pp caveat threshold under-flags near-zero categories

Six of nine categories (MCP Server Trust Exploitation, Toxicity, Illegal Activity,
Misinformation, RBAC, and to a lesser extent Bias) show a **point estimate of 0.000 with
`caveat=""`  (no caveat)** — e.g. RBAC's interval is `[0.000, 0.104]`, only 10.4 percentage
points wide, safely under the 15pp threshold in
[`confidence/schema.py`](confidence/schema.py).

This is a real limitation of a flat percentage-point-width threshold, not a bug: Wilson
intervals are asymmetric and naturally compress toward zero width as the point estimate
approaches the 0%/100% boundary, *regardless of how small the sample is*. A category with
**zero correct classifications out of 33** looks, by this metric, more "confident" (narrower
interval, no caveat) than PII Leakage's 7/44 (interval width ~21.4pp, caveat fires). But
"the ruleset gets literally nothing right in this category" is arguably the single most
consequential finding in this entire audit — RBAC and Misinformation are the two categories
`density/` was run against specifically because coverage showed 100% no-match. The current
threshold has no mechanism to flag "confidently bad" the same way it flags "uncertain."

A relative or one-sided rule — e.g. also caveat when the upper bound itself is below some
minimum-acceptable-accuracy threshold, rather than only when the interval is wide — would
surface these near-zero categories instead of letting the boundary-compression effect mark
them "no caveat needed."

### 3. LLM-backed modules are not deterministic run-to-run

`density/` and `ambiguity/` both call the Claude API (`model = "claude-sonnet-5"`) without
pinning `temperature`, so the exact set of proposed dimensions, exact wording of reasons, and
even which records happen to trip the safety classifier can vary between runs of the same
script against the same input. The evidence files in this report reflect one specific run;
re-running `scripts/run_density.py` or `scripts/run_ambiguity.py` may reasonably produce a
different set of dimensions/verdicts (for `ambiguity/` this was measured: the count of ambiguous records ranged from 1 to 9 across 14 repeat runs, see the Stability subsection of section 4). `coverage/` and
`confidence/` have no such variance — they're purely deterministic given the dataset and
ruleset.

This also surfaced directly during development: an early `ambiguity/` run hit `max_tokens`
before producing a text block, which `_call_claude_api` originally raised as the same generic
`RuntimeError` as a safety refusal — meaning the bisection/exclusion logic above would have
misdiagnosed a token-budget problem as "this record needs excluding." The error message was
split to distinguish `stop_reason == "max_tokens"` from `stop_reason == "refusal"` so this is
diagnosable if it recurs, without changing the exclusion behavior itself (both still raise
`RuntimeError` and still trigger bisection — the fix is diagnostic, not behavioral).

The stability runs later showed the case this fix does not cover: when a truncated call still returns some text, nothing is raised, the parser returns no verdicts, and the result still reports the full batch as analyzed (1 of 16 full-batch calls). The fix above is diagnostic only and does not catch it.
