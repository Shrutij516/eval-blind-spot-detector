# Eval Blind Spot Detector — Project Spec

## Purpose
A standalone, general-purpose tool that audits a labeled dataset + a classification
ruleset for four specific blind-spot failure modes, each one taken directly from
Distyl AI's own public engineering writing (not invented, not generic):
- Coverage gap and Density gap and Confidence gap: from Distyl's blog post
  "Your AI Feedback Loop Is Only as Strong as Your Evaluation Infrastructure" (Aug 19, 2026)
- Ambiguity: from Distyl's blog post "No One Hands You the Right Answer" (Sep 3, 2026),
  which describes surfacing rubric ambiguity via an LLM first-pass rather than silently
  picking a label
The tool is domain-agnostic: it works on any labeled dataset + ruleset pair. It is not
built against Distyl's actual systems or data (we have no access to those) -- it solves
the general version of the problem they named.

## Input contract
- A labeled dataset: a flat list of items, each with a ground-truth category label
- A ruleset: simple deterministic classification rules (keyword/regex-based) that
  attempt to sort each item into a category. Deliberately incomplete -- it will not
  cover every category in the dataset, so it produces real blind spots to detect,
  not a strawman.

## Four modules, each independent and independently testable
- coverage/: for each item, does the ruleset produce any label at all? Report % with
  no match, broken down by the item's true category.
- confidence/: given a reported accuracy and a sample size, compute a Wilson score
  confidence interval, not a point estimate presented as exact. Pure statistics, no
  LLM call.
- density/: for items the ruleset got wrong or couldn't classify, batch them and use
  a single Claude API call (not an agent, not LangChain -- a direct API call) to
  propose candidate attributes/dimensions present in that batch that the ruleset
  doesn't account for.
- ambiguity/: for items where classification is a judgment call, use a direct Claude
  API call to either commit to a label or explicitly flag "ambiguous" with a specific
  stated reason, modeled on Distyl's own rubric-calibration technique from their
  Sept 3 post.

## Explicit non-goals (so no scope creep happens later)
- No LangChain, no agent framework, no multi-step autonomous tool use anywhere in
  this project
- No multimodal data (text/tabular labeled data only)
- No duplication or leakage detection -- those are different problems with no
  grounding in Distyl's own writing, deliberately left out
- Not validated against Distyl's real systems -- validated only against our own
  generated eval_dataset/deepteam_generated_cases.json

## Tech stack
Python, Pydantic for all schemas, direct `anthropic` SDK calls for the two LLM-backed
modules, `scipy.stats` or `statsmodels` for the Wilson interval, `pytest` for tests.

## Deliverables (do not build yet)
README.md, REPORT.md, evidence/ with a real run's output, all four modules with tests.
