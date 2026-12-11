# DECISIONS

## Decisions
D1 (Dec 11 2026): Work on branch ambiguity-stability in the same local folder.
Add new code only as new files; do not modify existing files. Experiment
outputs go in evidence/ambiguity_stability/. Reason: the existing code and
evidence match REPORT.md and must stay untouched; git history is the
before-and-after.
D2 (Dec 11 2026): New code must run on Python 3.9.6 (no X | Y type unions, no
match statements). Reason: system Python is 3.9.6.
D3 (Dec 11 2026): Stage explicit file paths only; never use git add . or
git add -A. Reason: untracked non-code files exist in the repo root.

## Incidents
I1 (reviewer mistake): reviewer said the confidence module uses an LLM. Only
density and ambiguity do.
I2 (reviewer mistake): reviewer assumed DECISIONS.md might already exist; it
did not.
I3 (environment): untracked non-code files in the repo root ("Claude outputs/"
and Eval_Blind_Spot_Detector_Story_Bank.md), not covered by .gitignore.
I4 (operator): Claude Code added a Co-Authored-By trailer to the DECISIONS.md
commit without being asked. Kept, since it is accurate.
I5 (observation): ambiguity reason text refers to positions within the API
batch, while the stored index is the dataset index; the mapping happens in two
places (ambiguity/analyzer.py:179-180 and scripts/run_ambiguity.py:88 and :98).
Experiment code must key on dataset index plus verdict, never reason text.
