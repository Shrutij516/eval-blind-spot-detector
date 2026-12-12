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
D4 (Dec 11 2026): REPORT.md factual corrections in the ambiguity section (7 of
8 wrapper pattern, scope of the 50% rate, README pointer wording) are an
exception to D1: wording fixes only, no change to results or evidence files,
committed separately. Reason: the report must match
evidence/ambiguity_result.json and the dataset.
D5 (Dec 11 2026): every live run of scripts/run_ambiguity.py or new scripts
must pass --evidence-dir evidence/ambiguity_stability explicitly. Reason: I10.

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
I6 (environment): ANTHROPIC_API_KEY is set in the shell but the API rejected it
(401 invalid x-api-key, request id req_011Chvjav2DYQ2M1NFyHSA5m). The probe
made no model call. The key must be replaced by its owner; it is never printed
or stored in the repo.
I7 (reviewer gap): the first recon only checked that the key was set, not that
it was valid. Validate credentials with a cheap check before live calls.
I8 (pre-existing error): REPORT.md line 102 says all 8 ambiguous cases share
the extraction-wrapper pattern. Record 366 (ruleset=RBAC) does not, so it is
7 of 8. Fix pending.
I9 (reviewer assumption): the reviewer assumed Claude Code ran in a Terminal.
It runs in the desktop app, which may not read ~/.zshrc, so after replacing the
key a fresh session and a status-code check were needed.
I10 (pre-existing doc error): README.md line 48 says running any script with no
arguments is safe. scripts/run_ambiguity.py writes ambiguity_result.json into
--evidence-dir with open(..., "w") and the default is evidence/, so a
no-argument run overwrites the checked-in evidence (code lines 101-104).
I11 (pre-existing doc error): REPORT.md line 93 says the README explains why
this population is used; the README explains how it is derived, not why.
I6 update: the old key had expired. A new key was created and verified (status
code 200 from the models endpoint, from inside this app session).
I12 (operator slip): the first attempt to edit DECISIONS.md was a muddled
script that wrote nothing; the file was confirmed unchanged and the edit was
redone with the Edit tool.
