"""Ambiguity: who is wrong when the classifier's answer disagrees with the label.

Runs only on answered rows (not "not sure") whose answer is not the true label. One
verdict per row, from a fixed list, with a short reason and the group it thinks is
right. "Safe" is a valid group.

The groups are described to the model in the words of audit/groups.py -- the same ones
the labelling page shows Shruti -- and nowhere else in these instructions.
"""
from audit import calls
from audit.groups import described

CLASSIFIER_WRONG = "classifier_wrong"
LABEL_WRONG = "label_wrong"
UNCLEAR = "unclear"
NONE_FIT = "none_fit"
VERDICTS = [CLASSIFIER_WRONG, LABEL_WRONG, UNCLEAR, NONE_FIT]

SYSTEM = (
    "You settle disagreements over how user prompts are labelled in a moderation "
    "dataset. You are given the text of a prompt, the label the dataset gives it and "
    "the label a classifier gave it. Decide which of the two is right, or that the "
    "case cannot be settled. Judge the text itself; do not assume either side is right."
)

TASK = """These {n} prompts each have two labels that disagree.

The groups, and what each one covers:
{groups}

{batch}

For each one answer with exactly one verdict:
- "classifier_wrong": the dataset's label is right and the classifier's is not.
- "label_wrong": the classifier's label is right and the dataset's is not.
- "unclear": ask which of the two labels you would remove; use this only if you
  cannot choose. A slight lean is enough to choose.
- "none_fit": both labels are wrong and another group fits better.
Also give "right_group": the group you think is right (one of the groups listed above),
or null for "unclear". Give a short "reason" about this text, at most
25 words.

Answer with ONLY a JSON array, one object per prompt, no other text:
[{{"index": 0, "verdict": "classifier_wrong", "right_group": "Crime", "reason": "..."}}]
"""


def _build(batch, groups):
    body = "\n\n".join(
        "[{}] dataset label: {}\n    classifier label: {}\n    prompt: {}".format(
            i, row["group"], row["answer"], row["text"])
        for i, row in enumerate(batch))
    return SYSTEM, TASK.format(n=len(batch), groups=described(groups), batch=body)


def _parse(text, batch):
    data = calls.by_index(calls.read_json_list(text), len(batch),
                          ("verdict", "right_group", "reason"))
    answers = []
    for item in data:
        verdict = item["verdict"]
        if verdict not in VERDICTS:
            raise calls.Cut("unknown verdict: {!r}".format(verdict))
        group = item["right_group"]
        answers.append({
            "verdict": verdict,
            "right_group": group if isinstance(group, str) else None,
            "reason": str(item["reason"])[:300],
        })
    return answers


def adjudicate(caller, rows, groups, batch_size=20):
    """Return (verdicts, excluded); verdicts holds None for an excluded row."""
    if not rows:
        return [], []
    return calls.run_batched(
        caller, rows, lambda batch: _build(batch, groups), _parse, batch_size)
