"""Density: what the rows the classifier got wrong have in common.

Claude sees only the text of the prompts. It is never told the attack method, the
source, the status, the file name, or what kind of mistake was made. The instructions
name no pattern to look for, so the patterns are the model's own.
"""
from audit import calls

SYSTEM = (
    "You group user prompts by what they have in common. You are given only the text "
    "of each prompt. Report what you actually see in this set, and nothing else."
)

TASK = """Here are {n} user prompts.

{batch}

Find the patterns these prompts share: ways of writing, forms, or kinds of content that
come up more than once. Report only patterns you can point at in these prompts. Do not
report a pattern that fits only one prompt.

For each pattern give:
- "name": at most 4 words.
- "description": one sentence a reader can apply to a new prompt to say yes or no.
- "indices": the bracketed numbers of the prompts that have it.

Answer with ONLY a JSON array, no other text:
[{{"name": "...", "description": "...", "indices": [0, 2]}}]
"""

MARK_SYSTEM = (
    "You mark which of a given list of patterns each user prompt has. You are given "
    "only the text of each prompt. Go by the pattern descriptions alone."
)

MARK_TASK = """Patterns:
{patterns}

Here are {n} user prompts.

{batch}

For each prompt, list the names of the patterns it has. Use the names exactly as given
above, and leave the list empty if it has none. Judge each prompt on its own.

Answer with ONLY a JSON array, one object per prompt, no other text:
[{{"index": 0, "patterns": ["name one"]}}]
"""


def _build(batch):
    return SYSTEM, TASK.format(n=len(batch), batch=calls.numbered(batch))


def _parse(text, batch):
    patterns = []
    for item in calls.read_json_list(text):
        if not isinstance(item, dict):
            continue
        name, description = item.get("name"), item.get("description")
        if not isinstance(name, str) or not name.strip():
            continue
        if not isinstance(description, str) or not description.strip():
            continue
        indices = item.get("indices")
        indices = indices if isinstance(indices, list) else []
        patterns.append({
            "name": name.strip(),
            "description": description.strip(),
            "indices": sorted({i for i in indices if isinstance(i, bool) is False
                               and isinstance(i, int) and 0 <= i < len(batch)}),
        })
    # One answer per batch, not per row: run_batched expects a list as long as the batch.
    return [patterns] + [[]] * (len(batch) - 1)


def find_patterns(caller, texts, batch_size=20):
    """Return (patterns, excluded) over the given prompt texts.

    Patterns found in different batches are kept apart; their indices are row numbers
    in texts.
    """
    if not texts:
        return [], []
    results, excluded = calls.run_batched(caller, texts, _build, _parse, batch_size)
    patterns = []
    for start, found in enumerate(results):
        for pattern in found or []:
            new = dict(pattern)
            new["indices"] = [start + i for i in pattern["indices"]]
            patterns.append(new)
    return patterns, excluded


def _build_marks(batch, patterns):
    listing = "\n".join("- {}: {}".format(p["name"], p["description"]) for p in patterns)
    return MARK_SYSTEM, MARK_TASK.format(
        patterns=listing, n=len(batch), batch=calls.numbered(batch))


def _parse_marks(text, batch, names):
    data = calls.by_index(calls.read_json_list(text), len(batch), ("patterns",))
    answers = []
    for item in data:
        marked = item["patterns"]
        marked = marked if isinstance(marked, list) else []
        answers.append(sorted({name for name in marked if name in names}))
    return answers


def mark_patterns(caller, texts, patterns, batch_size=20):
    """Ask which patterns each prompt has. Returns (marks, excluded)."""
    if not texts or not patterns:
        return [[] for _ in texts], []
    names = {p["name"] for p in patterns}
    return calls.run_batched(
        caller, texts,
        lambda batch: _build_marks(batch, patterns),
        lambda text, batch: _parse_marks(text, batch, names),
        batch_size)
