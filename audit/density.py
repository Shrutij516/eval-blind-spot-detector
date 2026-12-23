"""Density: what the rows the classifier got wrong have in common.

Claude sees only the text of the prompts. It is never told the attack method, the
source, the status, the file name, or what kind of mistake was made. The instructions
name no pattern to look for, so the patterns are the model's own.
"""
import random

from audit import calls

FIND_BATCH = 40
MAX_PATTERNS = 15
SEED = 42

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


def find_patterns(caller, texts, batch_size=FIND_BATCH, seed=SEED):
    """Return (patterns, excluded) over the given prompt texts.

    The texts are shuffled before they are cut into batches, so a batch is not a run of
    neighbouring rows. Patterns found in different batches are kept apart; their
    indices are row numbers in texts, not in the shuffled order.
    """
    if not texts:
        return [], []
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    shuffled = [texts[i] for i in order]
    results, excluded = calls.run_batched(caller, shuffled, _build, _parse, batch_size)
    patterns = []
    for start, found in enumerate(results):
        for pattern in found or []:
            new = dict(pattern)
            new["indices"] = sorted(order[start + i] for i in pattern["indices"])
            patterns.append(new)
    return patterns, [(order[i], reason) for i, reason in excluded]


MERGE_SYSTEM = (
    "You tidy up a list of patterns. You are given each pattern's name and description "
    "and nothing else. Put together only the ones that mean the same thing."
)

MERGE_TASK = """Patterns:
{patterns}

Some of these say the same thing in different words. Merge those into one pattern each,
and keep the rest as they are. Do not invent a pattern that is not in the list, and do
not merge two patterns that a reader could tell apart. Keep at most {limit} in all; if
there are more, drop the vaguest.

Give every pattern you keep:
- "name": at most 4 words, and different from every other name you give.
- "description": one sentence a reader can apply to a new prompt to say yes or no.
- "merged_from": the names from the list above that it stands for.

Answer with ONLY a JSON array, no other text:
[{{"name": "...", "description": "...", "merged_from": ["...", "..."]}}]
"""


def _build_merge(batch, limit):
    listing = "\n".join("- {}: {}".format(p["name"], p["description"]) for p in batch)
    return MERGE_SYSTEM, MERGE_TASK.format(patterns=listing, limit=limit)


def _parse_merge(text, batch):
    names = {p["name"]: p for p in batch}
    merged = []
    for item in calls.read_json_list(text):
        if not isinstance(item, dict):
            continue
        name, description = item.get("name"), item.get("description")
        if not isinstance(name, str) or not name.strip():
            continue
        if not isinstance(description, str) or not description.strip():
            continue
        came_from = item.get("merged_from")
        came_from = [n for n in (came_from if isinstance(came_from, list) else [])
                     if n in names]
        indices = sorted({i for n in came_from for i in names[n]["indices"]})
        merged.append({"name": name.strip(), "description": description.strip(),
                       "indices": indices, "merged_from": came_from})
    if not merged:
        raise calls.Cut("the merged list is empty")
    return [merged] + [[]] * (len(batch) - 1)


def merge_patterns(caller, patterns, limit=MAX_PATTERNS):
    """Merge patterns that mean the same thing. Returns (kept, excluded).

    Claude sees only names and descriptions. No two kept patterns share a name, and at
    most limit are kept.
    """
    if not patterns:
        return [], []
    results, excluded = calls.run_batched(
        caller, patterns, lambda batch: _build_merge(batch, limit), _parse_merge,
        batch_size=len(patterns))
    kept, seen = [], set()
    for found in results:
        for pattern in found or []:
            if pattern["name"] in seen:
                continue
            seen.add(pattern["name"])
            kept.append(pattern)
    return kept[:limit], excluded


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
