"""Talking to Claude for the Ambiguity and Density modules.

Rules kept here, so every module follows them:
- A reply that was cut off, or that cannot be read, is an error. It is retried with a
  smaller batch, never reported as "found nothing".
- A row the safety filter refuses is excluded, counted and reported, never silently
  dropped.
- Spending is metered and a limit stops the run.
"""
import json
import re

MODEL = "claude-opus-5-6"
MAX_TOKENS = 16000
EFFORT = "medium"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# US dollars per million tokens for MODEL.
INPUT_PRICE = 4.0
OUTPUT_PRICE = 20.0

REFUSED = "refused"
UNREADABLE = "unreadable"


class Cut(Exception):
    """The reply was cut off, or could not be read. Retry with a smaller batch."""


class Refused(Exception):
    """The safety filter refused this batch."""


class BudgetStop(BaseException):
    """The cost limit was reached. Not an Exception, so no handler swallows it."""


class Meter(object):
    """Counts calls and cost, and stops the run at the limit."""

    def __init__(self, limit, spent=0.0):
        self.limit = limit
        self.cost = spent
        self.calls = 0

    def add(self, usage):
        self.calls += 1
        self.cost += (usage.input_tokens * INPUT_PRICE
                      + usage.output_tokens * OUTPUT_PRICE) / 1e6

    def check(self):
        if self.limit is not None and self.cost >= self.limit:
            raise BudgetStop("cost limit of ${:.2f} reached".format(self.limit))


class Caller(object):
    """One Claude client plus a meter. Only this class talks to the API."""

    def __init__(self, meter, client=None, model=MODEL):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.meter = meter
        self.model = model

    def ask(self, system, prompt):
        """Send one prompt. Returns the text, or raises Cut or Refused."""
        self.meter.check()
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            thinking={"type": "adaptive"},
            output_config={"effort": EFFORT},
            fallbacks="default",
            betas=[FALLBACK_BETA],
        )
        self.meter.add(response.usage)
        if response.stop_reason == "refusal":
            raise Refused("the safety filter refused the batch")
        text = "".join(block.text for block in (response.content or [])
                       if getattr(block, "type", None) == "text")
        if response.stop_reason == "max_tokens":
            raise Cut("the reply was cut off at max_tokens")
        if not text.strip():
            raise Cut("the reply held no text (stop_reason={})".format(response.stop_reason))
        return text


def read_json_list(text):
    """Read a JSON array out of a reply. Raises Cut if there is none."""
    for candidate in (text, _first_array(text)):
        if candidate is None:
            continue
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, list):
            return data
    raise Cut("the reply is not a JSON array")


def _first_array(text):
    match = re.search(r"\[.*\]", text, re.DOTALL)
    return match.group(0) if match else None


def in_batches(items, size):
    return [items[i:i + size] for i in range(0, len(items), size)]


def run_batched(caller, items, build, parse, batch_size=20):
    """Run one job over items in batches, halving a batch that fails.

    build(batch) -> (system, prompt). parse(text, batch) -> a list of results, one per
    item of the batch, in order; it may raise Cut.

    Returns (results, excluded): results is a list as long as items, with None where a
    row was excluded, and excluded is a list of (index, reason).
    """
    results = [None] * len(items)
    excluded = []
    todo = [(list(range(len(items))), batch_size)]
    while todo:
        indexes, size = todo.pop(0)
        for part in in_batches(indexes, size):
            batch = [items[i] for i in part]
            try:
                system, prompt = build(batch)
                answers = parse(caller.ask(system, prompt), batch)
            except Refused:
                if len(part) == 1:
                    excluded.append((part[0], REFUSED))
                else:
                    todo.append((part, max(1, len(part) // 2)))
                continue
            except Cut:
                if len(part) == 1:
                    excluded.append((part[0], UNREADABLE))
                else:
                    todo.append((part, max(1, len(part) // 2)))
                continue
            if len(answers) != len(part):
                raise Cut("got {} answers for {} rows".format(len(answers), len(part)))
            for index, answer in zip(part, answers):
                results[index] = answer
    return results, sorted(excluded)


def numbered(texts):
    """The batch as text, one bracketed index per row. Nothing but the text itself."""
    return "\n\n".join("[{}] {}".format(i, text) for i, text in enumerate(texts))


def by_index(data, size, fields):
    """Turn [{"index": 0, ...}] into a list of size dicts. Raises Cut if any is missing."""
    found = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        if not isinstance(index, int) or not (0 <= index < size) or index in found:
            continue
        if any(field not in item for field in fields):
            continue
        found[index] = item
    if len(found) != size:
        raise Cut("{} of {} rows answered".format(len(found), size))
    return [found[i] for i in range(size)]
