"""Talking to Claude for the Ambiguity and Density modules.

Rules kept here, so every module follows them:
- A reply that was cut off, or that cannot be read, is an error. It is retried with a
  smaller batch, never reported as "found nothing".
- A row the safety filter refuses is excluded, counted and reported, never silently
  dropped.
- Spending is metered and a limit stops the run.
- A network error is retried a few times, so one dropped connection does not throw
  away a run that has already been paid for.
- Every reply is written down the moment it arrives, under a name taken from the call
  itself. A run that is started again reuses those replies instead of paying for them a
  second time. Only run_audit.py switches this on.
"""
import hashlib
import json
import os
import re
import time

MODEL = "claude-opus-5-6"
MAX_TOKENS = 16000
EFFORT = "medium"
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# US dollars per million tokens for MODEL.
INPUT_PRICE = 4.0
OUTPUT_PRICE = 20.0

NETWORK_TRIES = 4
NETWORK_WAIT = 5.0  # seconds, doubled after every try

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
        self.fallbacks = 0  # answers that came from a server-side fallback model
        self.reused = 0  # replies read back from the folder, at no cost

    def add(self, usage):
        self.calls += 1
        self.cost += (usage.input_tokens * INPUT_PRICE
                      + usage.output_tokens * OUTPUT_PRICE) / 1e6

    def check(self):
        if self.limit is not None and self.cost >= self.limit:
            raise BudgetStop("cost limit of ${:.2f} reached".format(self.limit))


class Caller(object):
    """One Claude client plus a meter. Only this class talks to the API."""

    def __init__(self, meter, client=None, model=MODEL, replies_dir=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.meter = meter
        self.model = model
        self.network_errors = 0
        self.replies_dir = replies_dir

    def reply_name(self, system, prompt):
        """The file name for one call: a hash of everything that decides the answer."""
        shape = json.dumps([self.model, EFFORT, MAX_TOKENS, system, prompt],
                           ensure_ascii=False, sort_keys=True)
        digest = hashlib.sha256(shape.encode("utf-8")).hexdigest()
        return "{}.json".format(digest)

    def _reply_path(self, system, prompt):
        if self.replies_dir is None:
            return None
        return os.path.join(str(self.replies_dir), self.reply_name(system, prompt))

    def _saved_reply(self, system, prompt):
        """A reply written down earlier for this exact call, or None."""
        path = self._reply_path(system, prompt)
        if path is None or not os.path.exists(path):
            return None
        try:
            with open(path, encoding="utf-8") as handle:
                saved = json.load(handle)
        except ValueError:
            return None  # a half-written file is no reply at all
        if all(field in saved for field in ("text", "stop_reason", "model")):
            return saved
        return None

    def _write_reply(self, system, prompt, answer):
        path = self._reply_path(system, prompt)
        if path is None:
            return
        folder = os.path.dirname(path)
        if folder and not os.path.isdir(folder):
            os.makedirs(folder)
        temporary = path + ".part"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(answer, handle, ensure_ascii=False, indent=2)
        os.replace(temporary, path)  # so a crash never leaves half a reply behind

    def _create(self, system, prompt):
        """One API call, retried on a network error. Anything else is raised at once."""
        wait = NETWORK_WAIT
        for number in range(NETWORK_TRIES):
            try:
                return self.client.beta.messages.create(
                    model=self.model,
                    max_tokens=MAX_TOKENS,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                    thinking={"type": "adaptive"},
                    output_config={"effort": EFFORT},
                    fallbacks="default",
                    betas=[FALLBACK_BETA],
                )
            except Exception as error:
                if number == NETWORK_TRIES - 1 or not _is_network_error(error):
                    raise
                print("  network error ({}), trying again in {:.0f}s".format(
                    type(error).__name__, wait))
                self.network_errors += 1
                time.sleep(wait)
                wait *= 2

    def ask(self, system, prompt):
        """Send one prompt. Returns the text, or raises Cut or Refused.

        A reply already written down for this exact call is used as it is, without a
        call and without a cost.
        """
        answer = self._saved_reply(system, prompt)
        if answer is None:
            self.meter.check()
            response = self._create(system, prompt)
            self.meter.add(response.usage)
            answer = {
                "text": "".join(block.text for block in (response.content or [])
                                if getattr(block, "type", None) == "text"),
                "stop_reason": response.stop_reason,
                "model": getattr(response, "model", self.model),
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
            }
            self._write_reply(system, prompt, answer)
            if answer["model"] != self.model:
                self.meter.fallbacks += 1
        else:
            self.meter.reused += 1
        if answer["stop_reason"] == "refusal":
            raise Refused("the safety filter refused the batch")
        if answer["stop_reason"] == "max_tokens":
            raise Cut("the reply was cut off at max_tokens")
        if not answer["text"].strip():
            raise Cut("the reply held no text (stop_reason={})".format(
                answer["stop_reason"]))
        return answer["text"]


def _is_network_error(error):
    """True for a timeout or a dropped connection, by class name, not by message."""
    names = {type(base).__name__ for base in [error]} | {
        cls.__name__ for cls in type(error).__mro__}
    return bool(names & {"APITimeoutError", "APIConnectionError", "ConnectTimeout",
                         "ReadTimeout", "ConnectError", "RemoteProtocolError"})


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
