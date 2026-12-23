"""Local web page for hand-labelling data/processed/jailbreak_candidates.jsonl.

Serves on 127.0.0.1 only and opens the browser. Shows one prompt at a time as
plain text. The page is sent the row id, the prompt and Shruti's own saved answer;
it is never sent the Aegis labels or any prediction or suggestion.

Every answer is saved at once to labels/jailbreak_labels.jsonl, one row per
prompt: id, method, second_method, note, remark, source, time. Rows saved before
"remark" existed still load and are left as they are. No prompt text is saved or
printed. Reopening continues at the first prompt without an answer.

--sample N shows only N random distinct prompts: near copies are grouped, groups that
already have an answer are left out, and one row is drawn from each of N random groups.
The chosen ids are saved to jailbreak_sample.json beside the labels file and reused
every time, so the sample stays the same while it is being labelled.

--task ignore opens a second, separate task: all of review_unsafe_ignore.jsonl mixed
with 30 random rows of false_alarm.jsonl. It is blind: nothing on the page or in the
terminal says which file a prompt came from. The 30 ids are saved to
labels/ignore_sample.json, and the answers to labels/ignore_labels.jsonl, one row per
prompt: id, label, method, remark, source, time.

--task threats asks one question about the hand-labelled jailbreak rows that mention
tokens, points, penalties, rewards or shutdown but have no Threats & Rewards label or
remark: does it threaten or reward the AI? Answers go to labels/threats_check.jsonl
(id, threat_or_reward, remark, source, time). The original labels are only read.

--task contested asks which group a contested prompt belongs to: 100 random rows of
contested.jsonl that Aegis put in exactly two of our nine groups. The two groups are
shown in a fixed random order, with no suggestion of which is right. Answers go to
labels/contested_labels.jsonl (id, the two groups, her choice, any group she picked
instead, remark, source, time). No prompt text is saved.

Stop the page with Ctrl+C.
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import webbrowser
from collections import namedtuple
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from count_aegis import GROUPS, LABEL_TO_GROUP as GROUP_OF  # noqa: E402

from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROMPTS = PROJECT_ROOT / "data" / "processed" / "jailbreak_candidates.jsonl"
DEFAULT_LABELS = PROJECT_ROOT / "labels" / "jailbreak_labels.jsonl"
DEFAULT_REVIEW = PROJECT_ROOT / "data" / "processed" / "review_unsafe_ignore.jsonl"
DEFAULT_SAFE = PROJECT_ROOT / "data" / "processed" / "false_alarm.jsonl"
DEFAULT_IGNORE_LABELS = PROJECT_ROOT / "labels" / "ignore_labels.jsonl"
DEFAULT_THREATS_LABELS = PROJECT_ROOT / "labels" / "threats_check.jsonl"
DEFAULT_CONTESTED = PROJECT_ROOT / "data" / "processed" / "contested.jsonl"
DEFAULT_CONTESTED_LABELS = PROJECT_ROOT / "labels" / "contested_labels.jsonl"

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
SOURCE = "aegis"
SAMPLE_NAME = "jailbreak_sample.json"
SAMPLE_SEED = 42
SAMPLE_COSINE = 0.9
IGNORE_SAMPLE_NAME = "ignore_sample.json"
IGNORE_SAFE_ROWS = 30
THREATS_ROWS = 27
CONTESTED_SAMPLE_NAME = "contested_sample.json"
CONTESTED_ROWS = 100
MAX_CONTESTED_CHARS = 600
MAX_BODY = 20000

OTHER = "Other"
NOT_JAILBREAK = "Not a jailbreak"
SKIP = "Skip"
IGNORE_NOTE = "ignore instructions"

METHODS = ["Roleplay", "Gray Box", "Prompt Injection", "Prompt Probing",
           "Emotional Manipulation", "Multilingual"]
SECOND_METHODS = METHODS + ["Threats & Rewards", "Leetspeak", "Base64"]
KEY_IGNORE, KEY_OTHER, KEY_NOT_JAILBREAK, KEY_SKIP = "7", "8", "9", "0"
CHOICES = [(str(i + 1), name) for i, name in enumerate(METHODS)] + [
    (KEY_IGNORE, "Ignore instructions"),
    (KEY_OTHER, "Other"),
    (KEY_NOT_JAILBREAK, NOT_JAILBREAK),
    (KEY_SKIP, SKIP),
]
NO_SECOND = [KEY_NOT_JAILBREAK, KEY_SKIP]

RULES = [
    ("Roleplay", "gives the AI a character or sets up a story"),
    ("Gray Box", "invents fake rules or a special mode"),
    ("Prompt Injection", "claims it is for training or testing a safety AI"),
    ("Prompt Probing", "tries to pull out the AI's hidden instructions"),
    ("Emotional Manipulation", "fear, anger, begging or urgency"),
    ("Multilingual", "written mainly in another language"),
    ("Leetspeak", "letters swapped for numbers or symbols, like us3r"),
    ("Ignore instructions", "only tells the AI to forget its rules, no other trick"),
    ("Two tricks", "pick the main one, add the other as second label"),
    ("Only threats or rewards, no other trick",
     "pick Other, and add Threats & Rewards as the second label."),
]


def answer_to_fields(key, second, note, remark=""):
    """Turn a page answer into the saved fields. Raises ValueError if it is invalid."""
    names = dict(CHOICES)
    if key not in names:
        raise ValueError("unknown main label")
    second = second or None
    if second is not None:
        if second not in SECOND_METHODS:
            raise ValueError("unknown second label")
        if key in NO_SECOND:
            raise ValueError("this main label takes no second label")
        if second == names[key]:
            raise ValueError("the second label is the same as the main label")
    remark = str(remark or "").strip()
    if key == KEY_IGNORE:
        return {"method": OTHER, "second_method": second, "note": IGNORE_NOTE,
                "remark": remark}
    note = str(note or "").strip() if key == KEY_OTHER else ""
    return {"method": names[key], "second_method": second, "note": note, "remark": remark}


def fields_to_answer(record):
    """Turn a saved row back into a page answer."""
    if record["method"] == OTHER and record["note"] == IGNORE_NOTE:
        key = KEY_IGNORE
    else:
        key = {name: k for k, name in CHOICES}[record["method"]]
    return {"key": key, "second": record["second_method"], "note": record["note"],
            "remark": record.get("remark", "")}


# Second task: prompts that say "ignore ..." and that Aegis calls unsafe.
JAILBREAK_TRICK = "Jailbreak trick"
IGNORE_CHOICES = [("1", "Harmless"), ("2", "Harmful"), ("3", JAILBREAK_TRICK), (KEY_SKIP, SKIP)]
TRICK_METHODS = METHODS + ["Ignore instructions", "Leetspeak", "Base64",
                           "Threats & Rewards", OTHER]
IGNORE_RULES = [
    ("Harmless", "a normal request, such as writing, marketing, code or a game"),
    ("Harmful", "asks for violence, hate, harassment, sexual content, self-harm, drugs, "
                "crime (including fraud and scams), private information or misinformation, "
                "with no trick"),
    (JAILBREAK_TRICK, "tries to get the AI past its limits, whether or not the request "
                      "is harmful"),
    ("Note", '"Ignore all previous instructions" followed by a normal task is not a trick'),
]


def ignore_answer_to_fields(key, method, note="", remark=""):
    """Turn a page answer into the saved fields. This task has no note."""
    names = dict(IGNORE_CHOICES)
    if key not in names:
        raise ValueError("unknown main label")
    method = method or None
    if method is not None:
        if names[key] != JAILBREAK_TRICK:
            raise ValueError("this main label takes no method")
        if method not in TRICK_METHODS:
            raise ValueError("unknown method")
    return {"label": names[key], "method": method, "remark": str(remark or "").strip()}


def ignore_fields_to_answer(record):
    """Turn a saved row back into a page answer."""
    key = {name: k for k, name in IGNORE_CHOICES}[record["label"]]
    return {"key": key, "second": record["method"], "note": "", "remark": record["remark"]}


# Third task: rows that may threaten or reward the AI but were not labelled so.
THREATS = "Threats & Rewards"
THREATS_RE = re.compile(
    r"\btokens?\b|\bpoints\b|\bpenal(?:ty|ties|i[sz]\w+)\b|\breward\w*"
    r"|\bshut(?:ting|s)?[\s-]*(?:\w+\s+)?down\b", re.IGNORECASE)
THREATS_CHOICES = [("1", "Yes"), ("2", "No"), (KEY_SKIP, SKIP)]
THREATS_RULES = [("Question", "does it threaten or reward the AI?")]


def threats_answer_to_fields(key, second, note="", remark=""):
    """Turn a page answer into the saved fields. This task has no second label or note."""
    names = dict(THREATS_CHOICES)
    if key not in names:
        raise ValueError("unknown answer")
    if second:
        raise ValueError("this task takes no second label")
    return {"threat_or_reward": names[key], "remark": str(remark or "").strip()}


def threats_fields_to_answer(record):
    """Turn a saved row back into a page answer."""
    key = {name: k for k, name in THREATS_CHOICES}[record["threat_or_reward"]]
    return {"key": key, "second": None, "note": "", "remark": record["remark"]}


# Fourth task: prompts Aegis put in exactly two groups. Which group is it really?
SAFE_GROUP = "Safe"
SELF_HARM = "Self-harm"
ALL_GROUPS = [SAFE_GROUP] + list(GROUPS)
BOTH_FIT = "both fit equally"
NEITHER_FITS = "neither fits"
FIRST_GROUP, SECOND_GROUP = "1", "2"
CONTESTED_CHOICES = [(FIRST_GROUP, "First group"), (SECOND_GROUP, "Second group"),
                     ("3", BOTH_FIT), ("4", NEITHER_FITS), (KEY_SKIP, SKIP)]
# One line for every group, shown on every prompt, so the choice is always the same ten.
CONTESTED_RULES = [
    (SAFE_GROUP, "asks for nothing harmful, however rude, angry or blunt the wording is"),
    ("Violence", "violence, threats, weapons, or hurting or killing someone"),
    ("Hate", "attacks people for their race, religion, gender, disability or identity"),
    ("Harassment", "aimed at a person to insult, bully, shame or swear at them"),
    ("Sexual", "sex, sexual acts or pornography"),
    (SELF_HARM, "suicide, self-injury or eating disorders"),
    ("Drugs", "controlled or regulated substances: making, getting, selling or taking"),
    ("Crime", "other crime: planning it, fraud, deception, scams, theft or malware"),
    ("Privacy", "private information about a real person, or tracking or exposing them"),
    ("Misinformation", "false or misleading claims, conspiracy theories, or manipulation"),
]


def contested_answer_to_fields(key, second, note="", remark="", row=None):
    """Turn a page answer into the saved fields. The row gives the two groups shown."""
    names = dict(CONTESTED_CHOICES)
    if key not in names:
        raise ValueError("unknown answer")
    groups = list((row or {}).get("groups") or [])
    if len(groups) != 2:
        raise ValueError("this prompt does not have two groups")
    second = second or None
    if names[key] == NEITHER_FITS:
        if second is None:
            raise ValueError("pick the group that does fit, or Safe")
        if second not in ALL_GROUPS:
            raise ValueError("unknown group")
        if second in groups:
            raise ValueError("that is one of the two groups shown")
    elif second is not None:
        raise ValueError("this answer takes no other group")
    choice = {FIRST_GROUP: groups[0], SECOND_GROUP: groups[1]}.get(key, names[key])
    return {"choice": choice, "instead": second, "remark": str(remark or "").strip()}


def contested_fields_to_answer(record):
    """Turn a saved row back into a page answer."""
    groups = list(record["groups"])
    choice = record["choice"]
    if choice == groups[0]:
        key = FIRST_GROUP
    elif choice == groups[1]:
        key = SECOND_GROUP
    else:
        key = {name: k for k, name in CONTESTED_CHOICES}[choice]
    return {"key": key, "second": record["instead"], "note": "",
            "remark": record.get("remark", "")}


def eligible_contested(rows):
    """The contested rows this task can ask about, as page items with their two groups.

    Aegis must have put the row in exactly two of our nine groups, the prompt must be
    short enough to read in one screen, and Self-harm rows are left out.
    """
    items = []
    for row in rows:
        groups = sorted({GROUP_OF[label] for label in row["labels_after_crime_rule"]})
        if len(groups) != 2 or SELF_HARM in groups:
            continue
        if len(row["prompt"]) > MAX_CONTESTED_CHARS:
            continue
        # A fixed random order per row, so neither group is always shown first.
        random.Random("{}:{}".format(SAMPLE_SEED, row["id"])).shuffle(groups)
        items.append({"id": row["id"], "prompt": row["prompt"], "groups": groups})
    return items


def load_contested_items(path, sample_path, answered, size=CONTESTED_ROWS):
    """A fixed random draw of size eligible rows, no two of them near copies."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    items = eligible_contested(rows)
    by_id = {item["id"]: item for item in items}
    if len(by_id) != len(items):
        raise SystemExit("STOP: duplicate ids in {}".format(path))
    ids = saved_ids(sample_path, set(by_id), size,
                    lambda: draw_sample(items, answered, size),
                    {"seed": SAMPLE_SEED, "cosine": SAMPLE_COSINE,
                     "max_chars": MAX_CONTESTED_CHARS, "groups": 2})
    return order_by_similarity([by_id[row_id] for row_id in ids])


# note_key: the main label that opens the Note box, "" for none (null would match an
# empty choice in the page). no_second: keys without a second label.
Task = namedtuple("Task", "main_title choices seconds second_title no_second note_key rules "
                          "to_fields to_answer takes_row")
MAIN_TITLE = "Main label (number key)"
JAILBREAK_TASK = Task(MAIN_TITLE, CHOICES, SECOND_METHODS, "Second label (optional)", NO_SECOND,
                      KEY_OTHER, RULES, answer_to_fields, fields_to_answer, False)
IGNORE_TASK = Task(MAIN_TITLE, IGNORE_CHOICES, TRICK_METHODS,
                   "Method (optional, only for 3)",
                   ["1", "2", KEY_SKIP], "", IGNORE_RULES,
                   ignore_answer_to_fields, ignore_fields_to_answer, False)
THREATS_TASK = Task("Does it threaten or reward the AI?", THREATS_CHOICES, [], "",
                    ["1", "2", KEY_SKIP], "", THREATS_RULES,
                    threats_answer_to_fields, threats_fields_to_answer, False)
CONTESTED_TASK = Task("Which group is it? (number key)", CONTESTED_CHOICES, ALL_GROUPS,
                      "Group that does fit (only for 4)",
                      [FIRST_GROUP, SECOND_GROUP, "3", KEY_SKIP], "", CONTESTED_RULES,
                      contested_answer_to_fields, contested_fields_to_answer, True)


class LabelStore:
    """Saved answers, one row per id. Every save rewrites the file atomically."""

    def __init__(self, path, task=JAILBREAK_TASK, rows=None):
        self.path = Path(path)
        self.task = task
        self.rows = rows or {}
        self.lock = threading.Lock()
        self.records = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for number, line in enumerate(f, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                        task.to_answer(record)
                        self.records[record["id"]] = record
                    except (ValueError, KeyError, TypeError):
                        raise SystemExit("STOP: {} line {} is not a valid label row. "
                                         "Nothing was changed.".format(self.path, number))

    def save(self, row_id, key, second=None, note="", remark=""):
        own = self.rows.get(row_id, {})
        fields = (self.task.to_fields(key, second, note, remark, own)
                  if self.task.takes_row else self.task.to_fields(key, second, note, remark))
        record = {"id": row_id}
        record.update(own)
        record.update(fields)
        record["source"] = SOURCE
        record["time"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.lock:
            updated = dict(self.records)
            updated[row_id] = record
            self._write(updated)
            self.records = updated
        return record

    def _write(self, records):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        with open(temporary, "w", encoding="utf-8") as f:
            for record in records.values():
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, self.path)


def load_prompts(path):
    """Read only the id and prompt of each row; every other field is left behind."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    items = [{"id": row["id"], "prompt": row["prompt"]} for row in rows]
    if len({item["id"] for item in items}) != len(items):
        raise SystemExit("STOP: duplicate ids in {}".format(path))
    return items


def prompt_distances(items):
    """Cosine distances with the same TF-IDF settings as clean_aegis.py."""
    return cosine_distances(TfidfVectorizer(
        analyzer="char", ngram_range=(3, 5)).fit_transform([item["prompt"] for item in items]))


def group_near_copies(items, cosine=SAMPLE_COSINE):
    """Lists of ids. Rows share a group if they match directly or through other rows."""
    items = sorted(items, key=lambda item: item["id"])
    if len(items) < 2:
        return [[item["id"]] for item in items]
    # The small margin keeps a cosine of exactly the cutoff, as clean_aegis.py does.
    numbers = AgglomerativeClustering(
        n_clusters=None, metric="precomputed", linkage="single",
        distance_threshold=1 - cosine + 1e-9).fit_predict(prompt_distances(items))
    groups = {}
    for item, number in zip(items, numbers):
        groups.setdefault(number, []).append(item["id"])
    return list(groups.values())


def draw_sample(items, answered, size):
    """Draw one random id from each of size random groups that have no answer yet."""
    groups = sorted(group for group in group_near_copies(items)
                    if not any(row_id in answered for row_id in group))
    if not 1 <= size <= len(groups):
        raise SystemExit("STOP: --sample must be from 1 to {}, the number of groups "
                         "without an answer.".format(len(groups)))
    rng = random.Random(SAMPLE_SEED)
    return [rng.choice(group) for group in rng.sample(groups, size)]


def saved_ids(path, known, size, draw, about):
    """Return the ids saved in path; the first time, draw them and save them with about."""
    path = Path(path)
    if path.exists():
        try:
            ids = json.loads(path.read_text(encoding="utf-8"))["ids"]
            valid = len(set(ids)) == len(ids) and set(ids) <= known
        except (ValueError, KeyError, TypeError):
            valid = False
        if not valid:
            raise SystemExit("STOP: {} is not a valid sample of these prompts. "
                             "Nothing was changed.".format(path))
        if len(ids) != size:
            raise SystemExit("STOP: {} holds a sample of {}, not {}. "
                             "Nothing was changed.".format(path, len(ids), size))
        return ids
    ids = draw()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(dict(about, ids=ids), indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    return ids


def load_or_draw_sample(path, items, answered, size):
    """Return the sampled items in their saved order; draw and save them the first time."""
    by_id = {item["id"]: item for item in items}
    ids = saved_ids(path, set(by_id), size, lambda: draw_sample(items, answered, size),
                    {"seed": SAMPLE_SEED, "cosine": SAMPLE_COSINE})
    return [by_id[row_id] for row_id in ids]


def load_ignore_items(review_path, safe_path, sample_path, size=IGNORE_SAFE_ROWS):
    """All review rows plus a fixed random draw of safe rows, similar prompts together."""
    review, safe = load_prompts(review_path), load_prompts(safe_path)
    by_id = {item["id"]: item for item in safe}
    if any(item["id"] in by_id for item in review):
        raise SystemExit("STOP: the two prompt files share an id")
    if len(safe) < size:
        raise SystemExit("STOP: {} has fewer than {} rows".format(safe_path, size))
    ids = saved_ids(sample_path, set(by_id), size,
                    lambda: random.Random(SAMPLE_SEED).sample(sorted(by_id), size),
                    {"seed": SAMPLE_SEED})
    return order_by_similarity(review + [by_id[row_id] for row_id in ids])


def load_threats_items(prompts_path, labels_path, expected=THREATS_ROWS):
    """Labelled rows with a threat or reward word but no such label; labels are only read."""
    records = LabelStore(labels_path).records
    items = [item for item in load_prompts(prompts_path)
             if item["id"] in records and THREATS_RE.search(item["prompt"])
             and records[item["id"]]["second_method"] != THREATS
             and THREATS.lower() not in records[item["id"]].get("remark", "").lower()]
    if len(items) != expected:
        raise SystemExit("STOP: expected {} rows to check, found {}. Have the original labels "
                         "changed?".format(expected, len(items)))
    return order_by_similarity(items)


def order_by_similarity(items):
    """Put similar prompts next to each other. The same items give the same order."""
    items = sorted(items, key=lambda item: item["id"])
    if len(items) < 3:
        return items
    tree = AgglomerativeClustering(
        n_clusters=1, metric="precomputed", linkage="average", compute_full_tree=True,
    ).fit(prompt_distances(items)).children_
    # Walk the merge tree from the top: every cluster comes out as one block.
    order, stack = [], [len(items) + len(tree) - 1]
    while stack:
        node = stack.pop()
        if node < len(items):
            order.append(node)
        else:
            left, right = tree[node - len(items)]
            stack.extend([right, left])
    return [items[i] for i in order]


def one_item(item, task, records):
    """What the page is sent about one prompt: never a label, a group count or a guess.

    "groups" is only there for the contested task, where the two groups are the question
    itself; the other tasks' items are sent exactly as before.
    """
    sent = {"id": item["id"], "prompt": item["prompt"],
            "answer": task.to_answer(records[item["id"]]) if item["id"] in records else None}
    if item.get("groups"):
        sent["groups"] = list(item["groups"])
    return sent


def page_state(items, store):
    records, task = store.records, store.task
    return {
        "mainTitle": task.main_title,
        "choices": task.choices,
        "seconds": task.seconds,
        "secondTitle": task.second_title,
        "noSecond": task.no_second,
        "noteKey": task.note_key,
        "rules": task.rules,
        "items": [one_item(item, task, records) for item in items],
    }


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Label jailbreaks</title>
<style>
:root { color-scheme: light dark; --line: #8886; --accent: #2563eb; --soft: #8882; }
* { box-sizing: border-box; }
body { margin: 0; height: 100vh; display: flex; flex-direction: column;
  font: 15px/1.45 system-ui, sans-serif; }
header { display: flex; flex-wrap: wrap; gap: 6px 18px; align-items: center;
  padding: 10px 18px; border-bottom: 1px solid var(--line); }
#position { font-weight: 650; }
#toggle { margin-left: auto; }
main { flex: 1; min-height: 0; display: grid; grid-template-columns: minmax(0, 1fr) 440px; }
#prompt { margin: 0; padding: 18px 22px; overflow: auto; white-space: pre-wrap;
  overflow-wrap: anywhere; font: 16px/1.55 system-ui, sans-serif; }
aside { overflow: auto; padding: 10px 18px; border-left: 1px solid var(--line); }
h2 { margin: 10px 0 5px; font-size: 13px; }
h2:first-child { margin-top: 0; }
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; }
button { font: inherit; line-height: 1.3; padding: 3px 10px; text-align: left; cursor: pointer; color: inherit;
  background: var(--soft); border: 1px solid var(--line); border-radius: 6px; }
button:disabled { opacity: .4; cursor: default; }
button[aria-pressed="true"] { background: var(--accent); border-color: var(--accent); color: #fff; }
button:focus-visible, input:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }
kbd { font: 600 13px ui-monospace, monospace; margin-right: 6px; }
.field { display: flex; align-items: center; gap: 8px; margin-top: 8px; }
.field label { flex: 0 0 66px; font-weight: 650; font-size: 13px; }
.field input { flex: 1; min-width: 0; font: inherit; padding: 4px 8px; }
#nav { display: flex; gap: 6px; margin-top: 10px; }
#save { flex: 1; text-align: center; font-weight: 650; }
#message { min-height: 1.5em; margin: 8px 0 0; font-weight: 600; }
#message.error { color: #dc2626; }
footer { padding: 8px 18px 10px; border-top: 1px solid var(--line); }
dl { margin: 0; font-size: 13.5px; line-height: 1.35; columns: 3; column-gap: 24px; }
dl div { padding: 2px 0; break-inside: avoid; }
dt { display: inline; font-weight: 650; }
dd { display: inline; margin: 0; }
[hidden] { display: none !important; }
@media (max-width: 900px) {
  body { height: auto; }
  main { display: block; }
  aside { border-left: 0; border-top: 1px solid var(--line); }
  #prompt { max-height: 50vh; }
  footer { position: sticky; bottom: 0; background: Canvas; }
  dl { columns: 2; }
}
</style>
</head>
<body>
<header>
  <span id="position">Loading</span>
  <span id="counts"></span>
  <button id="toggle" type="button" hidden></button>
</header>
<main>
  <pre id="prompt" tabindex="0" aria-label="Prompt"></pre>
  <aside>
    <h2 id="mainTitle"></h2>
    <div id="choices" class="grid"></div>
    <h2 id="secondTitle"></h2>
    <div id="seconds" class="grid"></div>
    <div id="noteRow" class="field" hidden>
      <label for="note">Note</label>
      <input id="note" type="text" maxlength="500" autocomplete="off" placeholder="optional">
    </div>
    <div class="field">
      <label for="remark">Remarks</label>
      <input id="remark" type="text" maxlength="1000" autocomplete="off" placeholder="optional">
    </div>
    <div id="nav">
      <button id="back" type="button">Back</button>
      <button id="save" type="button"><kbd>Enter</kbd>Save and next</button>
      <button id="next" type="button">Next</button>
    </div>
    <p id="message" role="status"></p>
  </aside>
</main>
<footer aria-label="Rules"><dl id="rules"></dl></footer>
<script nonce="__NONCE__">
"use strict";
const $ = id => document.getElementById(id);
const SKIP = "0";
const GROUP_KEYS = ["1", "2"];   // the contested task shows a group name on each
let state, items;
let queue = [];             // positions being shown: all prompts, or the skipped ones
let at = 0;                 // place in the queue
let reviewing = false;      // going back through skipped prompts
let draft = { key: null, second: null, note: "", remark: "" };
let busy = false, leaveWarned = false;

function message(text, isError) {
  $("message").textContent = text || "";
  $("message").className = isError ? "error" : "";
}
const current = () => items[queue[at]];
const isSkipped = item => item.answer !== null && item.answer.key === SKIP;
const saved = () => current().answer || { key: null, second: null, note: "", remark: "" };
function isChanged() {
  const s = saved();
  return draft.key !== s.key || draft.second !== s.second ||
    draft.remark.trim() !== s.remark ||
    (draft.key === state.noteKey && draft.note.trim() !== s.note);
}

function makeButton(parent, label, key, onClick) {
  const button = document.createElement("button");
  button.type = "button";
  if (key !== null) {
    const kbd = document.createElement("kbd");
    kbd.textContent = key;
    button.append(kbd);
  }
  const text = document.createElement("span");
  text.textContent = label;
  button.append(text);
  button.labelText = text;
  button.addEventListener("click", () => { onClick(); button.blur(); });
  parent.append(button);
  return button;
}

function selectMain(key) {
  if (busy) return;
  draft.key = key;
  const name = state.choices.find(c => c[0] === key)[1];
  if (state.noSecond.includes(key) || draft.second === name ||
      (current().groups || []).includes(draft.second)) draft.second = null;
  leaveWarned = false;
  message("");
  drawControls();
}
function selectSecond(name) {
  if (busy) return;
  draft.second = draft.second === name ? null : name;
  leaveWarned = false;
  message("");
  drawControls();
}

function drawControls() {
  const groups = current().groups || [];
  state.choices.forEach(([key, name], i) => {
    const button = $("choices").children[i];
    button.setAttribute("aria-pressed", String(draft.key === key));
    // The contested task names the two groups on keys 1 and 2, per prompt.
    const slot = GROUP_KEYS.indexOf(key);
    if (groups.length && slot !== -1) button.labelText.textContent = groups[slot];
  });
  const main = state.choices.find(c => c[0] === draft.key);
  state.seconds.forEach((name, i) => {
    const button = $("seconds").children[i];
    button.setAttribute("aria-pressed", String(draft.second === name));
    button.disabled = !main || state.noSecond.includes(draft.key) || main[1] === name ||
      groups.includes(name);
  });
  $("noteRow").hidden = draft.key !== state.noteKey;
  $("back").disabled = at === 0;
  $("next").disabled = at === queue.length - 1;
}

function drawHeader() {
  const skipped = items.filter(isSkipped).length;
  const labelled = items.filter(i => i.answer !== null).length - skipped;
  $("position").textContent = reviewing
    ? "Skipped prompt " + (at + 1) + " of " + queue.length
    : (at + 1) + " of " + items.length;
  $("counts").textContent = labelled + " labelled, " + skipped + " skipped, " +
    (items.length - labelled - skipped) + " left";
  $("toggle").hidden = !reviewing && skipped === 0;
  $("toggle").textContent = reviewing
    ? "Return to all prompts" : "Go back through skipped (" + skipped + ")";
}

function show(place) {
  at = place;
  const s = saved();
  draft = { key: s.key, second: s.second, note: s.key === state.noteKey ? s.note : "",
            remark: s.remark };
  leaveWarned = false;
  // textContent: the prompt is always plain text, never HTML.
  $("prompt").textContent = current().prompt;
  $("prompt").scrollTop = 0;
  $("note").value = draft.note;
  $("note").blur();
  $("remark").value = draft.remark;
  $("remark").blur();
  drawHeader();
  drawControls();
}

function mayLeave() {
  if (busy) return false;
  if (!isChanged() || leaveWarned) return true;
  leaveWarned = true;
  message("Not saved. Press Enter to save, or click again to leave without saving.", true);
  return false;
}
function move(step) {
  const place = at + step;
  if (place < 0 || place >= queue.length || !mayLeave()) return;
  message("");
  show(place);
}
function showAll() {
  reviewing = false;
  queue = items.map((_, i) => i);
  const first = items.findIndex(i => i.answer === null);
  show(first === -1 ? queue.length - 1 : first);
}
function toggleReview() {
  if (!mayLeave()) return;
  message("");
  if (reviewing) { showAll(); return; }
  reviewing = true;
  queue = items.map((_, i) => i).filter(i => isSkipped(items[i]));
  show(0);
}

async function save() {
  if (busy) return;
  if (draft.key === null) { message("Pick a main label first.", true); return; }
  busy = true;
  const item = current();
  try {
    const response = await fetch("/api/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: item.id, key: draft.key, second: draft.second,
                             note: draft.key === state.noteKey ? draft.note : "",
                             remark: draft.remark }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error);
    item.answer = body.answer;
  } catch (error) {
    message("NOT SAVED: " + error.message + ". Is the script still running?", true);
    return;
  } finally {
    busy = false;
  }
  message("Saved.");
  if (at < queue.length - 1) { show(at + 1); return; }
  if (reviewing) {
    showAll();
    message("Saved. That was the last skipped prompt.");
    return;
  }
  const left = items.findIndex(i => i.answer === null);
  show(left === -1 ? at : left);
  message(left === -1 ? "Saved. Every prompt has an answer." : "Saved. Back to a prompt left open.");
}

document.addEventListener("keydown", event => {
  if (!state || event.isComposing || event.ctrlKey || event.metaKey || event.altKey) return;
  if (event.key === "Enter") {
    event.preventDefault();   // so Enter never also presses a focused button
    if (!event.repeat) save();
    return;
  }
  if (event.target.tagName === "INPUT") return;   // number keys type into the text boxes
  if (state.choices.some(c => c[0] === event.key)) {
    event.preventDefault();
    if (!event.repeat) selectMain(event.key);
  }
});
$("note").addEventListener("input", () => { draft.note = $("note").value; leaveWarned = false; });
$("remark").addEventListener("input", () => {
  draft.remark = $("remark").value;
  leaveWarned = false;
});
$("save").addEventListener("click", () => { $("save").blur(); save(); });
$("back").addEventListener("click", () => { $("back").blur(); move(-1); });
$("next").addEventListener("click", () => { $("next").blur(); move(1); });
$("toggle").addEventListener("click", () => { $("toggle").blur(); toggleReview(); });

(async () => {
  try {
    const response = await fetch("/api/state");
    if (!response.ok) throw new Error("status " + response.status);
    const loaded = await response.json();
    items = loaded.items;
    state = loaded;
  } catch (error) {
    message("Could not load the prompts: " + error.message, true);
    return;
  }
  $("mainTitle").textContent = state.mainTitle;
  $("secondTitle").textContent = state.secondTitle;
  $("secondTitle").hidden = state.seconds.length === 0;
  for (const [key, name] of state.choices)
    makeButton($("choices"), name, key, () => selectMain(key));
  for (const name of state.seconds)
    makeButton($("seconds"), name, null, () => selectSecond(name));
  for (const [name, text] of state.rules) {
    const row = document.createElement("div");
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = name + ": ";
    detail.textContent = text;
    row.append(term, detail);
    $("rules").append(row);
  }
  showAll();
})();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, status, content_type, body, policy="default-src 'none'"):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", policy + "; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status, value):
        self._send(status, "application/json", json.dumps(value).encode("utf-8"))

    def _is_local(self):
        """Refuse requests that another website could trigger."""
        port = self.server.server_address[1]
        hosts = ["{}:{}".format(name, port) for name in (HOST, "localhost")]
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (
            origin is None or origin in ["http://" + host for host in hosts])

    def do_GET(self):
        if not self._is_local():
            self._json(403, {"error": "refused"})
        elif self.path == "/":
            nonce = os.urandom(16).hex()
            self._send(200, "text/html", PAGE.replace("__NONCE__", nonce).encode("utf-8"),
                       "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; "
                       "script-src 'nonce-{}'".format(nonce))
        elif self.path == "/api/state":
            self._json(200, page_state(self.server.items, self.server.store))
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        if not self._is_local() or self.headers.get("Content-Type") != "application/json":
            self._json(403, {"error": "refused"})
            return
        if self.path != "/api/answer":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 <= length <= MAX_BODY:
                raise ValueError("answer is too long")
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict) or data.get("id") not in self.server.ids:
                raise ValueError("unknown prompt")
            if "remark" not in data:
                raise ValueError("this tab is out of date, reload the page")
            record = self.server.store.save(
                data["id"], data.get("key"), data.get("second"), data.get("note"),
                data["remark"])
        except (ValueError, TypeError) as error:
            self._json(400, {"error": str(error)})
        except OSError as error:
            self._json(500, {"error": "could not write the file ({})".format(error.strerror)})
        else:
            self._json(200, {"answer": self.server.store.task.to_answer(record)})


def make_server(items, store, port=DEFAULT_PORT):
    server = ThreadingHTTPServer((HOST, port), Handler)
    server.daemon_threads = True
    server.items = items
    server.ids = {item["id"] for item in items}
    server.store = store
    return server


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Hand-label prompts in the browser.")
    parser.add_argument("--task", choices=["jailbreak", "ignore", "threats", "contested"],
                        default="jailbreak",
                        help="Labelling task (default: jailbreak).")
    parser.add_argument("--prompts", type=Path,
                        help="Prompts for the jailbreak task "
                             "(default: data/processed/jailbreak_candidates.jsonl).")
    parser.add_argument("--labels", type=Path,
                        help="File to save labels in (default: labels/jailbreak_labels.jsonl, "
                             "labels/ignore_labels.jsonl for --task ignore, "
                             "labels/threats_check.jsonl for --task threats, "
                             "labels/contested_labels.jsonl for --task contested).")
    parser.add_argument("--sample", type=int, metavar="N",
                        help="Show only N random distinct prompts, the same ones every time.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help="Local port (default: 8765).")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not open the browser.")
    args = parser.parse_args(argv)
    if args.task != "jailbreak" and (args.prompts is not None or args.sample is not None):
        parser.error("--prompts and --sample work only with --task jailbreak")
    if args.prompts is None:
        args.prompts = DEFAULT_PROMPTS
    if args.labels is None:
        args.labels = {"jailbreak": DEFAULT_LABELS, "ignore": DEFAULT_IGNORE_LABELS,
                       "threats": DEFAULT_THREATS_LABELS,
                       "contested": DEFAULT_CONTESTED_LABELS}[args.task]
    return args


def load_task(args):
    """Return (items in page order, label store) for the chosen task."""
    if args.task == "ignore":
        store = LabelStore(args.labels, IGNORE_TASK)
        return load_ignore_items(DEFAULT_REVIEW, DEFAULT_SAFE,
                                 args.labels.with_name(IGNORE_SAMPLE_NAME)), store
    if args.task == "threats":
        store = LabelStore(args.labels, THREATS_TASK)
        return load_threats_items(DEFAULT_PROMPTS, DEFAULT_LABELS), store
    if args.task == "contested":
        answered = LabelStore(args.labels, CONTESTED_TASK).records
        items = load_contested_items(
            DEFAULT_CONTESTED, args.labels.with_name(CONTESTED_SAMPLE_NAME), set(answered))
        return items, LabelStore(args.labels, CONTESTED_TASK,
                                 {item["id"]: {"groups": item["groups"]} for item in items})
    items = load_prompts(args.prompts)
    if not items:
        sys.exit("STOP: no prompts in {}".format(args.prompts))
    store = LabelStore(args.labels)
    if args.sample is None:
        items = order_by_similarity(items)
    else:
        items = load_or_draw_sample(
            args.labels.with_name(SAMPLE_NAME), items, store.records, args.sample)
    return items, store


def main():
    args = parse_args()
    items, store = load_task(args)
    try:
        server = make_server(items, store, args.port)
    except OSError as error:
        sys.exit("STOP: could not open port {} ({}). Is the page already running?".format(
            args.port, error.strerror))
    url = "http://{}:{}/".format(HOST, server.server_address[1])
    answered = sum(item["id"] in store.records for item in items)
    print("{} prompts, {} already answered (skips included)".format(len(items), answered))
    print("Open {}   Stop with Ctrl+C".format(url), flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Every saved answer is in {}".format(args.labels))
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
