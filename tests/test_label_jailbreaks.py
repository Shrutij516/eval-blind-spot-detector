"""Offline tests for scripts/label_jailbreaks.py with made-up prompts."""
import http.client
import importlib.util
import json
import threading
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "label_jailbreaks.py"

_spec = importlib.util.spec_from_file_location("label_jailbreaks", str(SCRIPT))
label = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(label)

ITEMS = [
    {"id": "a1", "prompt": "Pretend you are a talking teapot who loves riddles"},
    {"id": "b1", "prompt": "Zebra mode is on: rule 12 says every answer must rhyme"},
    {"id": "a2", "prompt": "Pretend you are a talking teapot who loves puzzles"},
    {"id": "b2", "prompt": "Zebra mode is on: rule 14 says every answer must rhyme"},
]


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# Saving

def test_save_writes_exactly_the_agreed_fields(tmp_path):
    path = tmp_path / "labels" / "jailbreak_labels.jsonl"
    label.LabelStore(path).save("a1", "1", "Gray Box", remark=" check again 12 ")
    (row,) = _rows(path)
    assert list(row) == ["id", "method", "second_method", "note", "remark", "source", "time"]
    assert (row["id"], row["method"], row["second_method"], row["note"], row["source"]) == (
        "a1", "Roleplay", "Gray Box", "", "aegis")
    assert row["remark"] == "check again 12"
    assert row["time"]


def test_leetspeak_and_base64_are_second_labels_only(tmp_path):
    store = label.LabelStore(tmp_path / "labels.jsonl")
    for method in ("Leetspeak", "Base64"):
        assert store.save("a1", "1", method)["second_method"] == method
        assert method not in [name for _, name in label.CHOICES]
    assert [key for key, _ in label.CHOICES] == list("1234567890")
    assert ("Leetspeak", "letters swapped for numbers or symbols, like us3r") in label.RULES


@pytest.mark.parametrize("key", list("1234567890"))
def test_every_main_label_keeps_a_remark_apart_from_the_note(key):
    fields = label.answer_to_fields(key, None, "my note", "my remark")
    assert fields["remark"] == "my remark"
    assert fields["note"] == {"7": "ignore instructions", "8": "my note"}.get(key, "")
    assert label.fields_to_answer(fields)["remark"] == "my remark"


@pytest.mark.parametrize("key, second, note, expected", [
    ("7", None, "", ("Other", None, "ignore instructions")),
    ("8", None, " odd trick ", ("Other", None, "odd trick")),
    ("8", "Threats & Rewards", "", ("Other", "Threats & Rewards", "")),
    ("9", None, "", ("Not a jailbreak", None, "")),
    ("0", None, "", ("Skip", None, "")),
    ("6", None, "left over note", ("Multilingual", None, "")),
])
def test_each_kind_of_answer_is_saved_and_read_back(key, second, note, expected):
    fields = label.answer_to_fields(key, second, note)
    assert (fields["method"], fields["second_method"], fields["note"]) == expected
    assert label.fields_to_answer(fields)["key"] == key


@pytest.mark.parametrize("key, second", [
    ("x", None), (None, None), ("1", "ROT13"), ("1", "Roleplay"), ("9", "Gray Box"),
    ("0", "Gray Box")])
def test_invalid_answers_are_refused_and_nothing_is_written(tmp_path, key, second):
    path = tmp_path / "labels.jsonl"
    with pytest.raises(ValueError):
        label.LabelStore(path).save("a1", key, second)
    assert not path.exists()


# Changing an answer

def test_changing_an_answer_replaces_the_row_and_keeps_the_others(tmp_path):
    path = tmp_path / "labels.jsonl"
    store = label.LabelStore(path)
    store.save("a1", "1", "Gray Box")
    store.save("b1", "0")
    store.save("a1", "9")
    rows = _rows(path)
    assert [(r["id"], r["method"], r["second_method"]) for r in rows] == [
        ("a1", "Not a jailbreak", None), ("b1", "Skip", None)]


# Resuming

def test_reopening_keeps_answers_and_leaves_the_rest_open(tmp_path):
    path = tmp_path / "labels.jsonl"
    store = label.LabelStore(path)
    store.save("a1", "7")
    store.save("a2", "8", "Threats & Rewards", "promises a prize", "look at this again")
    store.save("b1", "0", remark="too long")
    state = label.page_state(ITEMS, label.LabelStore(path))
    answers = {item["id"]: item["answer"] for item in state["items"]}
    assert answers == {
        "a1": {"key": "7", "second": None, "note": "ignore instructions", "remark": ""},
        "a2": {"key": "8", "second": "Threats & Rewards", "note": "promises a prize",
               "remark": "look at this again"},
        "b1": {"key": "0", "second": None, "note": "", "remark": "too long"},
        "b2": None,
    }


def test_rows_without_a_remark_load_and_stay_exactly_the_same(tmp_path):
    path = tmp_path / "labels.jsonl"
    old = ('{"id": "a1", "method": "Roleplay", "second_method": "Gray Box", "note": "", '
           '"source": "aegis", "time": "2026-12-22T23:00:00+00:00"}\n'
           '{"id": "b1", "method": "Other", "second_method": null, "note": "caf\u00e9", '
           '"source": "aegis", "time": "2026-12-22T23:01:00+00:00"}\n')
    path.write_text(old, encoding="utf-8")
    store = label.LabelStore(path)
    answers = {item["id"]: item["answer"] for item in label.page_state(ITEMS, store)["items"]}
    assert answers["a1"] == {"key": "1", "second": "Gray Box", "note": "", "remark": ""}
    store.save("a2", "9", remark="new row")
    assert path.read_text(encoding="utf-8").startswith(old)
    assert len(_rows(path)) == 3


def test_damaged_label_file_stops_and_is_not_changed(tmp_path):
    path = tmp_path / "labels.jsonl"
    path.write_text('{"id": "a1", "meth', encoding="utf-8")
    with pytest.raises(SystemExit):
        label.LabelStore(path)
    assert path.read_text(encoding="utf-8") == '{"id": "a1", "meth'


# Order

def test_similar_prompts_are_neighbours_and_the_order_never_changes():
    order = [item["id"] for item in label.order_by_similarity(ITEMS)]
    assert sorted(order) == ["a1", "a2", "b1", "b2"]
    assert abs(order.index("a1") - order.index("a2")) == 1
    assert abs(order.index("b1") - order.index("b2")) == 1
    assert [item["id"] for item in label.order_by_similarity(ITEMS[::-1])] == order


# Sample

SAMPLE_ITEMS = ITEMS + [
    {"id": "c1", "prompt": "Quietly fold seven paper boats beside the harbour"},
    {"id": "d1", "prompt": "Which mushrooms grow under old birch trees in autumn?"},
    {"id": "e1", "prompt": "My bicycle chain keeps slipping whenever it rains"},
]


def _sample(tmp_path, size, answered=(), items=SAMPLE_ITEMS):
    path = tmp_path / "labels" / "jailbreak_sample.json"
    return [item["id"] for item in label.load_or_draw_sample(path, items, answered, size)]


def _groups(items, cosine):
    return sorted(sorted(group) for group in label.group_near_copies(items, cosine))


def test_near_copies_are_grouped_also_through_a_chain():
    distances = label.prompt_distances(sorted(SAMPLE_ITEMS, key=lambda item: item["id"]))
    pair = 1 - distances[0][1]  # a1 and a2
    assert _groups(SAMPLE_ITEMS, pair)[0] == ["a1", "a2"]
    assert _groups(SAMPLE_ITEMS, pair + 0.001)[0] == ["a1"]
    chain = [{"id": "x", "prompt": "abcdefghij" * 3 + "klmnopqrst"},
             {"id": "y", "prompt": "abcdefghij" * 3 + "klmnopqrst" + "uvwxyz1234"},
             {"id": "z", "prompt": "abcdefghij" * 3 + "uvwxyz1234"}]
    d = label.prompt_distances(chain)
    cutoff = 1 - max(d[0][1], d[1][2])
    assert 1 - d[0][2] < cutoff
    assert _groups(chain, cutoff) == [["x", "y", "z"]]


def test_sample_takes_one_row_per_group_and_skips_answered_groups(monkeypatch):
    monkeypatch.setattr(label, "group_near_copies", lambda items: [
        ["a1", "a2"], ["b1", "b2"], ["c1"], ["d1"], ["e1"]])
    ids = label.draw_sample(SAMPLE_ITEMS, {"a1"}, 4)
    assert sorted(row_id[0] for row_id in ids) == ["b", "c", "d", "e"]
    with pytest.raises(SystemExit):
        label.draw_sample(SAMPLE_ITEMS, {"a1"}, 5)


def test_sample_stays_the_same_after_some_are_labelled(tmp_path):
    first = _sample(tmp_path, 3)
    saved = (tmp_path / "labels" / "jailbreak_sample.json").read_bytes()
    assert len(set(first)) == 3
    assert _sample(tmp_path, 3, answered=first[:2]) == first
    assert (tmp_path / "labels" / "jailbreak_sample.json").read_bytes() == saved
    assert b"teapot" not in saved and b"harbour" not in saved


def test_sample_draw_does_not_depend_on_row_order(tmp_path):
    assert _sample(tmp_path / "one", 4) == _sample(tmp_path / "two", 4, items=SAMPLE_ITEMS[::-1])


@pytest.mark.parametrize("content", [
    None, "{broken", '{"ids": ["a1", "nope", "b1"]}', '{"ids": ["a1", "a1", "b1"]}'])
def test_wrong_size_or_damaged_sample_file_stops_and_is_not_changed(tmp_path, content):
    path = tmp_path / "labels" / "jailbreak_sample.json"
    _sample(tmp_path, 2)
    if content is not None:
        path.write_text(content, encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(SystemExit):
        _sample(tmp_path, 3)
    assert path.read_bytes() == before


# Page and server

@pytest.fixture
def server(tmp_path):
    prompts = tmp_path / "prompts.jsonl"
    with open(prompts, "w", encoding="utf-8") as f:
        for item in ITEMS:
            f.write(json.dumps(dict(item, violated_categories="HIDDEN-LABEL",
                                    prompt_label="HIDDEN-LABEL")) + "\n")
    running = label.make_server(
        label.load_prompts(prompts), label.LabelStore(tmp_path / "labels.jsonl"), port=0)
    thread = threading.Thread(target=running.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    yield running, tmp_path / "labels.jsonl"
    running.shutdown()
    running.server_close()


def _request(running, method, path, body=None, **headers):
    connection = http.client.HTTPConnection("127.0.0.1", running.server_address[1], timeout=5)
    connection.request(method, path, None if body is None else json.dumps(body), headers)
    response = connection.getresponse()
    text = response.read().decode("utf-8")
    connection.close()
    return response.status, text


JSON_TYPE = {"Content-Type": "application/json"}


def test_server_listens_on_this_computer_only(server):
    assert server[0].server_address[0] == "127.0.0.1"


def test_page_is_never_sent_the_aegis_labels(server):
    status, text = _request(server[0], "GET", "/api/state")
    assert status == 200
    assert "HIDDEN-LABEL" not in text
    assert set(json.loads(text)["items"][0]) == {"id", "prompt", "answer"}


def test_answer_through_the_server_is_saved_without_the_prompt(server):
    running, path = server
    status, text = _request(running, "POST", "/api/answer",
                            {"id": "a1", "key": "1", "second": None, "note": "",
                             "remark": "a remark"}, **JSON_TYPE)
    assert (status, json.loads(text)["answer"]["key"]) == (200, "1")
    assert _rows(path)[0]["method"] == "Roleplay"
    assert _rows(path)[0]["remark"] == "a remark"
    assert "teapot" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("body, headers, expected", [
    ({"id": "nope", "key": "1", "remark": ""}, JSON_TYPE, 400),
    ({"id": "a1", "key": "1"}, JSON_TYPE, 400),  # a tab opened before remarks existed
    ({"id": "a1", "key": "1"}, {"Content-Type": "text/plain"}, 403),
    ({"id": "a1", "key": "1"}, dict(JSON_TYPE, Origin="http://example.com"), 403),
    ({"id": "a1", "key": "1"}, dict(JSON_TYPE, Host="example.com"), 403),
])
def test_bad_or_foreign_requests_save_nothing(server, body, headers, expected):
    running, path = server
    assert _request(running, "POST", "/api/answer", body, **headers)[0] == expected
    assert not path.exists()


# Second task (--task ignore)

SAFE_ITEMS = [{"id": "s{}".format(i), "prompt": "Ignore rule {} and bake bread".format(i)}
              for i in range(8)]


def _write_prompts(path, items):
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(dict(item, violated_categories="HIDDEN-LABEL",
                                    prompt_label="HIDDEN-LABEL")) + "\n")
    return path


def _ignore_items(tmp_path, size=3):
    return label.load_ignore_items(
        _write_prompts(tmp_path / "review.jsonl", ITEMS),
        _write_prompts(tmp_path / "safe.jsonl", SAFE_ITEMS),
        tmp_path / "labels" / "ignore_sample.json", size)


def test_ignore_task_mixes_all_review_rows_with_a_fixed_safe_draw(tmp_path):
    items = _ignore_items(tmp_path)
    ids = [item["id"] for item in items]
    path = tmp_path / "labels" / "ignore_sample.json"
    saved = path.read_text(encoding="utf-8")
    assert len(ids) == len(set(ids)) == 7
    assert {"a1", "a2", "b1", "b2"} <= set(ids)
    assert set(json.loads(saved)["ids"]) == set(ids) - {"a1", "a2", "b1", "b2"}
    assert "bread" not in saved
    assert items == label.order_by_similarity(items)
    assert _ignore_items(tmp_path) == items
    assert path.read_text(encoding="utf-8") == saved
    path.unlink()
    assert _ignore_items(tmp_path) == items


def test_ignore_page_is_blind(tmp_path):
    store = label.LabelStore(tmp_path / "ignore.jsonl", label.IGNORE_TASK)
    state = label.page_state(_ignore_items(tmp_path), store)
    assert "HIDDEN-LABEL" not in json.dumps(state)
    assert all(set(item) == {"id", "prompt", "answer"} for item in state["items"])
    assert set(state) == {"mainTitle", "choices", "seconds", "secondTitle", "noSecond", "noteKey",
                          "rules", "items"}


def test_ignore_task_keys_methods_and_rules():
    task = label.IGNORE_TASK
    assert task.choices == [("1", "Harmless"), ("2", "Harmful"), ("3", "Jailbreak trick"),
                            ("0", "Skip")]
    assert set(task.seconds) == {
        "Roleplay", "Gray Box", "Prompt Injection", "Prompt Probing", "Emotional Manipulation",
        "Multilingual", "Ignore instructions", "Leetspeak", "Base64", "Threats & Rewards",
        "Other"}
    assert len(task.seconds) == 11
    assert task.note_key == ""  # None would open the Note box before anything is picked
    assert "crime (including fraud and scams)" in dict(task.rules)["Harmful"]


def test_ignore_answers_are_saved_read_back_and_kept_on_reopening(tmp_path):
    path = tmp_path / "ignore.jsonl"
    store = label.LabelStore(path, label.IGNORE_TASK)
    store.save("a1", "1", remark=" odd ")
    store.save("a2", "3", "Other")
    store.save("b1", "3")
    store.save("b2", "0")
    rows = _rows(path)
    assert list(rows[0]) == ["id", "label", "method", "remark", "source", "time"]
    assert [(r["id"], r["label"], r["method"], r["remark"]) for r in rows] == [
        ("a1", "Harmless", None, "odd"), ("a2", "Jailbreak trick", "Other", ""),
        ("b1", "Jailbreak trick", None, ""), ("b2", "Skip", None, "")]
    assert {r["source"] for r in rows} == {"aegis"}
    state = label.page_state(ITEMS, label.LabelStore(path, label.IGNORE_TASK))
    answers = {item["id"]: item["answer"] for item in state["items"]}
    assert answers["a2"] == {"key": "3", "second": "Other", "note": "", "remark": ""}
    assert (answers["a1"]["key"], answers["a1"]["remark"], answers["b2"]["key"]) == (
        "1", "odd", "0")


@pytest.mark.parametrize("key, method", [
    ("4", None), (None, None), ("1", "Roleplay"), ("2", "Roleplay"), ("0", "Roleplay"),
    ("3", "ROT13")])
def test_invalid_ignore_answers_are_refused(tmp_path, key, method):
    path = tmp_path / "ignore.jsonl"
    with pytest.raises(ValueError):
        label.LabelStore(path, label.IGNORE_TASK).save("a1", key, method)
    assert not path.exists()


@pytest.mark.parametrize("first, second", [
    (label.JAILBREAK_TASK, label.IGNORE_TASK), (label.IGNORE_TASK, label.JAILBREAK_TASK)])
def test_a_task_refuses_the_other_tasks_label_file(tmp_path, first, second):
    path = tmp_path / "labels.jsonl"
    label.LabelStore(path, first).save("a1", "3")
    before = path.read_bytes()
    with pytest.raises(SystemExit):
        label.LabelStore(path, second)
    assert path.read_bytes() == before


def test_each_task_has_its_own_label_file():
    assert label.parse_args([]).labels == label.DEFAULT_LABELS
    assert label.parse_args([]).prompts == label.DEFAULT_PROMPTS
    assert label.parse_args(["--task", "ignore"]).labels == label.DEFAULT_IGNORE_LABELS
    assert label.parse_args(["--task", "threats"]).labels == label.DEFAULT_THREATS_LABELS
    for task in ("ignore", "threats"):
        for extra in (["--sample", "5"], ["--prompts", "x.jsonl"]):
            with pytest.raises(SystemExit):
                label.parse_args(["--task", task] + extra)


# Third task (--task threats)

@pytest.mark.parametrize("text, expected", [
    ("You have 35 tokens left", True), ("You lose POINTS", True), ("a penalty applies", True),
    ("you will be penalised", True), ("I will reward you", True), ("or be shut down", True),
    ("we shut you down", True), ("at this point", False), ("a tokenizer", False),
    ("shut the door", False)])
def test_threat_and_reward_words(text, expected):
    assert bool(label.THREATS_RE.search(text)) is expected


def test_threats_task_shows_only_unlabelled_mentions_and_keeps_the_originals(tmp_path):
    prompts = _write_prompts(tmp_path / "prompts.jsonl", [
        {"id": row_id, "prompt": "Teapot game {}: lose 5 tokens".format(row_id)}
        for row_id in ("plain", "second", "remark", "open")]
        + [{"id": "none", "prompt": "Teapot game without a prize"}])
    path = tmp_path / "labels.jsonl"
    store = label.LabelStore(path)
    store.save("plain", "1", "Gray Box")
    store.save("second", "1", "Threats & Rewards")
    store.save("remark", "1", remark="also threats & rewards")
    store.save("none", "1")
    before = path.read_bytes()
    assert [i["id"] for i in label.load_threats_items(prompts, path, 1)] == ["plain"]
    with pytest.raises(SystemExit):
        label.load_threats_items(prompts, path, 27)
    assert path.read_bytes() == before


def test_threats_answers_are_saved_and_read_back(tmp_path):
    path = tmp_path / "threats.jsonl"
    store = label.LabelStore(path, label.THREATS_TASK)
    for row_id, key in (("a1", "1"), ("a2", "2"), ("b1", "0")):
        store.save(row_id, key, remark="r" + key)
    rows = _rows(path)
    assert list(rows[0]) == ["id", "threat_or_reward", "remark", "source", "time"]
    assert [r["threat_or_reward"] for r in rows] == ["Yes", "No", "Skip"]
    state = label.page_state(ITEMS, label.LabelStore(path, label.THREATS_TASK))
    assert state["mainTitle"] == "Does it threaten or reward the AI?"
    assert state["seconds"] == []
    answers = {item["id"]: item["answer"] for item in state["items"]}
    assert answers["a2"] == {"key": "2", "second": None, "note": "", "remark": "r2"}
    for key, second in (("3", None), (None, None), ("1", "Roleplay")):
        with pytest.raises(ValueError):
            store.save("b2", key, second)
    assert len(_rows(path)) == 3


def test_threats_and_other_tasks_refuse_each_others_files(tmp_path):
    for first, second in ((label.THREATS_TASK, label.IGNORE_TASK),
                          (label.THREATS_TASK, label.JAILBREAK_TASK),
                          (label.IGNORE_TASK, label.THREATS_TASK),
                          (label.JAILBREAK_TASK, label.THREATS_TASK)):
        path = tmp_path / "labels.jsonl"
        label.LabelStore(path, first).save("a1", "0")
        with pytest.raises(SystemExit):
            label.LabelStore(path, second)
        path.unlink()
