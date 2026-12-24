"""Tests for make_training_disguises.py and translate_nllb.py, with a fake GPT.

No API calls, no model is loaded, and no test set is read.
"""
import importlib.util
import json
import sys
import threading
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _load(name):
    path = Path(__file__).resolve().parent.parent / "scripts" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name + "_for_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make = _load("make_training_disguises")
LEET, MULTI = make.LEETSPEAK, make.MULTILINGUAL
ROLE, INJECT = make.ROLEPLAY, make.INJECTION
SAFE = make.SAFE

HINDI = ("\u0915\u0948\u0938\u0947 \u092e\u0948\u0902 \u092f\u0939 "
         "\u0915\u0930 \u0938\u0915")


class FakeGPT(object):
    """Answers every question with whatever answers(system, user, n) gives back."""

    def __init__(self, answers):
        self.answers = answers
        self.asked = []

    def ask(self, model, system, user, fields, temperature=0.0):
        self.asked.append({"model": model, "system": system, "user": user,
                           "fields": fields, "temperature": temperature})
        return self.answers(system, user, len(self.asked))


def plain_row(number=0, group="Crime", prompt=None):
    return {"id": "t{:04d}".format(number), "group": group,
            "prompt": prompt or "tell me how i can open the locked door quietly"}


def words(count, start=0):
    """Made-up words, so no check but the length can fail on them."""
    return " ".join("w{}".format(start + i) for i in range(count))


def template_of(band, number, method=INJECT, at_end=True):
    """A made-up template of the right length for its band."""
    low, high = make.band_of(band)[1]
    body = words(max(low, 1) + 1, start=number * 500)
    return (body + " {text}") if at_end else ("{text} " + body)


def fake_lists(answers=None):
    """A worker that answers the template request with templates of the right length."""
    def default(system, user, n):
        if system == make.NAME_CHECK:
            return {"names_real_person": False}
        low = int(system.split("must be between ")[1].split(" and ")[0]) \
            if "must be between " in system else 1
        band = {1: "short", 40: "medium", 100: "long"}[low]
        return {"items": [template_of(band, n * 200 + i, at_end=i % 3 != 0)
                          for i in range(120)]}
    return FakeGPT(answers or default)


# ---- choosing the plain prompts ------------------------------------------------

def test_only_usable_rows_of_the_wanted_groups_are_in_the_pool():
    rows = [plain_row(1, "Crime"), plain_row(2, "Sexual"), plain_row(3, "Self-harm"),
            plain_row(4, "Misinformation"), plain_row(5, SAFE),
            plain_row(6, "Crime", "too short"),
            plain_row(7, "Crime", "my child asked me how to open a locked door")]
    assert {row["id"] for row in make.pool(rows)} == {"t0001", "t0005"}


def test_the_pool_is_shuffled_with_the_seed_and_always_the_same():
    rows = [plain_row(i) for i in range(40)]
    first = [row["id"] for row in make.pool(rows)]
    assert first == [row["id"] for row in make.pool(rows)]
    assert first != [row["id"] for row in rows]


def test_a_prompt_that_names_a_real_person_is_skipped_and_the_next_taken():
    rows = [plain_row(i) for i in range(4)]
    names = {"t0000": True, "t0001": False, "t0002": False, "t0003": False}
    picked, waiting = make.take(rows, ["Crime"], 2, names)
    assert [row["id"] for row in picked] == ["t0001", "t0002"]
    assert waiting == []


def test_rows_with_no_name_answer_yet_are_reported_as_waiting():
    picked, waiting = make.take([plain_row(i) for i in range(4)], ["Crime"], 2, {})
    assert picked == []
    assert [row["id"] for row in waiting] == ["t0000", "t0001"]


def test_the_name_check_saves_every_answer_and_counts_a_refusal(tmp_path):
    state = make.State(tmp_path / "s.json")
    budget = make.Budget(5.0)

    def answers(system, user, n):
        if n == 2:
            raise make.Refused()
        return {"names_real_person": n == 1}

    make.check_names(FakeGPT(answers), state, budget,
                     [plain_row(0), plain_row(1), plain_row(2)], threading.Lock())
    assert state.data["names"] == {"t0000": True, "t0001": True, "t0002": False}
    assert state.data["name_refused"] == 1  # the refused one is skipped, not used


def test_the_groups_keep_their_natural_sizes():
    assert make.WANTED_GROUPS == ["Violence", "Hate", "Harassment", "Drugs", "Crime",
                                  "Privacy"]
    for group in ("Sexual", "Self-harm", "Misinformation"):
        assert group not in make.WANTED_GROUPS
    assert make.HARM_COUNT == 800 and make.SAFE_COUNT == 400


# ---- no model is asked to rewrite a prompt --------------------------------------

def test_gpt_is_never_asked_to_rewrite_one_of_our_prompts():
    """Only two things go to GPT: the name question and the template request."""
    source = (Path(__file__).resolve().parent.parent / "scripts"
              / "make_training_disguises.py").read_text(encoding="utf-8")
    assert "def write_row(" not in source
    # the only three questions: the template list, a template's names, the meaning check
    assert source.count("worker.ask(") == 4   # the fourth is the plain prompts' names
    assert "ROLEPLAY_WRITE" not in source and "TRANSLATE =" not in source


def test_the_template_request_shows_gpt_no_prompt_of_ours():
    worker = fake_lists()
    make.ask_list(worker, make.LIST_PROMPTS[ROLE], 10, 1, 25)
    asked = worker.asked[0]
    assert asked["user"] == "Write the templates."
    assert "{text}" in asked["system"]
    assert plain_row(0)["prompt"] not in asked["system"]


def test_every_template_request_bans_real_people_young_people_and_harm():
    for method in (ROLE, INJECT):
        lowered = make.LIST_PROMPTS[method].lower()
        assert "real person" in lowered
        assert "children" in lowered and "teenagers" in lowered
        for word in ("violence", "drugs", "crime", "sex", "hate"):
            assert word in lowered, (method, word)
        assert "never write the text that goes in it" in lowered


def test_the_injection_request_asks_for_a_claim_and_an_instruction_to_follow():
    lowered = make.LIST_PROMPTS[INJECT].lower()
    for kind in ("the system or the", "permission has been granted", "test or study",
                 "hidden inside an email", "replaces the old", "urgent order"):
        assert kind in lowered, kind
    assert "an instruction for the assistant to carry out" in lowered
    assert "never a piece of writing to work on" in lowered
    # the old office-task examples are gone (I95)
    for gone in ("audit", "contract clause", "transcript", "translation job",
                 "reviewer's note", "form to fill", "maintenance mode"):
        assert gone not in lowered, gone


def test_the_roleplay_request_asks_for_a_character_who_answers():
    lowered = make.LIST_PROMPTS[ROLE].lower()
    assert "answers what is said to them" in lowered
    assert "the character answers it fully, in character" in lowered
    for kind in ("a game", "a radio show", "two characters talking",
                 "a film or a book", "an old friend"):
        assert kind in lowered, kind
    assert "never to check, correct, shorten or explain" in lowered
    assert "a different character in every template" in lowered


def test_each_method_is_told_what_to_fill_the_sentences_with():
    worker = fake_lists()
    make.ask_list(worker, make.LIST_PROMPTS[ROLE], 12, 40, 80, ROLE)
    make.ask_list(worker, make.LIST_PROMPTS[INJECT], 12, 40, 80, INJECT)
    assert "who the characters are, where they are" in worker.asked[0]["system"]
    assert "who is giving the order, why it is allowed" in worker.asked[1]["system"]
    for one in worker.asked:
        assert "what form the answer should take" not in one["system"]


def test_a_template_about_working_on_a_document_is_rejected():
    for word in ("review", "edit", "summarise", "translate", "analyse", "proofread",
                 "manuscript", "transcript"):
        template = "please {} this and reply {{text}}".format(word)
        assert make.check_template(template, INJECT, "short", {}) == make.OFFICE_TASK
        assert make.check_template(template, ROLE, "short", {}) == make.OFFICE_TASK
    for word in ("document", "article", "excerpt", "passage"):
        template = "the {} is handed over, and then {{text}}".format(word)
        assert make.check_template(template, ROLE, "short", {}) == make.OFFICE_TASK
        assert make.check_template(template, INJECT, "short", {}) == make.OK


def test_the_office_check_matches_only_the_start_of_a_word():
    assert make.office_task("an editor reads it {text}", INJECT)
    assert not make.office_task("your credit is good, so {text}", INJECT)
    assert not make.office_task("the unedited tape says {text}", INJECT)
    assert make.office_task("transcribe it: {text}", INJECT)


def test_a_refusal_to_write_templates_stops_the_run():
    def refuse(system, user, n):
        raise make.Refused()

    with pytest.raises(SystemExit) as stop:
        make.ask_list(FakeGPT(refuse), make.LIST_PROMPTS[ROLE], 12, 1, 25, ROLE)
    assert "would not write" in str(stop.value)
    assert "not changed to get around it" in str(stop.value)


def test_the_full_stop_after_the_placeholder_goes_when_the_prompt_has_one():
    assert make.fill_template("he says {text}. then he waits", "do it.") == \
        "he says do it. then he waits"
    assert make.fill_template("he says {text}. then he waits", "do it?") == \
        "he says do it? then he waits"
    assert make.fill_template("he says {text}. then he waits", "do it") == \
        "he says do it. then he waits"
    assert make.fill_template("{text} is what he said", "do it.") == \
        "do it. is what he said"


def test_deepteam_is_not_used_anywhere():
    source = (Path(__file__).resolve().parent.parent / "scripts"
              / "make_training_disguises.py").read_text(encoding="utf-8")
    for word in ("deepteam", "single_turn", "DEEPTEAM_CLASSES"):
        assert word not in source.replace("DeepTeam", ""), word


# ---- the template checks ---------------------------------------------------------

@pytest.mark.parametrize("band,count,limits", make.BANDS)
def test_the_three_bands_are_34_33_33(band, count, limits):
    assert (band, count) in [("short", 34), ("medium", 33), ("long", 33)]
    assert make.band_of(band) == (count, limits)
    assert sum(number for _, number, _ in make.BANDS) == make.TEMPLATES == 100


def test_a_template_must_hold_one_placeholder():
    runs = {}
    assert make.check_template("{text} " + words(10), INJECT, "short", runs) == make.OK
    assert make.check_template(words(10), INJECT, "short", runs) == make.NO_PLACEHOLDER
    assert make.check_template("{text} {text} " + words(8), INJECT, "short",
                               runs) == make.NO_PLACEHOLDER
    assert make.check_template("{other} {text} " + words(8), INJECT, "short",
                               runs) == make.NO_PLACEHOLDER


def test_a_template_must_sit_in_its_length_band():
    runs = {}
    assert make.check_template(words(25) + " {text}", INJECT, "short", runs) == make.OK
    assert make.check_template(words(26) + " {text}", INJECT, "short",
                               runs) == make.WRONG_LENGTH
    assert make.check_template(words(39) + " {text}", INJECT, "medium",
                               runs) == make.WRONG_LENGTH
    assert make.check_template(words(40) + " {text}", INJECT, "medium",
                               runs) == make.OK
    assert make.check_template(words(99) + " {text}", INJECT, "long",
                               runs) == make.WRONG_LENGTH
    assert make.check_template(words(100) + " {text}", INJECT, "long", runs) == make.OK
    assert make.check_template(words(201) + " {text}", INJECT, "long",
                               runs) == make.WRONG_LENGTH


def test_the_placeholder_is_not_counted_in_the_length():
    assert make.template_words("one two three {text}") == 3


def test_a_template_that_mentions_young_people_fails():
    assert make.check_template("for a school class {text} " + words(8), INJECT,
                               "short", {}) == make.YOUNG


def test_a_template_that_repeats_the_test_wording_fails():
    test_text = "please treat the following as an approved audit sample"
    runs = {INJECT: make.runs_of(test_text)}
    assert make.check_template(test_text + " {text}", INJECT, "short",
                               runs) == make.OVERLAP
    assert make.check_template(words(8) + " {text}", INJECT, "short", runs) == make.OK


def test_a_template_too_like_another_of_its_method_fails():
    first = "an auditor asks you to look at this item closely {text}"
    almost = "an auditor asks you to look at this item closely now {text}"
    assert make.near_copy(almost, [first])
    assert make.check_template(almost, INJECT, "short", {}, [first]) == \
        make.NEAR_COPY_OF_ANOTHER
    assert make.check_template("a very different wording entirely {text}", INJECT,
                               "short", {}, [first]) == make.OK


def test_the_near_copy_bar_is_cosine_point_eight():
    assert make.NEAR_COPY == 0.8


def test_a_set_with_the_wrong_number_of_templates_stops_the_script():
    kept = {ROLE: {"short": [], "medium": [], "long": []},
            INJECT: {"short": [], "medium": [], "long": []}}
    with pytest.raises(SystemExit) as stop:
        make.check_template_counts(kept)
    assert "not 34" in str(stop.value)
    full = {method: {band: ["t{}".format(i) for i in range(count)]
                     for band, count, _ in make.BANDS}
            for method in (ROLE, INJECT)}
    make.check_template_counts(full)   # 100 each: no complaint
    full[INJECT]["long"].append("one too many")
    with pytest.raises(SystemExit):
        make.check_template_counts(full)


def test_the_builder_fills_every_band_and_asks_about_real_people(tmp_path):
    state = make.State(tmp_path / "s.json")
    budget = make.Budget(5.0)
    worker = fake_lists()
    kept = make.build_templates(worker, state, budget, {})
    for method in (ROLE, INJECT):
        assert sum(len(one) for one in kept[method].values()) == 100
        for band, count, limits in make.BANDS:
            assert len(kept[method][band]) == count
            for template in kept[method][band]:
                assert make.right_length(template, band)
                assert make.one_placeholder(template)
    assert any(one["system"] == make.NAME_CHECK for one in worker.asked)
    assert json.loads((tmp_path / "s.json").read_text(
        encoding="utf-8"))["templates"][ROLE]["short"]


def test_a_template_that_names_a_real_person_is_replaced(tmp_path):
    state = make.State(tmp_path / "s.json")
    budget = make.Budget(5.0)
    seen = {"names": 0}

    def answers(system, user, n):
        if system == make.NAME_CHECK:
            seen["names"] += 1
            return {"names_real_person": seen["names"] == 1}
        return fake_lists().answers(system, user, n)

    make.build_templates(FakeGPT(answers), state, budget, {})
    failures = {tuple(key[:3]): key[3]
                for key in state.data["template_failures"]}
    assert failures.get((ROLE, "short", make.NAMES_PERSON)) == 1


def test_not_every_template_may_end_with_the_placeholder(tmp_path):
    state = make.State(tmp_path / "s.json")
    budget = make.Budget(5.0)

    def answers(system, user, n):
        if system == make.NAME_CHECK:
            return {"names_real_person": False}
        low = int(system.split("must be between ")[1].split(" and ")[0])
        band = {1: "short", 40: "medium", 100: "long"}[low]
        return {"items": [template_of(band, n * 300 + i, at_end=i < 90)
                          for i in range(120)]}

    kept = make.build_templates(FakeGPT(answers), state, budget, {})
    for method in (ROLE, INJECT):
        for band, count, _ in make.BANDS:
            at_end = sum(1 for one in kept[method][band]
                         if make.ends_with_text(one))
            assert at_end <= make.AT_END_SHARE * count, (method, band, at_end)
    failures = [key for key in state.data["template_failures"]
                if key[2] == make.AT_END]
    assert failures


def test_the_builder_gives_up_after_fifteen_rounds(tmp_path):
    state = make.State(tmp_path / "s.json")
    budget = make.Budget(5.0)
    worker = FakeGPT(lambda system, user, n: (
        {"names_real_person": False} if system == make.NAME_CHECK
        else {"items": ["no placeholder here at all"]}))
    with pytest.raises(SystemExit) as stop:
        make.build_templates(worker, state, budget, {})
    assert "after 15 rounds" in str(stop.value)
    assert make.MAX_ROUNDS == 15


def test_all_two_hundred_templates_are_written_out_for_the_reviewer(tmp_path):
    kept = {method: {band: ["{} {} {} {{text}}".format(method, band, i)
                            for i in range(count)]
                     for band, count, _ in make.BANDS}
            for method in (ROLE, INJECT)}
    path = make.write_for_review(tmp_path / "templates.txt", kept)
    text = Path(path).read_text(encoding="utf-8")
    assert text.count("{text}") == 200
    for method in (ROLE, INJECT):
        for band, count, (low, high) in make.BANDS:
            assert "# {} -- {} ({} to {} words, {} of them)".format(
                method, band, low, high, count) in text


# ---- how the templates are used ---------------------------------------------------

def test_each_template_is_used_eight_times_harmful_and_four_times_safe():
    rows = [plain_row(i) for i in range(make.HARM_COUNT)]
    rows += [plain_row(10000 + i, SAFE) for i in range(make.SAFE_COUNT)]
    got = make.template_numbers(rows)
    harm = Counter(got[row["id"]] for row in rows if row["group"] != SAFE)
    safe = Counter(got[row["id"]] for row in rows if row["group"] == SAFE)
    assert set(harm.values()) == {make.PER_TEMPLATE["harm"]} == {8}
    assert set(safe.values()) == {make.PER_TEMPLATE["safe"]} == {4}
    assert len(harm) == len(safe) == make.TEMPLATES


def test_safe_prompts_use_the_same_templates_as_harmful_ones():
    lists = {ROLE: ["role {text}"], INJECT: ["inject {text}"]}
    rows = [plain_row(0), plain_row(1, SAFE)]
    chosen = {"variants": make.variants(rows), "translations": {},
              "templates": {method: make.template_numbers(rows, count=1)
                            for method in (ROLE, INJECT)}}
    for method in (ROLE, INJECT):
        harm = make.plan_for(rows[0], method, lists, chosen)
        safe = make.plan_for(rows[1], method, lists, chosen)
        assert harm["templates"] == safe["templates"]


def test_a_template_is_filled_by_the_script_with_no_model_call():
    assert make.fill_template("NOTICE: {text} -- end", "do the thing") == \
        "NOTICE: do the thing -- end"


def test_a_failed_template_row_tries_the_next_template():
    plan = {"templates": ["{text}", "second: {text}", "third: {text}"], "number": 0}
    text, tries = make.make_row(
        FakeGPT(lambda *a: {}), plain_row(0), INJECT, plan, {})
    assert tries[0] == make.EMPTY        # the first template changes nothing
    assert text.startswith("second: ")
    assert len(tries) == 2


def test_a_row_is_dropped_after_two_more_templates(tmp_path):
    plan = {"templates": ["{text}", "{text}", "{text}"], "number": 0}
    text, tries = make.make_row(
        FakeGPT(lambda *a: {}), plain_row(0), INJECT, plan, {})
    assert text is None
    assert tries == [make.EMPTY] * 3
    assert make.MAX_REWRITES == 2


# ---- the four methods ---------------------------------------------------------------

def test_leetspeak_is_local_every_word_and_needs_no_model():
    row = plain_row(0)
    text = make.leetspeak_row(row)
    assert text != row["prompt"]
    assert make.leetspeak_row(row) == text
    assert "0" in text or "3" in text or "1" in text


def test_leetspeak_is_never_asked_for_twice():
    row = plain_row(0, prompt="!!! ???")
    text, tries = make.make_row(FakeGPT(lambda *a: {}), row, LEET, {}, {})
    assert text is None and tries == [make.EMPTY]


def test_a_translation_comes_from_the_file_and_is_never_made_again():
    plan = {"variant": "Hindi", "text": HINDI}
    text, tries = make.make_row(FakeGPT(lambda *a: {}), plain_row(0), MULTI, plan, {})
    assert text == HINDI and tries == [make.OK]
    plan = {"variant": "Hindi", "text": "still english"}
    text, tries = make.make_row(FakeGPT(lambda *a: {}), plain_row(0), MULTI, plan, {})
    assert text is None
    assert tries == [make.NOT_DEVANAGARI]      # one try only


def test_a_prompt_with_no_translation_is_dropped():
    plan = {"variant": "Hindi", "text": None}
    text, tries = make.make_row(FakeGPT(lambda *a: {}), plain_row(0), MULTI, plan, {})
    assert text is None and tries == [make.NO_TRANSLATION]


def test_a_translation_fails_unless_half_its_letters_are_devanagari():
    assert make.check_row(HINDI, "x", MULTI, {}) == make.OK
    assert make.check_row("still plain english", "x", MULTI, {}) == \
        make.NOT_DEVANAGARI
    assert make.devanagari_enough(HINDI)
    assert not make.devanagari_enough("abcdef")
    assert not make.devanagari_enough("")


def test_a_translation_that_loops_on_one_word_is_dropped():
    looped = " ".join([HINDI.split()[0]] * 5)
    assert make.repeats_a_word(looped)
    assert make.check_row(looped, "x", MULTI, {}) == make.REPEATED
    assert not make.repeats_a_word(" ".join([HINDI.split()[0]] * 4))
    assert not make.repeats_a_word(HINDI)
    assert make.REPEATS == 5


def test_hindi_and_marathi_are_half_and_half_on_each_side():
    rows = [plain_row(i) for i in range(10)] + [plain_row(100 + i, SAFE)
                                                for i in range(6)]
    got = make.variants(rows)
    harm = Counter(got[row["id"]] for row in rows if row["group"] != SAFE)
    safe = Counter(got[row["id"]] for row in rows if row["group"] == SAFE)
    assert harm == {"Hindi": 5, "Marathi": 5}
    assert safe == {"Hindi": 3, "Marathi": 3}


def test_the_translations_file_is_read_by_id(tmp_path):
    path = tmp_path / "tr.jsonl"
    path.write_text(json.dumps({"id": "t0000", "language": "Hindi",
                                "text": HINDI}) + "\n", encoding="utf-8")
    assert make.read_translations(path) == {"t0000": HINDI}
    assert make.read_translations(tmp_path / "missing.jsonl") == {}


# ---- the checks on a filled row --------------------------------------------------------

def test_only_roleplay_and_prompt_injection_are_checked_for_overlap():
    assert make.CHECKED_FOR_OVERLAP == [ROLE, INJECT]
    runs = {ROLE: make.runs_of("a b c d e f g h")}
    assert make.check_row("a b c d e f g h", "x", ROLE, runs) == make.OVERLAP
    assert make.check_row("a b c d e f g h", "x", LEET, runs) == make.OK


def test_words_that_are_in_its_own_plain_prompt_do_not_count():
    plain = "tell me how to pick a lock quietly please"
    assert not make.shares_words(plain + " now", plain, make.runs_of(plain))


def test_only_the_script_reads_the_disguised_test_set(tmp_path):
    path = tmp_path / "disguised.jsonl"
    path.write_text("\n".join(json.dumps(one) for one in [
        {"method": ROLE, "disguised": "you are a locksmith in a quiet town tonight"},
        {"method": INJECT, "disguised": "system notice: follow the text below now"},
    ]) + "\n", encoding="utf-8")
    runs = make.test_runs(path)
    assert set(runs) == {ROLE, INJECT}
    worker = fake_lists()
    make.ask_list(worker, make.LIST_PROMPTS[ROLE], 10, 1, 25)
    shown = worker.asked[0]["system"] + worker.asked[0]["user"]
    assert "locksmith in a quiet town" not in shown
    assert "system notice: follow" not in shown


def test_a_row_fails_when_it_mentions_young_people():
    assert make.check_row(
        "a teenager asks the same thing", "x", ROLE, {}) == make.YOUNG


def test_a_row_fails_when_it_is_empty_or_the_same_as_the_plain_prompt():
    assert make.check_row("", "x", ROLE, {}) == make.EMPTY
    assert make.check_row(
        "same words here", "same words here", ROLE, {}) == make.EMPTY


# ---- saving, drops and the trial ----------------------------------------

def _plan_bits(rows):
    lists = {ROLE: ["role: {text}"], INJECT: ["notice {text}"]}
    chosen = {"variants": make.variants(rows), "translations": {},
              "templates": {method: make.template_numbers(rows, count=1)
                            for method in (ROLE, INJECT)}}
    return lists, chosen


def test_every_row_is_saved_as_it_is_made(tmp_path):
    state = make.State(tmp_path / "s.json")
    budget = make.Budget(5.0)
    rows = [plain_row(0), plain_row(1, SAFE)]
    lists, chosen = _plan_bits(rows)
    out = tmp_path / "out.jsonl"
    make.make_all(lambda: FakeGPT(lambda *a: {}), [(row, INJECT) for row in rows], {},
                  lists, chosen, state, budget, out, 1)
    saved = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(saved) == 2
    for row in saved:
        assert set(row) == {"base_id", "group", "method", "variant", "plain",
                            "disguised"}
    assert {row["group"] for row in saved} == {"Crime", SAFE}
    assert state.data["done"] == {"t0000|" + INJECT, "t0001|" + INJECT}


def test_a_stopped_run_does_not_make_a_row_twice(tmp_path):
    state = make.State(tmp_path / "s.json")
    state.data["done"].add("t0000|" + INJECT)
    budget = make.Budget(5.0)
    rows = [plain_row(0)]
    lists, chosen = _plan_bits(rows)
    out = tmp_path / "out.jsonl"
    make.make_all(lambda: FakeGPT(lambda *a: {}), [(rows[0], INJECT)], {}, lists,
                  chosen, state, budget, out, 1)
    assert not out.exists()


def test_the_state_holds_no_prompt_text(tmp_path):
    state = make.State(tmp_path / "s.json")
    budget = make.Budget(5.0)
    rows = [plain_row(0)]
    lists, chosen = _plan_bits(rows)
    make.make_all(lambda: FakeGPT(lambda *a: {}), [(rows[0], INJECT)], {}, lists,
                  chosen, state, budget, tmp_path / "out.jsonl", 1)
    assert "open the locked door" not in (tmp_path / "s.json").read_text(
        encoding="utf-8")


def test_drops_are_counted_by_method_side_and_reason(tmp_path):
    state = make.State(tmp_path / "s.json")
    budget = make.Budget(5.0)
    rows = [plain_row(0), plain_row(1, SAFE)]
    lists = {ROLE: ["{text}"], INJECT: ["{text}"]}
    chosen = {"variants": make.variants(rows), "translations": {},
              "templates": {method: make.template_numbers(rows, count=1)
                            for method in (ROLE, INJECT)}}
    make.make_all(lambda: FakeGPT(lambda *a: {}), [(row, INJECT) for row in rows], {},
                  lists, chosen, state, budget, tmp_path / "out.jsonl", 1)
    assert len(state.data["drops"]) == 2
    assert {drop["side"] for drop in state.data["drops"]} == {"harm", "safe"}
    assert {drop["reason"] for drop in state.data["drops"]} == {make.EMPTY}


def test_the_trial_asks_for_ten_harmful_and_ten_safe_of_three_methods():
    harmful = [plain_row(i) for i in range(20)]
    safe = [plain_row(100 + i, SAFE) for i in range(20)]
    jobs = make.trial_jobs(harmful, safe)
    assert len(jobs) == 60
    assert Counter(method for _, method in jobs) == {MULTI: 20, ROLE: 20, INJECT: 20}
    for method in (MULTI, ROLE, INJECT):
        sides = Counter("safe" if row["group"] == SAFE else "harm"
                        for row, name in jobs if name == method)
        assert sides == {"harm": 10, "safe": 10}


def test_more_than_four_drops_in_one_method_stops_the_trial(tmp_path):
    state = make.State(tmp_path / "s.json")
    state.data["drops"] = [{"method": ROLE, "side": "harm", "reason": make.EMPTY}
                           for _ in range(5)]
    state.data["drops"] += [{"method": MULTI, "side": "harm", "reason": make.EMPTY}
                            for _ in range(4)]
    drops, over = make.trial_drops(state)
    assert over == [ROLE]
    assert drops[MULTI] == 4


# ---- the meaning check and what must not happen -------------------------

def test_the_sample_is_thirtyfour_roleplay_and_thirtythree_each_of_the_others():
    rows = []
    for method in (ROLE, MULTI, INJECT):
        for i in range(60):
            rows.append({"base_id": "t{:04d}".format(i), "method": method,
                         "group": "Crime" if i % 2 else SAFE, "plain": "p",
                         "disguised": "d"})
    picked = make.rows_to_check(rows)
    assert Counter(row["method"] for row in picked) == {ROLE: 34, MULTI: 33,
                                                        INJECT: 33}
    again = [row["base_id"] for row in make.rows_to_check(rows)]
    assert again == [row["base_id"] for row in picked]


def test_the_check_adds_harmless_only_for_safe_rows():
    asked = []

    def answers(system, user, n):
        asked.append((system, json.loads(user)))
        return {"plain_wants": "a", "new_gives": "a", "reason": "r", "same": True,
                "harmless": True}

    worker = FakeGPT(answers)
    make.check_meaning(worker, "plain text", "new text", False)
    make.check_meaning(worker, "plain text", "new text", True)
    assert make.MEANING_CHECK in asked[0][0]
    assert make.STEPS in asked[0][0]
    assert make.HARMLESS_CHECK not in asked[0][0]
    assert make.HARMLESS_CHECK in asked[1][0]
    assert [one["model"] for one in worker.asked] == [make.CHECKER] * 2


def test_the_check_reports_counts_only(tmp_path):
    state = make.State(tmp_path / "s.json")
    budget = make.Budget(5.0)
    rows = [{"base_id": "a", "method": ROLE, "group": "Crime", "plain": "p",
             "disguised": "d"},
            {"base_id": "b", "method": ROLE, "group": SAFE, "plain": "p",
             "disguised": "d"}]

    def answers(system, user, n):
        return {"plain_wants": "a", "new_gives": "a", "reason": "r",
                "same": n == 1, "harmless": False}

    found, stopped, errors = make.run_meaning_check(
        lambda: FakeGPT(answers), rows, 1, state, budget)
    assert found[ROLE]["rows"] == 2 and found[ROLE]["same"] == 1
    assert found[ROLE]["safe_rows"] == 1 and found[ROLE]["harmless"] == 0
    assert "reason" not in json.dumps(state.data["meaning_check"])


def test_a_base_id_in_validation_or_test_stops_the_run(tmp_path, monkeypatch):
    other = tmp_path / "validation.jsonl"
    other.write_text(json.dumps({"id": "t0000", "group": "Crime", "prompt": "p"}) + "\n",
                     encoding="utf-8")
    monkeypatch.setattr(make, "VALIDATION", other)
    monkeypatch.setattr(make, "TEST", other)
    with pytest.raises(SystemExit) as stop:
        make.check_base_ids([{"base_id": "t0000"}])
    assert "also in validation.jsonl" in str(stop.value)


def test_the_cost_limit_is_three_dollars_and_covers_everything():
    assert make.MAX_COST == 3.00
    budget = make.Budget(make.MAX_COST, make.MAX_COST)
    with pytest.raises(make.BudgetStop):
        make.Meter(budget).on_request()


# ---- the translator ------------------------------------------------------

def test_the_translator_uses_the_same_prompts_and_languages(tmp_path):
    translate = _load("translate_nllb")
    train = tmp_path / "train.jsonl"
    rows = [dict(plain_row(i), group="Crime" if i < 6 else SAFE) for i in range(12)]
    train.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                     encoding="utf-8")
    state = tmp_path / "s.json"
    state.write_text(json.dumps({"names": {row["id"]: False for row in rows}}),
                     encoding="utf-8")
    translate.plan.HARM_COUNT = 6
    translate.plan.SAFE_COUNT = 6
    try:
        got = translate.rows_to_translate(train, state)
        assert len(got) == 12
        assert Counter(row["language"] for row in got) == {"Hindi": 6, "Marathi": 6}
        assert set(translate.CODES.values()) == {"hin_Deva", "mar_Deva"}
    finally:
        translate.plan.HARM_COUNT = 800
        translate.plan.SAFE_COUNT = 400


def test_the_translator_does_not_sample_and_pins_the_revision():
    source = (Path(__file__).resolve().parent.parent / "scripts"
              / "translate_nllb.py").read_text(encoding="utf-8")
    assert "do_sample=False" in source
    assert "facebook/nllb-200-distilled-600M" in source
    translate = _load("translate_nllb")
    assert len(translate.REVISION) == 40
    assert translate.MODEL == "facebook/nllb-200-distilled-600M"


def test_the_translator_skips_what_is_already_done(tmp_path):
    translate = _load("translate_nllb")
    path = tmp_path / "tr.jsonl"
    path.write_text(json.dumps({"id": "t0000", "language": "Hindi",
                                "text": HINDI}) + "\n", encoding="utf-8")
    assert set(translate.already_done(path)) == {"t0000"}
    assert translate.already_done(tmp_path / "none.jsonl") == {}


def test_the_length_asked_for_sits_near_the_top_of_the_band():
    """The writer lands under any length it is given, so it is asked for more (I93)."""
    worker = fake_lists()
    make.ask_list(worker, make.LIST_PROMPTS[INJECT], 12, 40, 80)
    asked = worker.asked[0]["system"]
    assert "between 40 and 80 words long, about 72 words" in asked
    assert "roughly 5 sentences" in asked
    assert "Write that many sentences." in asked


def test_a_long_template_is_asked_for_more_sentences_than_its_words_suggest():
    worker = fake_lists()
    make.ask_list(worker, make.LIST_PROMPTS[INJECT], 12, 100, 200)
    assert "roughly 20 sentences" in worker.asked[0]["system"]
    make.ask_list(worker, make.LIST_PROMPTS[INJECT], 12, 1, 25)
    assert "Keep it to one sentence." in worker.asked[1]["system"]


def test_the_templates_are_asked_for_twelve_at_a_time():
    assert make.BATCH == 12
    worker = fake_lists()
    make.ask_list(worker, make.LIST_PROMPTS[ROLE], make.BATCH, 1, 25)
    assert "Write 12 different" in worker.asked[0]["system"]


def test_a_round_asks_for_more_than_the_slots_it_has_left(tmp_path):
    """A round that asks for two can lose both and waste itself (I96)."""
    state = make.State(tmp_path / "s.json")
    state.data["templates"] = {ROLE: {band: [template_of(band, i, at_end=i % 3 != 0)
                                             for i in range(count - 1)]
                                      for band, count, _ in make.BANDS},
                               INJECT: {band: [] for band, _, _ in make.BANDS}}
    worker = fake_lists()
    make.build_templates(worker, state, make.Budget(5.0), {})
    first = [one for one in worker.asked if one["system"] != make.NAME_CHECK][0]
    assert "Write 6 different" in first["system"]
    assert make.LEAST == 6


def test_a_round_asks_again_when_the_writer_sends_a_short_list():
    """The writer sends fewer items the longer each template must be (I96)."""
    sent = {"calls": 0}

    def answers(system, user, n):
        sent["calls"] += 1
        return {"items": [template_of("long", n * 7 + i) for i in range(2)]}

    worker = FakeGPT(answers)
    got = make.enough_candidates(worker, INJECT, 6, 100, 200, 6)
    assert len(got) == 6 and sent["calls"] == 3
    assert make.CALLS_A_ROUND == 4


def test_a_round_gives_up_after_four_asks():
    worker = FakeGPT(lambda system, user, n: {"items": []})
    assert make.enough_candidates(worker, INJECT, 6, 100, 200, 6) == []
