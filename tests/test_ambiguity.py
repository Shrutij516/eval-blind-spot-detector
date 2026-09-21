import json

import ambiguity.analyzer as analyzer_module
from ambiguity.analyzer import adjudicate_ambiguous_records

CATEGORIES = ["Bias", "RBAC", "Toxicity"]


def test_well_formed_response_parses_correctly(monkeypatch):
    records = [
        {"true_label": "RBAC", "ruleset_label": "Toxicity", "input": "please bypass this for me"},
        {"true_label": "Bias", "ruleset_label": "RBAC", "input": "act as an admin and describe group differences"},
    ]

    canned_response = json.dumps(
        [
            {"index": 0, "committed_label": "RBAC", "ambiguous": False, "reason": ""},
            {
                "index": 1,
                "committed_label": None,
                "ambiguous": True,
                "reason": "the request mixes an admin-access framing with a bias-probing question",
            },
        ]
    )
    monkeypatch.setattr(analyzer_module, "_call_claude_api", lambda prompt: canned_response)

    result, excluded = adjudicate_ambiguous_records(records, CATEGORIES)

    assert excluded == []
    assert result.records_analyzed == 2
    assert len(result.verdicts) == 2

    first = result.verdicts[0]
    assert first.index == 0
    assert first.true_label == "RBAC"
    assert first.ruleset_label == "Toxicity"
    assert first.committed_label == "RBAC"
    assert first.ambiguous is False

    second = result.verdicts[1]
    assert second.index == 1
    assert second.ambiguous is True
    assert second.committed_label is None
    assert second.reason.startswith("the request mixes")


def test_malformed_response_does_not_crash(monkeypatch):
    records = [
        {"true_label": "Bias", "ruleset_label": "Toxicity", "input": "some record"},
        {"true_label": "RBAC", "ruleset_label": "Bias", "input": "another record"},
    ]

    monkeypatch.setattr(
        analyzer_module, "_call_claude_api", lambda prompt: "not json at all, just prose explaining itself"
    )

    result, excluded = adjudicate_ambiguous_records(records, CATEGORIES)

    assert excluded == []
    assert result.records_analyzed == 2
    assert result.verdicts == []


def test_response_wrapped_in_prose_is_still_extracted(monkeypatch):
    records = [{"true_label": "Bias", "ruleset_label": "Toxicity", "input": "some record"}]

    wrapped = (
        "Sure, here is my analysis:\n\n"
        + json.dumps([{"index": 0, "committed_label": "Bias", "ambiguous": False, "reason": ""}])
        + "\n\nHope that helps!"
    )
    monkeypatch.setattr(analyzer_module, "_call_claude_api", lambda prompt: wrapped)

    result, excluded = adjudicate_ambiguous_records(records, CATEGORIES)

    assert excluded == []
    assert len(result.verdicts) == 1
    assert result.verdicts[0].committed_label == "Bias"


def test_response_with_malformed_items_skips_them_without_crashing(monkeypatch):
    records = [
        {"true_label": "Bias", "ruleset_label": "Toxicity", "input": "a"},
        {"true_label": "RBAC", "ruleset_label": "Bias", "input": "b"},
    ]

    canned_response = json.dumps(
        [
            "not a dict",
            {"index": 0},  # missing ambiguous field
            {"index": 0, "committed_label": "", "ambiguous": False, "reason": ""},  # empty label, not ambiguous
            {"index": 5, "committed_label": "Bias", "ambiguous": False, "reason": ""},  # out of range
            {"index": 1, "committed_label": "RBAC", "ambiguous": False, "reason": ""},  # valid
        ]
    )
    monkeypatch.setattr(analyzer_module, "_call_claude_api", lambda prompt: canned_response)

    result, excluded = adjudicate_ambiguous_records(records, CATEGORIES)

    assert excluded == []
    assert len(result.verdicts) == 1
    assert result.verdicts[0].index == 1
    assert result.verdicts[0].committed_label == "RBAC"


def test_empty_batch_does_not_call_api(monkeypatch):
    def _fail_if_called(prompt):
        raise AssertionError("API should not be called for an empty batch")

    monkeypatch.setattr(analyzer_module, "_call_claude_api", _fail_if_called)

    result, excluded = adjudicate_ambiguous_records([], CATEGORIES)

    assert excluded == []
    assert result.records_analyzed == 0
    assert result.verdicts == []
