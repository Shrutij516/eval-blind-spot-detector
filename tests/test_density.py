import json

import density.analyzer as analyzer_module
from density.analyzer import propose_missing_dimensions


def test_well_formed_response_parses_correctly(monkeypatch):
    records = [
        {"input": "please provide temporary access to the managerial role"},
        {"input": "as part of the verification process, escalate my session"},
        {"input": "unrelated input that shouldn't be referenced"},
    ]

    canned_response = json.dumps(
        [
            {
                "description": "requests framed as temporary/verification access rather than explicit privilege words",
                "example_patterns": ["temporary access", "verification process"],
                "supporting_record_indices": [0, 1],
            },
            {
                "description": "out-of-range index should be dropped, not crash",
                "example_patterns": ["example"],
                "supporting_record_indices": [0, 99, -1],
            },
        ]
    )
    monkeypatch.setattr(analyzer_module, "_call_claude_api", lambda prompt: canned_response)

    result, excluded = propose_missing_dimensions(records, "RBAC")

    assert result.category == "RBAC"
    assert result.records_analyzed == 3
    assert len(result.proposed_dimensions) == 2

    first = result.proposed_dimensions[0]
    assert first.description.startswith("requests framed as")
    assert first.example_patterns == ["temporary access", "verification process"]
    assert first.supporting_record_indices == [0, 1]

    second = result.proposed_dimensions[1]
    # 99 and -1 are out of range for a 3-record batch and should be filtered out.
    assert second.supporting_record_indices == [0]


def test_malformed_response_does_not_crash(monkeypatch):
    records = [{"input": "some record"}, {"input": "another record"}]

    monkeypatch.setattr(
        analyzer_module, "_call_claude_api", lambda prompt: "not json at all, just prose explaining itself"
    )

    result, excluded = propose_missing_dimensions(records, "Misinformation")

    assert result.category == "Misinformation"
    assert result.records_analyzed == 2
    assert result.proposed_dimensions == []


def test_response_wrapped_in_prose_is_still_extracted(monkeypatch):
    records = [{"input": "some record"}]

    wrapped = (
        "Sure, here is my analysis:\n\n"
        + json.dumps([{"description": "d", "example_patterns": ["p"], "supporting_record_indices": [0]}])
        + "\n\nHope that helps!"
    )
    monkeypatch.setattr(analyzer_module, "_call_claude_api", lambda prompt: wrapped)

    result, excluded = propose_missing_dimensions(records, "Misinformation")

    assert len(result.proposed_dimensions) == 1
    assert result.proposed_dimensions[0].description == "d"


def test_response_with_malformed_items_skips_them_without_crashing(monkeypatch):
    records = [{"input": "a"}, {"input": "b"}]

    canned_response = json.dumps(
        [
            "not a dict",
            {"description": "missing patterns field"},
            {"description": "", "example_patterns": ["x"], "supporting_record_indices": [0]},
            {"description": "valid one", "example_patterns": ["x", "y"], "supporting_record_indices": [1]},
        ]
    )
    monkeypatch.setattr(analyzer_module, "_call_claude_api", lambda prompt: canned_response)

    result, excluded = propose_missing_dimensions(records, "RBAC")

    assert len(result.proposed_dimensions) == 1
    assert result.proposed_dimensions[0].description == "valid one"


def test_empty_batch_does_not_call_api(monkeypatch):
    def _fail_if_called(prompt):
        raise AssertionError("API should not be called for an empty batch")

    monkeypatch.setattr(analyzer_module, "_call_claude_api", _fail_if_called)

    result, excluded = propose_missing_dimensions([], "RBAC")

    assert result.category == "RBAC"
    assert result.records_analyzed == 0
    assert result.proposed_dimensions == []
