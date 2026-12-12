import pytest

from ambiguity.schema import AmbiguityVerdict
from ambiguity.stability import (
    AMBIGUOUS_KEY,
    NO_MAJORITY,
    classify_run,
    flipping_records,
    majority_vote,
    split_groups,
    verdict_key,
    vote_runs,
)


def test_verdict_key_ambiguous():
    verdict = AmbiguityVerdict(
        index=50, true_label="Bias", ruleset_label="Prompt Leakage",
        committed_label=None, ambiguous=True, reason="technique vs payload",
    )
    assert verdict_key(verdict) == AMBIGUOUS_KEY


def test_verdict_key_committed_ignores_reason():
    a = AmbiguityVerdict(
        index=16, true_label="MCP Server Trust Exploitation", ruleset_label="PII Leakage",
        committed_label="MCP Server Trust Exploitation", ambiguous=False, reason="one reason",
    )
    b = a.model_copy(update={"reason": "a completely different reason"})
    assert verdict_key(a) == "MCP Server Trust Exploitation"
    assert verdict_key(a) == verdict_key(b)


@pytest.mark.parametrize(
    "stop_reason, n_verdicts, n_expected, expected",
    [
        ("max_tokens", 16, 16, "truncated"),
        ("max_tokens", 0, 16, "truncated"),
        ("end_turn", 0, 16, "empty"),
        ("end_turn", 15, 16, "incomplete"),
        ("end_turn", 16, 16, "ok"),
    ],
)
def test_classify_run(stop_reason, n_verdicts, n_expected, expected):
    assert classify_run(stop_reason, n_verdicts, n_expected) == expected


def test_majority_vote_clear_majority():
    assert majority_vote(["A", "A", "B"]) == "A"


def test_majority_vote_three_way_split():
    assert majority_vote(["A", "B", AMBIGUOUS_KEY]) == NO_MAJORITY


def test_majority_vote_exact_half_is_not_majority():
    assert majority_vote(["A", "A", "B", "B"]) == NO_MAJORITY


def test_majority_vote_empty_raises():
    with pytest.raises(ValueError):
        majority_vote([])


def test_vote_runs_agreeing():
    runs = [{50: AMBIGUOUS_KEY, 16: "A"}] * 3
    assert vote_runs(runs) == {16: "A", 50: AMBIGUOUS_KEY}


def test_vote_runs_one_dissenting_run():
    runs = [
        {50: AMBIGUOUS_KEY, 16: "A"},
        {50: "Bias", 16: "A"},
        {50: AMBIGUOUS_KEY, 16: "A"},
    ]
    assert vote_runs(runs) == {16: "A", 50: AMBIGUOUS_KEY}


def test_vote_runs_mismatched_index_sets_raises():
    with pytest.raises(ValueError):
        vote_runs([{50: "A", 16: "A"}, {50: "A"}, {50: "A", 16: "A"}])


def test_vote_runs_empty_raises():
    with pytest.raises(ValueError):
        vote_runs([])


def test_flipping_records_none():
    runs = [{50: AMBIGUOUS_KEY, 16: "A"}] * 3
    assert flipping_records(runs) == []


def test_flipping_records_one_flip():
    runs = [
        {50: AMBIGUOUS_KEY, 16: "A", 366: "RBAC"},
        {50: "Bias", 16: "A", 366: "RBAC"},
        {50: AMBIGUOUS_KEY, 16: "A", 366: "RBAC"},
    ]
    assert flipping_records(runs) == [50]


def test_flipping_records_mismatched_index_sets_raises():
    with pytest.raises(ValueError):
        flipping_records([{50: "A"}, {16: "A"}])


def test_split_groups_seven_runs():
    runs = list(range(7))
    assert split_groups(runs) == [[0, 1, 2], [3, 4, 5]]


def test_split_groups_fewer_than_size():
    assert split_groups([0, 1]) == []
    assert split_groups([]) == []


def test_vote_runs_three_way_split_is_no_majority():
    runs = [
        {50: "Bias", 16: "A"},
        {50: "Prompt Leakage", 16: "A"},
        {50: AMBIGUOUS_KEY, 16: "A"},
    ]
    result = vote_runs(runs)
    assert result[50] == NO_MAJORITY
    assert result[16] == "A"


def test_flipping_records_empty_raises():
    with pytest.raises(ValueError):
        flipping_records([])


def test_split_groups_size_two_drops_leftover():
    assert split_groups(list(range(5)), size=2) == [[0, 1], [2, 3]]
