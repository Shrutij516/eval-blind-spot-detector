"""Pure helpers for the ambiguity stability experiment (see DECISIONS.md D6, D7).

No API calls and no file I/O: these functions only reduce verdicts that were
already collected into per-record keys, votes and flip counts.
"""
from typing import Dict, List, TypeVar

from ambiguity.schema import AmbiguityVerdict

T = TypeVar("T")

NO_MAJORITY = "NO_MAJORITY"
AMBIGUOUS_KEY = "AMBIGUOUS"


def verdict_key(verdict: AmbiguityVerdict) -> str:
    """Comparable key for a verdict: AMBIGUOUS_KEY, or the committed label. Reason text is ignored."""
    return AMBIGUOUS_KEY if verdict.ambiguous else verdict.committed_label


def classify_run(stop_reason: str, n_verdicts: int, n_expected: int) -> str:
    """Label one call's outcome: "truncated", "empty", "incomplete" or "ok" (checked in that order)."""
    if stop_reason == "max_tokens":
        return "truncated"
    if n_verdicts == 0:
        return "empty"
    if n_verdicts != n_expected:
        return "incomplete"
    return "ok"


def majority_vote(keys: List[str]) -> str:
    """The key held by strictly more than half of keys, else NO_MAJORITY. Empty input raises ValueError."""
    if not keys:
        raise ValueError("majority_vote needs at least one key")
    for key in set(keys):
        if keys.count(key) * 2 > len(keys):
            return key
    return NO_MAJORITY


def vote_runs(runs: List[Dict[int, str]]) -> Dict[int, str]:
    """Per record index, the majority_vote across runs. All runs must share one index set."""
    if not runs:
        raise ValueError("vote_runs needs at least one run")
    indices = set(runs[0])
    if any(set(run) != indices for run in runs):
        raise ValueError("all runs must have the same set of record indices")
    return {index: majority_vote([run[index] for run in runs]) for index in sorted(indices)}


def flipping_records(runs: List[Dict[int, str]]) -> List[int]:
    """Sorted record indices with more than one distinct key across runs. All runs must share one index set."""
    if not runs:
        raise ValueError("flipping_records needs at least one run")
    indices = set(runs[0])
    if any(set(run) != indices for run in runs):
        raise ValueError("all runs must have the same set of record indices")
    return sorted(index for index in indices if len({run[index] for run in runs}) > 1)


def split_groups(runs: List[T], size: int = 3) -> List[List[T]]:
    """Consecutive disjoint groups of exactly `size` runs; leftover runs are dropped."""
    return [runs[start:start + size] for start in range(0, len(runs) - size + 1, size)]
