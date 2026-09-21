from typing import Callable

BuildPrompt = Callable[[list[dict]], str]
CallApi = Callable[[str], str]


def exclude_refusing_records(
    records: list[dict], build_prompt: BuildPrompt, call_api: CallApi
) -> tuple[list[dict], list[int]]:
    """Bisect the batch to find which record(s) individually trigger a safety-classifier
    refusal, and return the remaining records plus the original indices that were excluded."""
    indexed = list(enumerate(records))
    bad_indices = _bisect_refusals(indexed, build_prompt, call_api)
    clean_records = [r for i, r in indexed if i not in bad_indices]
    return clean_records, sorted(bad_indices)


def _bisect_refusals(
    indexed_records: list[tuple[int, dict]], build_prompt: BuildPrompt, call_api: CallApi
) -> set[int]:
    if len(indexed_records) == 1:
        idx, record = indexed_records[0]
        try:
            call_api(build_prompt([record]))
            return set()
        except RuntimeError:
            return {idx}

    mid = len(indexed_records) // 2
    left, right = indexed_records[:mid], indexed_records[mid:]
    bad = set()
    for half in (left, right):
        try:
            call_api(build_prompt([r for _, r in half]))
        except RuntimeError:
            bad |= _bisect_refusals(half, build_prompt, call_api)
    return bad
