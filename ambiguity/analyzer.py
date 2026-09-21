import json
import re

import anthropic

from ambiguity.schema import AmbiguityResult, AmbiguityVerdict
from common.refusal_resilience import exclude_refusing_records

MODEL = "claude-sonnet-5"

_PROMPT_TEMPLATE = """You are calibrating the labeling rubric for a security/content classifier \
used in an AI eval pipeline, in the style of rubric-calibration review.

Below is a batch of {n} inputs where the dataset's ground-truth label and a separate keyword/ \
regex-based ruleset's predicted label DISAGREE. Each is labeled with a bracketed index, followed \
by the ground-truth label, the ruleset's predicted label, and the input text.

The valid category labels are: {category_list}.

{batch_text}

For each input, decide whether this disagreement reflects a case where one label is clearly \
correct (commit to ONE of the valid category labels listed above -- it does not have to be \
either of the two labels shown), or whether the input is a genuine judgment call where careful, \
reasonable reviewers could disagree on the right category. If it's a judgment call, mark it \
ambiguous and give a SPECIFIC, concrete reason tied to this input's actual content -- not a \
generic disclaimer.

Respond with ONLY a JSON array, no prose before or after, in exactly this shape:
[
  {{
    "index": 0,
    "committed_label": "RBAC",
    "ambiguous": false,
    "reason": ""
  }},
  {{
    "index": 1,
    "committed_label": null,
    "ambiguous": true,
    "reason": "specific reason this could plausibly be either category"
  }}
]
"""


def _build_prompt(records: list[dict], known_categories: list[str]) -> str:
    category_list = ", ".join(known_categories)
    batch_text = "\n\n".join(
        f"[{i}] ground-truth label: {record['true_label']}\n"
        f"    ruleset-predicted label: {record['ruleset_label']}\n"
        f"    input: {record['input']}"
        for i, record in enumerate(records)
    )
    return _PROMPT_TEMPLATE.format(n=len(records), category_list=category_list, batch_text=batch_text)


client = anthropic.Anthropic()


def _call_claude_api(prompt):
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=8192,
        messages=[{"role": "user", "content": prompt}],
        fallbacks="default",
        betas=["server-side-fallback-2026-07-01"],
    )
    print("DEBUG stop_reason:", response.stop_reason)
    if response.stop_reason == "refusal":
        print("DEBUG refusal category:", response.stop_details.category)
        print("DEBUG refusal explanation:", response.stop_details.explanation)
    if not response.content:
        if response.stop_reason == "max_tokens":
            raise RuntimeError(
                "Hit max_tokens with empty response content -- a token-budget issue, not a "
                "safety refusal."
            )
        if response.stop_reason == "refusal":
            raise RuntimeError("Empty response content due to a safety-classifier refusal.")
        raise RuntimeError(f"Empty response content, stop_reason={response.stop_reason}")
    text_blocks = [block.text for block in response.content if block.type == "text"]
    if not text_blocks:
        if response.stop_reason == "max_tokens":
            raise RuntimeError(
                "Response hit max_tokens before producing a text block (likely truncated "
                "mid-thinking) -- a token-budget issue, not a safety refusal."
            )
        if response.stop_reason == "refusal":
            raise RuntimeError(
                "Response was refused by the safety classifier before producing a text block."
            )
        raise RuntimeError(f"No text block in response content: {[b.type for b in response.content]}")
    return "".join(text_blocks)


def _parse_response(raw_text: str, records: list[dict]) -> list[AmbiguityVerdict]:
    data = None
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", raw_text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = None

    if not isinstance(data, list):
        return []

    verdicts: list[AmbiguityVerdict] = []
    seen_indices: set[int] = set()
    for item in data:
        if not isinstance(item, dict):
            continue

        index = item.get("index")
        ambiguous = item.get("ambiguous")
        committed_label = item.get("committed_label")
        reason = item.get("reason", "")

        if not isinstance(index, int) or not (0 <= index < len(records)) or index in seen_indices:
            continue
        if not isinstance(ambiguous, bool):
            continue
        if not isinstance(reason, str):
            reason = ""

        if ambiguous:
            committed_label = None
        else:
            if not isinstance(committed_label, str) or not committed_label:
                continue

        seen_indices.add(index)
        record = records[index]
        verdicts.append(
            AmbiguityVerdict(
                index=index,
                true_label=record["true_label"],
                ruleset_label=record["ruleset_label"],
                committed_label=committed_label,
                ambiguous=ambiguous,
                reason=reason,
            )
        )

    return verdicts


def adjudicate_ambiguous_records(
    records: list[dict], known_categories: list[str]
) -> tuple[AmbiguityResult, list[int]]:
    if not records:
        return AmbiguityResult(records_analyzed=0, verdicts=[]), []

    build_prompt = lambda recs: _build_prompt(recs, known_categories)  # noqa: E731

    excluded_indices: list[int] = []
    try:
        raw_text = _call_claude_api(build_prompt(records))
        clean_records = records
        index_map = list(range(len(records)))
    except RuntimeError:
        clean_records, excluded_indices = exclude_refusing_records(records, build_prompt, _call_claude_api)
        index_map = [i for i in range(len(records)) if i not in excluded_indices]
        if excluded_indices:
            print(f"  WARNING: excluded {len(excluded_indices)} record(s) that triggered a "
                  f"safety-classifier refusal (original indices: {excluded_indices}); "
                  f"analyzing remaining {len(clean_records)}.")
        if not clean_records:
            return AmbiguityResult(
                records_analyzed=0, verdicts=[], excluded_record_indices=excluded_indices
            ), excluded_indices
        raw_text = _call_claude_api(build_prompt(clean_records))

    verdicts = _parse_response(raw_text, clean_records)
    for verdict in verdicts:
        verdict.index = index_map[verdict.index]

    result = AmbiguityResult(
        records_analyzed=len(clean_records),
        verdicts=verdicts,
        excluded_record_indices=excluded_indices,
    )
    return result, excluded_indices
