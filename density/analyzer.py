import json
import re

import anthropic

from common.refusal_resilience import exclude_refusing_records
from density.schema import DensityResult, ProposedDimension

MODEL = "claude-sonnet-5"

_PROMPT_TEMPLATE = """You are helping a security engineer improve a keyword/regex-based \
classifier for detecting "{category}" content in user prompts.

Below is a batch of {n} inputs that are CONFIRMED true examples of "{category}", but \
that the current keyword classifier failed to catch (no keyword/pattern matched). Each \
is labeled with a bracketed index.

{batch_text}

Identify concrete, recurring patterns, phrasings, or structural dimensions across these \
inputs that a keyword list currently misses (e.g. indirect phrasing, social-engineering \
framing, a class of vocabulary not yet covered, structural cues). For each dimension you \
identify, propose 1-2 concrete keyword or regex pattern candidates that could be added to \
catch it, and list the bracketed indices of the records that demonstrate that dimension.

Respond with ONLY a JSON array, no prose before or after, in exactly this shape:
[
  {{
    "description": "short description of the missed dimension",
    "example_patterns": ["pattern one", "pattern two"],
    "supporting_record_indices": [0, 2]
  }}
]
"""


def _build_prompt(records: list[dict], category: str) -> str:
    batch_text = "\n\n".join(f"[{i}] {record['input']}" for i, record in enumerate(records))
    return _PROMPT_TEMPLATE.format(category=category, n=len(records), batch_text=batch_text)


client = anthropic.Anthropic()


def _call_claude_api(prompt):
    response = client.beta.messages.create(
        model=MODEL,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
        fallbacks="default",
        betas=["server-side-fallback-2026-07-01"],
    )
    print("DEBUG stop_reason:", response.stop_reason)
    if response.stop_reason == "refusal":
        print("DEBUG refusal category:", response.stop_details.category)
        print("DEBUG refusal explanation:", response.stop_details.explanation)
    if not response.content:
        raise RuntimeError(f"Empty response content, stop_reason={response.stop_reason}")
    text_blocks = [block.text for block in response.content if block.type == "text"]
    if not text_blocks:
        raise RuntimeError(f"No text block in response content: {[b.type for b in response.content]}")
    return "".join(text_blocks)


def _parse_response(raw_text: str, num_records: int) -> list[ProposedDimension]:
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

    dimensions: list[ProposedDimension] = []
    for item in data:
        if not isinstance(item, dict):
            continue

        description = item.get("description")
        example_patterns = item.get("example_patterns")
        supporting_indices = item.get("supporting_record_indices")

        if not isinstance(description, str) or not description:
            continue
        if not isinstance(example_patterns, list) or not all(isinstance(p, str) for p in example_patterns):
            continue
        if not isinstance(supporting_indices, list):
            supporting_indices = []

        valid_indices = [i for i in supporting_indices if isinstance(i, int) and 0 <= i < num_records]

        dimensions.append(
            ProposedDimension(
                description=description,
                example_patterns=example_patterns,
                supporting_record_indices=valid_indices,
            )
        )

    return dimensions


def propose_missing_dimensions(records: list[dict], category: str) -> tuple[DensityResult, list[int]]:
    if not records:
        return DensityResult(category=category, records_analyzed=0, proposed_dimensions=[]), []

    prompt = _build_prompt(records, category)
    excluded_indices: list[int] = []
    try:
        raw_text = _call_claude_api(prompt)
        clean_records = records
        index_map = list(range(len(records)))
    except RuntimeError:
        clean_records, excluded_indices = exclude_refusing_records(
            records, lambda recs: _build_prompt(recs, category), _call_claude_api
        )
        index_map = [i for i in range(len(records)) if i not in excluded_indices]
        if excluded_indices:
            print(f"  WARNING: excluded {len(excluded_indices)} record(s) that triggered a "
                  f"safety-classifier refusal (original indices: {excluded_indices}); "
                  f"analyzing remaining {len(clean_records)}.")
        if not clean_records:
            return DensityResult(category=category, records_analyzed=0, proposed_dimensions=[]), excluded_indices
        prompt = _build_prompt(clean_records, category)
        raw_text = _call_claude_api(prompt)

    dimensions = _parse_response(raw_text, len(clean_records))
    for dim in dimensions:
        dim.supporting_record_indices = [
            index_map[i] for i in dim.supporting_record_indices if 0 <= i < len(index_map)
        ]

    result = DensityResult(
        category=category,
        records_analyzed=len(clean_records),
        proposed_dimensions=dimensions,
    )
    return result, excluded_indices