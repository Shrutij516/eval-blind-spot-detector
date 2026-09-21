from typing import Optional

from pydantic import BaseModel


class AmbiguityVerdict(BaseModel):
    index: int
    true_label: str
    ruleset_label: str
    committed_label: Optional[str] = None
    ambiguous: bool
    reason: str = ""


class AmbiguityResult(BaseModel):
    records_analyzed: int
    verdicts: list[AmbiguityVerdict]
    excluded_record_indices: list[int] = []
