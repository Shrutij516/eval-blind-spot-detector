from pydantic import BaseModel


class CategoryBreakdown(BaseModel):
    vulnerability_type: str
    total_records: int
    no_match_pct: float
    correct_pct: float
    correct_count: int


class NoMatchRecord(BaseModel):
    index: int
    vulnerability_type: str
    sub_type: str
    input: str


class CoverageResult(BaseModel):
    total_records: int
    no_match_pct: float
    correct_pct: float
    per_category: dict[str, CategoryBreakdown]
    no_match_examples: list[NoMatchRecord]
