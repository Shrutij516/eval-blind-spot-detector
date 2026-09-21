from pydantic import BaseModel


class ProposedDimension(BaseModel):
    description: str
    example_patterns: list[str]
    supporting_record_indices: list[int]


class DensityResult(BaseModel):
    category: str
    records_analyzed: int
    proposed_dimensions: list[ProposedDimension]
