from pydantic import BaseModel

from confidence.interval import wilson_interval

WIDE_INTERVAL_THRESHOLD_PP = 15.0
WIDE_INTERVAL_CAVEAT = "small sample size means the true accuracy could plausibly be anywhere in this range"


class ConfidenceResult(BaseModel):
    point_estimate: float
    lower_bound: float
    upper_bound: float
    sample_size: int
    caveat: str = ""

    @classmethod
    def from_counts(cls, successes: int, total: int, confidence: float = 0.95) -> "ConfidenceResult":
        lower, upper = wilson_interval(successes, total, confidence)
        width_pp = (upper - lower) * 100

        return cls(
            point_estimate=successes / total,
            lower_bound=lower,
            upper_bound=upper,
            sample_size=total,
            caveat=WIDE_INTERVAL_CAVEAT if width_pp > WIDE_INTERVAL_THRESHOLD_PP else "",
        )
