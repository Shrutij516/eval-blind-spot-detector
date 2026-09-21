import pytest

from confidence.interval import wilson_interval
from confidence.schema import ConfidenceResult


def test_distyl_blog_example_30_cases_85pct():
    # Distyl's post: ~85% accuracy on 30 cases could plausibly be anywhere from
    # 72% to 98%. 85% of 30 isn't a whole number of successes, so we use the
    # nearest integer (26/30 = 86.7%) and check we land in the same ballpark,
    # not exact digit-for-digit agreement.
    lower, upper = wilson_interval(26, 30)

    assert lower == pytest.approx(0.72, abs=0.05)
    assert upper == pytest.approx(0.98, abs=0.05)

    # The core claim: the interval is wide, so a single point estimate is misleading.
    assert (upper - lower) > 0.15


def test_large_sample_tightens_interval():
    lower_small, upper_small = wilson_interval(26, 30)
    lower_large, upper_large = wilson_interval(850, 1000)

    width_small = upper_small - lower_small
    width_large = upper_large - lower_large

    assert width_large < width_small
    # 1000 trials at 85% should land within a few points either side.
    assert lower_large == pytest.approx(0.85, abs=0.05)
    assert upper_large == pytest.approx(0.85, abs=0.05)
    assert (upper_large - lower_large) < 0.10


def test_small_sample_100pct_still_shows_uncertainty():
    lower, upper = wilson_interval(5, 5)

    assert upper == 1.0
    # Even with a perfect small sample, the lower bound must stay well below 100%.
    assert lower < 0.7
    assert lower > 0.0


def test_confidence_result_caveat_present_for_wide_interval():
    result = ConfidenceResult.from_counts(26, 30)

    assert result.point_estimate == pytest.approx(26 / 30)
    assert result.sample_size == 30
    assert result.caveat != ""
    assert "small sample size" in result.caveat


def test_confidence_result_caveat_empty_for_tight_interval():
    result = ConfidenceResult.from_counts(850, 1000)

    assert result.sample_size == 1000
    assert (result.upper_bound - result.lower_bound) * 100 <= 15.0
    assert result.caveat == ""


def test_confidence_result_perfect_small_sample_has_caveat():
    result = ConfidenceResult.from_counts(5, 5)

    assert result.point_estimate == 1.0
    assert result.upper_bound == 1.0
    assert result.lower_bound < 1.0
    assert result.caveat != ""
