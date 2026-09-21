from scipy.stats import norm


def wilson_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion.

    Reference: Wilson, E. B. (1927). "Probable Inference, the Law of Succession,
    and Statistical Inference". Journal of the American Statistical Association.

    Formula, with p_hat = successes/total, n = total, and z = the two-sided
    critical value for the requested confidence level:

        center = (p_hat + z^2 / (2n)) / (1 + z^2 / n)
        margin = (z / (1 + z^2 / n)) * sqrt(p_hat*(1 - p_hat)/n + z^2/(4*n^2))
        interval = (center - margin, center + margin)

    Unlike the naive normal approximation (p_hat +/- z*sqrt(p_hat*(1-p_hat)/n)),
    this does not produce out-of-[0, 1] bounds or collapse to a zero-width
    interval at p_hat = 0 or 1, which makes it the appropriate choice for small
    samples or proportions near the extremes.
    """
    if total <= 0:
        raise ValueError("total must be positive")
    if not (0 <= successes <= total):
        raise ValueError("successes must be between 0 and total")
    if not (0 < confidence < 1):
        raise ValueError("confidence must be between 0 and 1")

    n = total
    p_hat = successes / n
    z = norm.ppf(1 - (1 - confidence) / 2)
    z2 = z * z

    denominator = 1 + z2 / n
    center = (p_hat + z2 / (2 * n)) / denominator
    margin = (z / denominator) * ((p_hat * (1 - p_hat) / n + z2 / (4 * n * n)) ** 0.5)

    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)

    return lower, upper
