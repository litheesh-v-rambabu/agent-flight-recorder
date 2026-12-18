"""Small, dependency-light statistics for comparing agent versions."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from scipy.stats import binom, chi2, norm


@dataclass
class Interval:
    rate: float
    low: float
    high: float
    k: int
    n: int

    def to_dict(self) -> dict:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(self).items()}


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> Interval:
    """Wilson score interval for a binomial proportion. Well behaved near 0 and 1 and for small n."""
    if n == 0:
        return Interval(0.0, 0.0, 1.0, 0, 0)
    z = norm.ppf(1 - (1 - confidence) / 2)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return Interval(p, max(0.0, centre - half), min(1.0, centre + half), k, n)


@dataclass
class McNemarResult:
    b: int  # baseline pass, candidate fail  (regressions)
    c: int  # baseline fail, candidate pass  (fixes)
    statistic: float
    p_value: float
    method: str

    def to_dict(self) -> dict:
        return {k: round(v, 6) if isinstance(v, float) else v for k, v in asdict(self).items()}


def mcnemar(b: int, c: int, exact_below: int = 25) -> McNemarResult:
    """McNemar's test on the discordant pairs of a paired comparison.

    Uses the exact binomial test when there are few discordant pairs, otherwise the
    chi-square approximation with Edwards' continuity correction.
    """
    n = b + c
    if n == 0:
        return McNemarResult(b, c, 0.0, 1.0, "none")
    if n < exact_below:
        p = min(1.0, 2 * binom.cdf(min(b, c), n, 0.5))
        return McNemarResult(b, c, float(min(b, c)), float(p), "exact-binomial")
    stat = (abs(b - c) - 1) ** 2 / n
    return McNemarResult(b, c, float(stat), float(chi2.sf(stat, 1)), "chi2-cc")


def paired_diff_interval(n11: int, n10: int, n01: int, n00: int, confidence: float = 0.95) -> tuple[float, float, float]:
    """Newcombe's (1998, method 10) score interval for the difference of paired proportions.

    Returns (diff, low, high) for p_candidate - p_baseline, where n10 = baseline pass & candidate
    fail and n01 = baseline fail & candidate pass.
    """
    n = n11 + n10 + n01 + n00
    if n == 0:
        return 0.0, -1.0, 1.0
    p1 = (n11 + n10) / n  # baseline pass rate
    p2 = (n11 + n01) / n  # candidate pass rate
    l1, u1 = wilson_interval(n11 + n10, n, confidence).low, wilson_interval(n11 + n10, n, confidence).high
    l2, u2 = wilson_interval(n11 + n01, n, confidence).low, wilson_interval(n11 + n01, n, confidence).high
    diff = p2 - p1
    # correlation correction (phi), as in Newcombe's method 10
    a, b, c, d = n11, n10, n01, n00
    denom = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if denom == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        if num > n / 2:
            num -= n / 2
        elif num < 0:
            num = num
        else:
            num = 0.0
        phi = num / denom
    dl = math.sqrt(max(0.0, (p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2))
    du = math.sqrt(max(0.0, (u2 - p2) ** 2 - 2 * phi * (u2 - p2) * (p1 - l1) + (p1 - l1) ** 2))
    return diff, max(-1.0, diff - dl), min(1.0, diff + du)
