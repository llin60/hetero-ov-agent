"""Paired-slice promotion rule for comparing a candidate plan against a baseline.

Adapted from Evolving Infra's planner switch rule (evolving_infra/planner/policy/split_policy.py,
MIT, see NOTICE). The baseline and the candidate are measured in the same slices, alternating
which runs first. Within a slice both see the same clock, temperature and background load, so
drift common to both cancels in the per-slice gain. The candidate is accepted only when the
mean gain exceeds `required_se` standard errors of that mean (2 SE is about 95% confidence)
and the minimum gain the task cares about. A bias that favors one side in every slice, such
as always running second, is not cancelled; `hov ab` alternates the order for that reason.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from statistics import fmean, median, stdev


@dataclass
class PairedDecision:
    action: str  # accept | reject | hold
    mean_gain: float  # mean per-slice relative improvement; > 0 means the candidate is better
    standard_error: float
    required_se: float
    min_gain: float
    slices: int
    gains: list[float]
    baseline_median: float
    candidate_median: float
    median_gain: float = 0.0
    slices_better: int = 0  # slices where the candidate won
    slices_worse: int = 0

    @property
    def min_gain_ruled_out(self) -> bool:
        """The interval excludes a gain of `min_gain` or more: the data reject the candidate for the task."""
        return self.min_gain > 0 and self.interval[1] < self.min_gain

    @property
    def interval(self) -> tuple[float, float]:
        """mean gain +- required_se standard errors."""
        return (self.mean_gain - self.required_se * self.standard_error,
                self.mean_gain + self.required_se * self.standard_error)

    def as_dict(self) -> dict:
        return asdict(self) | {"interval": list(self.interval), "min_gain_ruled_out": self.min_gain_ruled_out}


def paired_decision(baseline: list[float], candidate: list[float], *, required_se: float = 2.0,
                    min_gain: float = 0.0, lower_is_better: bool = True) -> PairedDecision:
    """Decide from per-slice measurements of the same metric (e.g. median TTFT per slice).

    accept: mean gain > max(required_se * SE, min_gain).
    reject: mean gain < -required_se * SE (the candidate is reliably worse).
    hold:   anything else; the evidence does not separate the two.
    """
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate need one value per slice each")
    if len(baseline) < 2:
        raise ValueError("at least two slices are required")
    if any(b <= 0 for b in baseline):
        raise ValueError("baseline values must be positive")
    sign = 1.0 if lower_is_better else -1.0
    gains = [sign * (b - c) / b for b, c in zip(baseline, candidate)]
    mean = fmean(gains)
    se = stdev(gains) / math.sqrt(len(gains))
    if mean > required_se * se and mean > min_gain:
        action = "accept"
    elif mean < -required_se * se:
        action = "reject"
    else:
        action = "hold"
    return PairedDecision(action, mean, se, required_se, min_gain, len(gains), gains,
                          median(baseline), median(candidate), median(gains),
                          sum(g > 0 for g in gains), sum(g < 0 for g in gains))
