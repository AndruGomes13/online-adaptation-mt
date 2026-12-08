"""Bootstrap intervals for summaries of episode records (an env's `episode_log`)."""

import math
import random
from collections import defaultdict
from collections.abc import Callable

import numpy as np

Records = list[dict[str, object]]


def bootstrap_interval(
    summary: Callable[[Records], dict[str, float]],
    groups: list[Records],
    *,
    level: float = 0.95,
    resamples: int = 1000,
    seed: int = 0,
) -> dict[str, tuple[float, float]]:
    """Percentile interval of each entry of `summary`, resampling the groups, then each drawn group's records.

    The groups are a method's training seeds. With one group this is the bootstrap over episodes; with several, the
    spread between seeds widens it. Resamples where an entry is NaN or missing (no record it is defined on) do not
    count toward its interval.
    """
    rng = random.Random(seed)
    samples: defaultdict[str, list[float]] = defaultdict(list)
    for _ in range(resamples):
        drawn = rng.choices(groups, k=len(groups))
        for key, value in summary([r for g in drawn for r in rng.choices(g, k=len(g))]).items():
            if not math.isnan(value):
                samples[key].append(value)
    tail = (1.0 - level) / 2.0
    intervals = {}
    for key, values in sorted(samples.items()):
        lo, hi = np.quantile(values, [tail, 1.0 - tail]).tolist()
        intervals[key] = (lo, hi)
    return intervals
