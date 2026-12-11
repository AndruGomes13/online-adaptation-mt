"""Bootstrap intervals for summaries of episode records (an env's `episode_log`)."""

import math
import random
from collections import defaultdict
from collections.abc import Callable

import numpy as np

Records = list[dict[str, object]]


def bootstrap_interval(
    summary: Callable[[Records], dict[str, float]], groups: list[Records]
) -> dict[str, tuple[float, float]]:
    """95% percentile interval of each entry of `summary`, resampling the groups, then each drawn group's records.

    The groups are a method's training seeds. Resamples where an entry is NaN or missing do not count toward its
    interval, so a mean over a rare subset (the few robots that stayed up) gets a too-narrow one.
    """
    rng = random.Random(0)
    samples: defaultdict[str, list[float]] = defaultdict(list)
    for _ in range(1000):
        drawn = rng.choices(groups, k=len(groups))
        for key, value in summary([r for g in drawn for r in rng.choices(g, k=len(g))]).items():
            if not math.isnan(value):
                samples[key].append(value)
    return {k: tuple(np.quantile(v, [0.025, 0.975]).tolist()) for k, v in samples.items()}
