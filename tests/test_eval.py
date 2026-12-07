"""`oamt-eval`'s means of the episode log over finished episodes."""

import math

import pytest
import torch

from oamt.cli.eval import EpisodeMeans


def test_episode_means_weight_by_episodes_and_skip_nans_non_scalars_and_all_env_entries() -> None:
    means = EpisodeMeans()
    means.add(
        {
            "Episode_Reward/track": torch.tensor(1.0),
            "Metrics/fell": 1.0,
            "Metrics/speed_err": math.nan,  # undefined for every reset of this step
            "Crossing/fell": 1.0,  # from the crossing records instead
            "Episode_Termination/time_out": torch.tensor(0.5),
            "Curriculum/terrain_levels": 3.0,
            "Metrics/per_env": torch.ones(4),
        },
        num_episodes=1,
    )
    means.add({"Episode_Reward/track": 4.0, "Metrics/fell": 0.0, "Metrics/speed_err": 0.2}, 3)
    assert means.means() == pytest.approx(
        {"Episode_Reward/track": 13 / 4, "Metrics/fell": 1 / 4, "Metrics/speed_err": 0.2}
    )
