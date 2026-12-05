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
            "Crossing/fell": 1.0,
            "Crossing/speed_err": math.nan,  # undefined for every crossing of this step
            "Episode_Termination/time_out": torch.tensor(0.5),
            "Curriculum/terrain_levels": 3.0,
            "Metrics/per_env": torch.ones(4),
        },
        num_episodes=1,
    )
    means.add({"Episode_Reward/track": 4.0, "Crossing/fell": 0.0, "Crossing/speed_err": 0.2}, 3)
    assert means.means() == pytest.approx(
        {"Episode_Reward/track": 13 / 4, "Crossing/fell": 1 / 4, "Crossing/speed_err": 0.2}
    )
