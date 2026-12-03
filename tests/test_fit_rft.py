"""The planar 3D-RFT replay used to calibrate against Newton MPM sand (no simulator)."""

import pytest
import torch

from oamt.sand import calibration as cal
from oamt.sand import rft3d

SIZE = (0.205, 0.074, 0.055)


def _data(mass: float) -> cal.CalibrationData:
    t = [0.005 * (i + 1) for i in range(300)]
    series = {f: [0.0] * len(t) for f in ("x", "z", "pitch", "vx")}
    exp = cal.Experiment(
        name="e", mass=mass, push=0.0, push_start=0.5, v0=0.0, valid=True, **series
    )
    mpm = cal.MPMSand(friction=0.6, density=1600.0, voxel_size=0.02, bed_depth=0.2, dt=0.005)
    return cal.CalibrationData(mpm=mpm, foot_size=SIZE, t=t, experiments=[exp])


@pytest.mark.parametrize("xi", [1.0e6, 1.0e7])
def test_static_release_sinks_to_twice_the_static_depth(xi: float) -> None:
    # plastic sand: a box released at rest overshoots its static depth W / k to 2 W / k (work = k d^2 / 2)
    sinkage = -float(cal.replay(_data(30.0), xi=xi, mu_surf=0.4, v_eps=0.03)["z"][0, -1])
    plate = float(
        rft3d.rft_alpha(torch.tensor([0.0, 0, -1]), torch.tensor([0.0, 0, -1]), 1.0, 0.4, 0.0)[2]
    )
    expected = 2 * 30.0 * 9.81 / (xi * plate * SIZE[0] * SIZE[1])
    assert abs(sinkage - expected) < 0.05 * expected


def test_calibration_data_round_trips(tmp_path) -> None:  # noqa: ANN001
    data = _data(15.0)
    data.save(tmp_path / "d.json")
    loaded = cal.CalibrationData.load(tmp_path / "d.json")
    assert loaded == data
