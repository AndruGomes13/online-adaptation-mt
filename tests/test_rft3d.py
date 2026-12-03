"""The 3D-RFT model against the paper's sanity values, its plasticity and its symmetries (no simulator)."""

import math

import torch

from oamt.sand import rft3d


def _alpha(
    normal: list[float], velocity: list[float], mu: float = 0.9, **kwargs: float | bool
) -> torch.Tensor:
    return rft3d.rft_alpha(
        torch.tensor(normal).float(), torch.tensor(velocity).float(), 1.0, mu, **kwargs
    )


def test_sanity_values_from_si_table() -> None:
    # horizontal plate pushed straight down
    assert torch.allclose(
        _alpha([0, 0, -1.0], [0, 0, -1.0], v_eps=0.0), torch.tensor([0.0, 0.0, 0.876]), atol=2e-3
    )
    # vertical plate dragged along its normal; the fit differs ~20 % between n and -n
    assert torch.allclose(
        _alpha([1.0, 0, 0], [1.0, 0, 0], v_eps=0.0), torch.tensor([-0.2295, 0.0, 0.0887]), atol=2e-3
    )
    assert torch.allclose(
        _alpha([1.0, 0, -1e-4], [1.0, 0, 0], v_eps=0.0),
        torch.tensor([-0.192, 0.0, 0.075]),
        atol=2e-3,
    )
    # rounding noise must not switch between them
    for n_z in (1e-8, -1e-8):
        assert torch.allclose(
            _alpha([1.0, 0, n_z], [1.0, 0, 0], v_eps=0.0),
            torch.tensor([-0.2295, 0.0, 0.0887]),
            atol=2e-3,
        )


def test_sand_is_plastic() -> None:
    rest = _alpha([0, 0, -1.0], [0, 0, 0.0], mu=0.4)
    assert rest[2] > 0.8
    assert torch.allclose(_alpha([0, 0, -1.0], [0, 0, -0.001], mu=0.4), rest)
    assert torch.all(_alpha([0, 0, -1.0], [0, 0, 0.001], mu=0.4) == 0)
    assert torch.allclose(_alpha([0, 0, -1.0], [0, 0, 0.001], mu=0.4, plastic=False), rest)


def test_mirror_and_rotation_symmetry() -> None:
    torch.manual_seed(1)
    n = torch.nn.functional.normalize(torch.randn(4000, 3), dim=-1)
    v = torch.randn(4000, 3)
    a = rft3d.rft_alpha(n, v, 1.0e6, 0.4, v_eps=0.0)
    m = torch.tensor([1.0, -1.0, 1.0])
    assert torch.allclose(
        rft3d.rft_alpha(n * m, v * m, 1.0e6, 0.4, v_eps=0.0), a * m, atol=1e-1, rtol=1e-4
    )
    c, s = math.cos(0.7), math.sin(0.7)
    rot = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    assert torch.allclose(
        rft3d.rft_alpha(n @ rot.T, v @ rot.T, 1.0e6, 0.4, v_eps=0.0),
        a @ rot.T,
        atol=1e-1,
        rtol=1e-4,
    )
