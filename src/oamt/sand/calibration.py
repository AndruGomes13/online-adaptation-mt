"""Calibration of the 3D-RFT sand against Newton MPM sand: the experiment record, the planar RFT replay and the fit.

Each experiment is a foot-sized box carrying `mass` on the sand, released at rest or striking, or pushed along +x
from `push_start`; planar (x, z, pitch). The replay steps once per recorded step (5 ms), like PhysX in the
training tasks, so the fit includes their time-stepping error.
Upstream: robotic_world_model `scripts/sand/{calibration_data,fit_rft}.py` (master, #21).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

from oamt.sand import rft3d

G = rft3d.GRAVITY
SERIES = ("z", "pitch", "vx")
MU_INT = 0.6  # mu_int at which the fitted xi is expressed as rho_c for SandBedCfg
BOUNDS = {"xi": (1.0e4, 1.0e8), "mu_surf": (0.05, 1.5), "v_eps": (1.0e-3, 0.3)}


@dataclass
class MPMSand:
    """The Newton MPM sand the experiments ran on."""

    friction: float
    density: float  # [kg/m^3] bulk
    voxel_size: float  # [m]
    bed_depth: float  # [m]
    dt: float  # [s] physics step


@dataclass
class Experiment:
    name: str
    mass: float  # [kg] the share of the robot the foot carries
    push: float  # [N] along +x from push_start
    push_start: float  # [s]
    v0: float  # [m/s] initial downward speed
    valid: bool  # no sand blow-up, box neither on the bed floor nor out of the bed
    x: list[float]
    z: list[float]  # box bottom above the initial sand surface [m] (negative: sinkage)
    pitch: list[float]
    vx: list[float]


@dataclass
class CalibrationData:
    mpm: MPMSand
    foot_size: tuple[float, float, float]  # [m]
    t: list[float]  # [s] sample times, shared by all experiments
    experiments: list[Experiment]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path: Path) -> CalibrationData:
        raw = json.loads(path.read_text())
        return cls(
            mpm=MPMSand(**raw["mpm"]),
            foot_size=tuple(raw["foot_size"]),
            t=raw["t"],
            experiments=[Experiment(**e) for e in raw["experiments"]],
        )


def _rotate_y(v: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Rotate body-frame vectors [P, 3] by per-experiment pitch (cos, sin each [E, 1]) into [E, P, 3]."""
    return torch.stack(
        (c * v[:, 0] + s * v[:, 2], v[:, 1].expand(len(c), -1), -s * v[:, 0] + c * v[:, 2]), -1
    )


def replay(
    data: CalibrationData, xi: float, mu_surf: float, v_eps: float
) -> dict[str, torch.Tensor]:
    """Simulate every experiment of `data` with 3D-RFT sand; each series is [E, T]."""
    exps = data.experiments
    size, dt = data.foot_size, data.mpm.dt
    grid = rft3d.box_surface_grid(
        (-size[0] / 2, -size[1] / 2, -size[2] / 2), (size[0] / 2, size[1] / 2, size[2] / 2)
    )
    m = torch.tensor([e.mass for e in exps])
    push = torch.tensor([e.push for e in exps])
    push_start = torch.tensor([e.push_start for e in exps])
    v0 = torch.tensor([e.v0 for e in exps])
    inertia = m * (size[0] ** 2 + size[2] ** 2) / 12
    z, pitch, vx, wy = (torch.zeros(len(exps)) for _ in range(4))
    vz = -v0
    out: dict[str, list[torch.Tensor]] = {k: [] for k in SERIES}
    for t in data.t:
        c, s = torch.cos(pitch)[:, None], torch.sin(pitch)[:, None]
        r, normal = _rotate_y(grid.points, c, s), _rotate_y(grid.normals, c, s)
        vel = torch.stack(
            (
                vx[:, None] + wy[:, None] * r[..., 2],
                torch.zeros_like(r[..., 1]),
                vz[:, None] - wy[:, None] * r[..., 0],
            ),
            -1,
        )
        depth = (-(z[:, None] + size[2] / 2 + r[..., 2])).clamp(min=0.0)
        f = rft3d.rft_alpha(normal, vel, xi, mu_surf, v_eps) * (depth * grid.areas)[..., None]
        vx = vx + dt * (f[..., 0].sum(1) + push * (t > push_start + dt / 2)) / m
        vz = vz + dt * f[..., 2].sum(1) / m - dt * G
        wy = wy + dt * (r[..., 2] * f[..., 0] - r[..., 0] * f[..., 2]).sum(1) / inertia
        z, pitch = z + dt * vz, pitch + dt * wy
        floor = z < -data.mpm.bed_depth
        z = torch.where(floor, -data.mpm.bed_depth, z)
        vz = torch.where(floor, vz.clamp(min=0.0), vz)
        for k, v in zip(SERIES, (z, pitch, vx), strict=True):
            out[k].append(v)
    return {k: torch.stack(v, 1) for k, v in out.items()}


def loss(data: CalibrationData, xi: float, mu_surf: float, v_eps: float) -> float:
    """RMS sinkage error per cm plus RMS slide-speed error (after the push starts) per cm/s, over valid experiments."""
    valid = [i for i, e in enumerate(data.experiments) if e.valid]
    if not valid:
        raise ValueError("No valid experiment to fit.")
    sim = replay(data, xi, mu_surf, v_eps)
    ref_z = torch.tensor([e.z for e in data.experiments])
    ref_vx = torch.tensor([e.vx for e in data.experiments])
    t = torch.tensor(data.t)
    dt = data.mpm.dt
    pushed = torch.stack([(t > e.push_start + dt / 2) & (e.push > 0) for e in data.experiments])[
        valid
    ]
    z_err = (sim["z"] - ref_z)[valid].pow(2).mean().sqrt() / 0.01
    vx_err = (
        (sim["vx"] - ref_vx)[valid][pushed].pow(2).mean().sqrt() / 0.01 if pushed.any() else 0.0
    )
    return float(z_err + vx_err)


def fit(data: CalibrationData) -> dict[str, float]:
    """Coarse grid, then Nelder-Mead from its best point, over the log of (xi, mu_surf, v_eps)."""
    xi0 = float(rft3d.xi_coefficient(1150.0, MU_INT))
    grid = product(np.geomspace(xi0 / 2, 10 * xi0, 6), (0.2, 0.4, 0.8), np.geomspace(1e-3, 0.1, 4))
    start = np.log(min(grid, key=lambda p: loss(data, *p)))
    res = minimize(
        lambda p: loss(data, *np.exp(p)),
        start,
        method="Nelder-Mead",
        bounds=np.log(list(BOUNDS.values())),
        options={"xatol": 1e-2, "maxfev": 150},
    )
    best = dict(zip(BOUNDS, np.exp(res.x).tolist(), strict=True))
    return best | {"rho_c": best["xi"] / (G * rft3d.f_mu(MU_INT)), "loss": float(res.fun)}
