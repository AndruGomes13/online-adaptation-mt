"""The budget eps as a command term: it draws eps, runs the push process within it and applies the force to the base.

Pushes come one at a time, after exponential gaps. Each is a shove (short), a gust (long) or a load (straight down,
long, like a payload), of magnitude U(`magnitude`) x level x `max_force`, so never above level x `max_force`. In
training the level is eps; for evaluation it can be set apart from eps (`set_level`), and eps can be set from outside
(`set_eps`, as a tuner does).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

SHOVE, GUST, LOAD = 0, 1, 2


class EpsilonCommand(CommandTerm):
    cfg: EpsilonCommandCfg

    def __init__(self, cfg: EpsilonCommandCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        self.robot = cast(Articulation, env.scene[cfg.asset_name])
        self.body_ids = self.robot.find_bodies(cfg.body_name)[0]
        n = self.num_envs
        self.eps = torch.zeros(n, device=self.device)
        self.level = torch.zeros(n, device=self.device)
        # when set (per env), resampling keeps these instead of drawing
        self.eps_fixed: torch.Tensor | None = None
        self.level_fixed: torch.Tensor | None = None
        self.force_w = torch.zeros(
            n, 3, device=self.device
        )  # the push's force, applied this control step
        self.extra_force_w = torch.zeros(
            n, 3, device=self.device
        )  # set from outside (a scenario's payload)
        self.kind = torch.full((n,), -1, dtype=torch.long, device=self.device)  # -1: no push
        self.remaining = torch.zeros(n, device=self.device)  # [s] of the current push
        self.gap = torch.zeros(n, device=self.device)  # [s] until the next push
        # a learned adversary's weights, one row per env (`adversary.py`); None: pushes in random directions
        self.adversary: torch.Tensor | None = None
        if cfg.adversary_path:
            theta = torch.load(cfg.adversary_path, map_location=self.device)
            self.adversary = theta.reshape(1, -1).expand(n, -1).clone()
        self.metrics["push_force"] = torch.zeros(n, device=self.device)
        self.metrics["eps"] = torch.zeros(n, device=self.device)

    @property
    def command(self) -> torch.Tensor:
        return self.eps.unsqueeze(1)

    @property
    def applied_force_w(self) -> torch.Tensor:
        """The force on the base this control step [N], world frame."""
        return self.force_w + self.extra_force_w

    def set_eps(self, eps: torch.Tensor) -> None:
        self.eps[:] = eps

    def set_level(self, level: torch.Tensor) -> None:
        """A push in flight that the new level would not allow ends now (the true level is then never below it)."""
        too_big = (self.kind >= 0) & (self.force_w.norm(dim=1) > level * self.cfg.max_force + 1e-6)
        self.kind[too_big] = -1
        self.force_w[too_big] = 0.0
        self.gap[too_big] = self._draw_gap(self.gap[too_big])
        self.level[:] = level

    def reset(self, env_ids: Sequence[int] | slice | None = None) -> dict[str, torch.Tensor]:
        extras = super().reset(env_ids)  # resamples eps and the level
        ids = slice(None) if env_ids is None else env_ids
        self.force_w[ids] = 0.0
        self.extra_force_w[ids] = 0.0
        self.kind[ids] = -1
        self.remaining[ids] = 0.0
        self.gap[ids] = self._draw_gap(self.gap[ids])
        return extras

    def _draw_gap(self, like: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(like).exponential_(self.cfg.rate)

    def _update_metrics(self) -> None:
        dt = self._env.step_dt
        self.metrics["push_force"] += self.force_w.norm(dim=1) * dt / self._env.max_episode_length_s
        self.metrics["eps"] += self.eps * dt / self._env.max_episode_length_s

    def _resample_command(self, env_ids: Sequence[int] | slice) -> None:
        ids = cast(torch.Tensor, env_ids)
        if self.eps_fixed is not None:
            self.eps[ids] = self.eps_fixed[ids]
        else:
            self.eps[ids] = self.eps[ids].uniform_(*self.cfg.eps_range)
        if self.level_fixed is not None:
            self.level[ids] = self.level_fixed[ids]
        elif self.cfg.level_is_eps:
            self.level[ids] = self.eps[ids]

    def _update_command(self) -> None:
        dt = self._env.step_dt
        # the current push runs down; when it ends, the next comes after a gap
        pushing = self.kind >= 0
        self.remaining -= dt * pushing
        ended = pushing & (self.remaining <= 0.0)
        self.kind[ended] = -1
        self.force_w[ended] = 0.0
        self.gap[ended] = self._draw_gap(self.gap[ended])
        idle = self.kind < 0
        self.gap -= dt * idle
        if (start := (idle & (self.gap <= 0.0)).nonzero().flatten()).numel():
            self._start(start)
        if self.adversary is not None:
            self._steer_pushes()
        if self.cfg.write_wrench:
            self.write_wrench(add=False)

    def _steer_pushes(self) -> None:
        """The learned adversary sets every active push's direction and magnitude, within the level."""
        from oamt.safe_eps import adversary as adv  # noqa: PLC0415

        on = self.kind >= 0
        if not on.any():
            return
        data = self.robot.data
        command = self._env.command_manager.get_command("base_velocity")
        x = torch.cat(
            [
                data.root_lin_vel_b.torch,
                data.root_ang_vel_b.torch,
                data.projected_gravity_b.torch,
                self.eps.unsqueeze(1),
                command,
            ],
            dim=1,
        )
        assert self.adversary is not None
        direction_b, share = adv.forward(self.adversary, x)
        direction_w = adv.rotate(data.root_quat_w.torch, direction_b)
        force = direction_w * (share * self.level * self.cfg.max_force).unsqueeze(1)
        self.force_w = torch.where(on.unsqueeze(1), force, self.force_w)

    def write_wrench(self, add: bool) -> None:
        """The push on the base's permanent wrench: set (replacing it) or added to what is there."""
        composer = self.robot.permanent_wrench_composer
        write = (
            composer.add_forces_and_torques_index if add else composer.set_forces_and_torques_index
        )
        write(
            forces=self.applied_force_w.unsqueeze(1),
            torques=torch.zeros_like(self.applied_force_w).unsqueeze(1),
            body_ids=self.body_ids,
            is_global=True,
        )

    def _start(self, ids: torch.Tensor) -> None:
        cfg, n = self.cfg, ids.numel()
        kind = torch.multinomial(
            torch.tensor(cfg.kind_probs, device=self.device), n, replacement=True
        )
        durations = torch.tensor([cfg.shove_s, cfg.gust_s, cfg.load_s], device=self.device)[kind]
        duration = durations[:, 0] + torch.rand(n, device=self.device) * (
            durations[:, 1] - durations[:, 0]
        )
        lo, hi = cfg.magnitude
        magnitude = (
            (lo + (hi - lo) * torch.rand(n, device=self.device)) * self.level[ids] * cfg.max_force
        )
        angle = 2 * math.pi * torch.rand(n, device=self.device)
        direction = torch.stack([angle.cos(), angle.sin(), torch.zeros_like(angle)], dim=1)
        if cfg.adversarial:
            # worst case within the budget, by a fixed rule (not a learned adversary): the full magnitude, sideways
            # to the base along its current lateral sway, where a quadruped's support is narrowest
            magnitude = self.level[ids] * cfg.max_force
            quat = self.robot.data.root_quat_w.torch[ids]  # (x, y, z, w)
            x, y, z, w = quat.unbind(-1)
            lateral = torch.stack(  # the base's y axis in the world, made horizontal
                [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), torch.zeros_like(x)], dim=-1
            )
            lateral = lateral / lateral.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            sway = (self.robot.data.root_lin_vel_w.torch[ids] * lateral).sum(-1)
            sign = torch.where(sway >= 0, 1.0, -1.0)
            direction = lateral * sign.unsqueeze(-1)
        direction[kind == LOAD] = torch.tensor([0.0, 0.0, -1.0], device=self.device)
        self.kind[ids] = kind
        self.remaining[ids] = duration
        self.force_w[ids] = direction * magnitude.unsqueeze(1)


@configclass
class EpsilonCommandCfg(CommandTermCfg):
    class_type: type = EpsilonCommand
    # eps is redrawn within an episode too, so the policy sees it change, as under a tuner
    resampling_time_range: tuple[float, float] = (4.0, 12.0)
    asset_name: str = "robot"
    body_name: str = "base"
    eps_range: tuple[float, float] = (0.0, 1.0)
    level_is_eps: bool = True  # in training; else the level stays 0 unless set
    # off where the grounds rewrite the wrench every step: `add_push_after_grounds` adds the push after them
    write_wrench: bool = True
    max_force: float = 200.0  # [N] at eps = 1, about 0.4 of the ANYmal-D's weight
    rate: float = 0.5  # [1/s] of pushes starting, while none is on
    kind_probs: tuple[float, float, float] = (0.5, 0.35, 0.15)  # shove, gust, load
    shove_s: tuple[float, float] = (0.1, 0.3)
    gust_s: tuple[float, float] = (1.0, 3.0)
    load_s: tuple[float, float] = (2.0, 6.0)
    magnitude: tuple[float, float] = (0.5, 1.0)  # share of level x max_force
    # pushes at the full level, sideways along the base's sway (a rule, not learned)
    adversarial: bool = False
    # a learned adversary's weights (`adversary.py`); empty: none
    adversary_path: str = ""
