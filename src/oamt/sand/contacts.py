"""MDP terms for tasks with 3D-RFT sand (`oamt.sand.rft_action`): contacts that count the sand, and sand factors.

The sand's wrench is external, so the contact sensor reads a foot carried by the sand as in the air. Here a body is
in contact when the sensor or the sand pushes it harder than the threshold. The contact rewards are Isaac Lab's on
that state, each with its own air and contact timers like the sensor's; `use_sand_contacts` swaps them into a task.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab_tasks.core.velocity import mdp

from oamt.sand.rft_action import sand_term

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

CONTACT_THRESHOLD = 1.0  # [N], as the velocity task's contact terms


class SandContacts(ManagerTermBase):
    """A reward term on the contact state of its `sensor_cfg` bodies, which must all be sand bodies."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        sensor_cfg = cast(SceneEntityCfg, cfg.params["sensor_cfg"])
        self.sensor = cast(ContactSensor, env.scene.sensors[sensor_cfg.name])
        self.term = sand_term(env)
        ids = sensor_cfg.body_ids
        ids = (
            list(range(self.sensor.num_sensors))
            if isinstance(ids, slice)
            else torch.as_tensor(ids).tolist()
        )
        self.sensor_ids = torch.tensor(ids, device=env.device)
        names = cast(list[str], self.sensor.body_names)
        robot = cast(Articulation, env.scene[self.term.cfg.asset_name])
        asset_ids, _ = robot.find_bodies([names[i] for i in ids], preserve_order=True)
        sand_index = {b: k for k, b in enumerate(self.term.body_ids.tolist())}
        if any(b not in sand_index for b in asset_ids):
            raise ValueError(f"The sand does not act on every body of {sensor_cfg.body_names}.")
        self.sand_ids = torch.tensor([sand_index[b] for b in asset_ids], device=env.device)
        shape = (env.num_envs, len(ids))
        self.air_time = torch.zeros(shape, device=env.device)
        self.contact_time = torch.zeros(shape, device=env.device)
        self.last_air_time = torch.zeros(shape, device=env.device)

    def sand_contact(self) -> torch.Tensor:
        """Whether the sand pushed each body harder than the threshold over the last env step, (envs, bodies)."""
        return self.term.body_force[:, self.sand_ids].norm(dim=-1) > CONTACT_THRESHOLD

    def in_contact(self) -> torch.Tensor:
        """Sensor or sand contact now, (envs, bodies)."""
        sensed = self.sensor.data.net_forces_w.torch[:, self.sensor_ids].norm(dim=-1)
        return (sensed > CONTACT_THRESHOLD) | self.sand_contact()

    def update(self) -> None:
        """Advance the timers by one env step."""
        dt, contact = self._env.step_dt, self.in_contact()
        first_contact = (self.air_time > 0.0) & contact
        self.last_air_time = torch.where(first_contact, self.air_time + dt, self.last_air_time)
        self.air_time = torch.where(contact, 0.0, self.air_time + dt)
        self.contact_time = torch.where(contact, self.contact_time + dt, 0.0)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        for timer in (self.air_time, self.contact_time, self.last_air_time):
            timer[ids] = 0.0


def _commanded(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    return torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1


class feet_air_time(SandContacts):  # noqa: N801  # Isaac Lab names term classes like functions
    """`mdp.feet_air_time` with the sand's support as contact."""

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        threshold: float,
    ) -> torch.Tensor:
        self.update()
        first_contact = (self.contact_time > 0.0) & (self.contact_time < 1.5 * env.step_dt)
        reward = torch.sum((self.last_air_time - threshold) * first_contact, dim=1)
        return reward * _commanded(env, command_name)


class feet_air_time_positive_biped(SandContacts):  # noqa: N801
    """`mdp.feet_air_time_positive_biped` with the sand's support as contact."""

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        threshold: float,
        sensor_cfg: SceneEntityCfg,
    ) -> torch.Tensor:
        self.update()
        in_contact = self.contact_time > 0.0
        in_mode_time = torch.where(in_contact, self.contact_time, self.air_time)
        single_stance = torch.sum(in_contact.int(), dim=1) == 1
        reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
        return torch.clamp(reward, max=threshold) * _commanded(env, command_name)


class feet_slide(SandContacts):  # noqa: N801
    """`mdp.feet_slide` with the sand's support as contact: a foot dragged through the sand slides too."""

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        sensor_cfg: SceneEntityCfg,
        asset_cfg: SceneEntityCfg | None = None,
    ) -> torch.Tensor:
        sensed = self.sensor.data.net_normal_forces_w_history.torch[:, :, self.sensor_ids]
        touching = (sensed.norm(dim=-1).max(dim=1)[0] > CONTACT_THRESHOLD) | self.sand_contact()
        asset_cfg = asset_cfg or SceneEntityCfg("robot")
        asset = cast(Articulation, env.scene[asset_cfg.name])
        body_vel = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
        return torch.sum(body_vel.norm(dim=-1) * touching, dim=1)


_SAND_REWARDS = {
    mdp.feet_air_time: feet_air_time,
    mdp.feet_air_time_positive_biped: feet_air_time_positive_biped,
    mdp.feet_slide: feet_slide,
}


def use_sand_contacts(rewards: object) -> None:
    """Swap the contact rewards of `rewards` (a rewards config) for their sand versions."""
    for term in vars(rewards).values():
        if isinstance(term, RewardTermCfg) and term.func in _SAND_REWARDS:
            term.func = _SAND_REWARDS[term.func]


def body_below_sand(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Termination: a selected body's origin sank below the surface of the sand under it."""
    asset = cast(Articulation, env.scene[asset_cfg.name])
    pos = asset.data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    surface, depth = sand_term(env).sand_under(pos)
    return ((depth > 0.0) & (pos[..., 2] < surface)).any(dim=1)


# scales of `sand_factors`
SAND_DEPTH_SCALE = 0.3  # [m], the deepest pit of the Mixed sand tasks
XI_REFERENCE = 3.5e6  # [N/m^3], the calibrated sand (`NEWTON_SAND_MU06`)
MU_REFERENCE, MU_SCALE = 0.75, 0.25  # centre and half-width of the tasks' mu_surf range


def sand_factors(env: ManagerBasedEnv, feet_cfg: SceneEntityCfg) -> torch.Tensor:
    """Privileged sand factors, `num_feet + 2` per env.

    The sand's depth under each foot / 0.3 m (0 off the sand), then the env's material: log2(xi / 3.5e6) and
    (mu_surf - 0.75) / 0.25.
    """
    term = sand_term(env)
    robot = cast(Articulation, env.scene[feet_cfg.name])
    _, depth = term.sand_under(robot.data.body_link_pos_w.torch[:, feet_cfg.body_ids])
    xi = torch.log2(term.bed.xi / XI_REFERENCE).unsqueeze(-1)
    mu = ((term.bed.mu_surf - MU_REFERENCE) / MU_SCALE).unsqueeze(-1)
    return torch.cat((depth / SAND_DEPTH_SCALE, xi, mu), dim=-1)
