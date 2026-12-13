"""MDP terms for tasks with 3D-RFT sand (`oamt.sand.rft_action`).

The sand's wrench is external, so the contact sensor reads a foot carried by the sand as in the air. `feet_air_time`
counts a foot as in contact when the sensor or the sand pushes it harder than the threshold, with its own timers.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor

from oamt.sand.rft_action import sand_term

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

CONTACT_THRESHOLD = 1.0  # [N], as the velocity task's contact terms


class feet_air_time(ManagerTermBase):  # noqa: N801  # Isaac Lab names term classes like functions
    """`mdp.feet_air_time` with the sand's support as contact; its `sensor_cfg` bodies must all be sand bodies."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv) -> None:
        super().__init__(cfg, env)
        sensor_cfg = cast(SceneEntityCfg, cfg.params["sensor_cfg"])
        self.sensor = cast(ContactSensor, env.scene.sensors[sensor_cfg.name])
        self.term = sand_term(env)
        ids = torch.as_tensor(sensor_cfg.body_ids).tolist()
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

    def in_contact(self) -> torch.Tensor:
        """Whether the sensor or the sand pushes each body harder than the threshold, (envs, bodies)."""
        sensed = self.sensor.data.net_forces_w.torch[:, self.sensor_ids].norm(dim=-1)
        sand = self.term.body_force[:, self.sand_ids].norm(dim=-1)
        return (sensed > CONTACT_THRESHOLD) | (sand > CONTACT_THRESHOLD)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        for timer in (self.air_time, self.contact_time, self.last_air_time):
            timer[ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        threshold: float,
    ) -> torch.Tensor:
        dt, contact = env.step_dt, self.in_contact()
        first_contact = (self.air_time > 0.0) & contact
        self.last_air_time = torch.where(first_contact, self.air_time + dt, self.last_air_time)
        self.air_time = torch.where(contact, 0.0, self.air_time + dt)
        self.contact_time = torch.where(contact, self.contact_time + dt, 0.0)
        first_contact = (self.contact_time > 0.0) & (self.contact_time < 1.5 * dt)
        reward = torch.sum((self.last_air_time - threshold) * first_contact, dim=1)
        commanded = (
            torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
        )
        return reward * commanded


def body_below_sand(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Termination: a selected body's origin sank below the surface of the sand under it."""
    asset = cast(Articulation, env.scene[asset_cfg.name])
    pos = asset.data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    surface, depth = sand_term(env).sand_under(pos)
    return ((depth > 0.0) & (pos[..., 2] < surface)).any(dim=1)
