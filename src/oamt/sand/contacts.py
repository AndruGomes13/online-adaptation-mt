"""Contacts that count the sand: MDP terms for tasks with 3D-RFT sand (`oamt.sand.rft_action`).

The sand pushes the bodies with an external wrench, which the contact sensor does not see: a foot carried by the sand
reads as in the air. Isaac Lab's contact rewards would then pay nothing while it walks in sand, and pay its whole
time in the sand as one step's air time when it reaches hard ground. Here a body is in contact when the sensor reads
more than the threshold or the sand pushes it harder than that; bodies the sand does not act on read the sensor
alone. `SandContacts` keeps the air and contact timers of that state, like the sensor's own, once per env step.

The rewards are Isaac Lab's (`isaaclab_tasks.core.velocity.mdp`) on that contact state; `use_sand_contacts` swaps
them into a task's rewards.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab_tasks.core.velocity import mdp

from oamt.sand.rft_action import sand_term

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

CONTACT_THRESHOLD = 1.0  # [N], as the velocity task's contact terms


class SandContacts:
    """Contact state and timers of some of a contact sensor's bodies, the sand's push counted as contact."""

    def __init__(
        self, env: ManagerBasedEnv, sensor_name: str, sensor_ids: list[int], term_name: str
    ) -> None:
        self.env, self.sensor_ids = env, sensor_ids
        self.sensor = cast(ContactSensor, env.scene.sensors[sensor_name])
        self.term = sand_term(env, term_name)
        robot = cast(Articulation, env.scene[self.term.cfg.asset_name])
        sensor_names = self.sensor.body_names
        assert sensor_names is not None, "the contact sensor is not initialized"
        names = [sensor_names[i] for i in sensor_ids]
        asset_ids, _ = robot.find_bodies(names, preserve_order=True)
        sand_index = {int(b): k for k, b in enumerate(self.term.body_ids.tolist())}
        # per body: its index among the sand term's bodies, or -1 where the sand does not act on it
        index = [sand_index.get(int(b), -1) for b in asset_ids]
        self.sand_ids = torch.tensor([max(k, 0) for k in index], device=env.device)
        self.in_sand_term = torch.tensor([k >= 0 for k in index], device=env.device)
        shape = (env.num_envs, len(sensor_ids))
        self.air_time = torch.zeros(shape, device=env.device)
        self.contact_time = torch.zeros(shape, device=env.device)
        self.last_air_time = torch.zeros(shape, device=env.device)
        self.last_contact_time = torch.zeros(shape, device=env.device)
        self._updated_at = -1

    def sand_contact(self) -> torch.Tensor:
        """Whether the sand pushed each body harder than the threshold over the last env step, (envs, bodies)."""
        force = self.term.body_force[:, self.sand_ids].norm(dim=-1)
        return (force > CONTACT_THRESHOLD) & self.in_sand_term

    def in_contact(self) -> torch.Tensor:
        """Sensor or sand contact now, (envs, bodies)."""
        sensed = self.sensor.data.net_forces_w.torch[:, self.sensor_ids].norm(dim=-1)
        return (sensed > CONTACT_THRESHOLD) | self.sand_contact()

    def update(self) -> None:
        """Advance the timers by the env step, at most once per env step."""
        step = self.env._sim_step_counter  # noqa: SLF001  # the physics steps so far: one value per env step
        if step == self._updated_at:
            return
        self._updated_at = step
        dt, contact = self.env.step_dt, self.in_contact()
        first_contact = (self.air_time > 0.0) & contact
        first_air = (self.contact_time > 0.0) & ~contact
        self.last_air_time = torch.where(first_contact, self.air_time + dt, self.last_air_time)
        self.air_time = torch.where(contact, 0.0, self.air_time + dt)
        self.last_contact_time = torch.where(
            first_air, self.contact_time + dt, self.last_contact_time
        )
        self.contact_time = torch.where(contact, self.contact_time + dt, 0.0)

    def first_contact(self) -> torch.Tensor:
        """Bodies whose contact began this env step."""
        dt = self.env.step_dt
        return (self.contact_time > 0.0) & (self.contact_time < 1.5 * dt)

    def reset(self, env_ids: torch.Tensor) -> None:
        for timer in (self.air_time, self.contact_time, self.last_air_time, self.last_contact_time):
            timer[env_ids] = 0.0


def sand_contacts(
    env: ManagerBasedEnv, sensor_cfg: SceneEntityCfg, term_name: str = "sand"
) -> SandContacts:
    """The `SandContacts` of the sensor's selected bodies, made once per env and kept by the sand term."""
    term = sand_term(env, term_name)
    ids = sensor_cfg.body_ids
    if isinstance(ids, slice):
        sensor = cast(ContactSensor, env.scene.sensors[sensor_cfg.name])
        ids = range(sensor.num_sensors)
    key = (sensor_cfg.name, tuple(ids))
    if key not in term.contacts:
        term.contacts[key] = SandContacts(env, sensor_cfg.name, list(ids), term_name)
    contacts = cast(SandContacts, term.contacts[key])
    contacts.update()
    return contacts


def feet_air_time(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    term_name: str = "sand",
) -> torch.Tensor:
    """`mdp.feet_air_time` with the sand's support as contact."""
    contacts = sand_contacts(env, sensor_cfg, term_name)
    reward = torch.sum((contacts.last_air_time - threshold) * contacts.first_contact(), dim=1)
    return reward * (
        torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    )


def feet_air_time_positive_biped(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    term_name: str = "sand",
) -> torch.Tensor:
    """`mdp.feet_air_time_positive_biped` with the sand's support as contact."""
    contacts = sand_contacts(env, sensor_cfg, term_name)
    in_contact = contacts.contact_time > 0.0
    in_mode_time = torch.where(in_contact, contacts.contact_time, contacts.air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    return reward * (
        torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    )


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg | None = None,
    term_name: str = "sand",
) -> torch.Tensor:
    """`mdp.feet_slide` with the sand's support as contact: a foot dragged through the sand slides too."""
    contacts = sand_contacts(env, sensor_cfg, term_name)
    sensor = contacts.sensor
    sensed = sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :]
    touching = (sensed.norm(dim=-1).max(dim=1)[0] > CONTACT_THRESHOLD) | contacts.sand_contact()
    asset_cfg = asset_cfg or SceneEntityCfg("robot")
    asset = cast(Articulation, env.scene[asset_cfg.name])
    body_vel = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
    return torch.sum(body_vel.norm(dim=-1) * touching, dim=1)


def body_below_sand(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, term_name: str = "sand"
) -> torch.Tensor:
    """Termination: a selected body's origin sank below the surface of the sand under it."""
    asset = cast(Articulation, env.scene[asset_cfg.name])
    pos = asset.data.body_link_pos_w.torch[:, asset_cfg.body_ids]
    surface, depth = sand_term(env, term_name).sand_under(pos)
    return ((depth > 0.0) & (pos[..., 2] < surface)).any(dim=1)


# the scale of the sand features of `sand_factors`
SAND_DEPTH_SCALE = 0.3  # [m], the deepest pit of the Mixed sand tasks
XI_REFERENCE = 3.5e6  # [N/m^3], the calibrated sand (`NEWTON_SAND_MU06`)
MU_REFERENCE, MU_SCALE = 0.75, 0.25


def sand_factors(
    env: ManagerBasedEnv, foot_body_names: str | list[str], term_name: str = "sand"
) -> torch.Tensor:
    """Privileged sand factors, `num_feet + 2` per env.

    The sand's depth under each foot / 0.3 m (0 off the sand), then the env's material: log2(xi / 3.5e6) and
    (mu_surf - 0.75) / 0.25.
    """
    term = sand_term(env, term_name)
    robot = cast(Articulation, env.scene[term.cfg.asset_name])
    feet, _ = robot.find_bodies(foot_body_names, preserve_order=True)
    _, depth = term.sand_under(robot.data.body_link_pos_w.torch[:, feet])
    xi = torch.log2(term.bed.xi / XI_REFERENCE).unsqueeze(-1)
    mu = ((term.bed.mu_surf - MU_REFERENCE) / MU_SCALE).unsqueeze(-1)
    return torch.cat((depth / SAND_DEPTH_SCALE, xi, mu), dim=-1)


_SAND_REWARDS = {
    mdp.feet_air_time: feet_air_time,
    mdp.feet_air_time_positive_biped: feet_air_time_positive_biped,
    mdp.feet_slide: feet_slide,
}


def use_sand_contacts(rewards: object, term_name: str = "sand") -> list[str]:
    """Swap the contact rewards of `rewards` (a rewards config) for their sand versions; returns their names."""
    swapped = []
    for name, term in vars(rewards).items():
        if isinstance(term, RewardTermCfg) and term.func in _SAND_REWARDS:
            term.func = _SAND_REWARDS[term.func]
            term.params["term_name"] = term_name
            swapped.append(name)
    return swapped
