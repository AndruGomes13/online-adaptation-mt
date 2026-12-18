"""What the observer and the tuners read from a running env: momentum, contact force, margin, foot slip."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch
from isaaclab.assets import Articulation
from isaaclab.sensors import ContactSensor

from oamt.safe_eps.disturbance import EpsilonCommand
from oamt.safe_eps.observer import MomentumObserver, margin, tilt

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class RobotSignals:
    """Per control step: `update()` after `env.step`, then read the fields.

    The contact force is the mean over the step's physics steps of the net force on every body of the robot, which
    needs the contact sensor's history to hold `decimation` steps. In hardware terms: measured or estimated foot
    forces. Momentum uses the nominal masses (those at construction).
    """

    def __init__(
        self, env: ManagerBasedRLEnv, gain: float = 25.0, foot_names: str = ".*FOOT"
    ) -> None:
        self.env = env
        self.robot = cast(Articulation, env.scene["robot"])
        # none in the arena (Newton grounds): then no observer and no slip
        self.sensor = cast(ContactSensor | None, env.scene.sensors.get("contact_forces"))
        if self.sensor is not None and self.sensor.cfg.history_length < env.cfg.decimation:
            raise ValueError("the contact sensor's history must cover a control step")
        self.term = cast(EpsilonCommand, env.command_manager.get_term("eps"))
        self.masses = self.robot.data.body_mass.torch.clone()  # (n, bodies)
        self.observer = MomentumObserver(env.num_envs, self.masses.sum(1), gain).to(env.device)
        self.feet = self.robot.find_bodies(foot_names)[0]
        self.base = self.robot.find_bodies("base")[0][0]
        self.observer.reset(slice(None), self.momentum())
        self.force_hat = torch.zeros(env.num_envs, 3, device=env.device)
        self.margin = torch.ones(env.num_envs, device=env.device)
        self.tilt = torch.zeros(env.num_envs, device=env.device)
        self.height = torch.zeros(env.num_envs, device=env.device)
        self.slip = torch.zeros(env.num_envs, device=env.device)

    def momentum(self) -> torch.Tensor:
        velocity = self.robot.data.body_com_lin_vel_w.torch
        return (self.masses.unsqueeze(-1) * velocity).sum(1)

    def contact_force(self) -> torch.Tensor:
        assert self.sensor is not None
        history = (
            self.sensor.data.net_forces_w_history.torch
        )  # (n, history, bodies, 3), latest first
        return history[:, : self.env.cfg.decimation].mean(1).sum(1)

    def update(self, reset_ids: torch.Tensor | None = None) -> None:
        """After a step; `reset_ids`: the envs that were reset in it (their observer restarts)."""
        data = self.robot.data
        if self.sensor is not None:
            momentum = self.momentum()
            self.force_hat = self.observer.update(
                momentum, self.contact_force(), self.env.step_dt
            ).clone()
            if reset_ids is not None and reset_ids.numel():
                self.observer.reset(reset_ids, momentum)
                self.force_hat[reset_ids] = 0.0
        else:
            self.force_hat = torch.full_like(self.force_hat, float("nan"))
        self.tilt = tilt(data.projected_gravity_b.torch)
        pos = data.body_link_pos_w.torch
        self.height = pos[:, self.base, 2] - pos[:, self.feet, 2].mean(1)
        self.margin = margin(self.tilt, self.height)
        if self.sensor is None:
            return
        # horizontal speed of the feet in contact: slip on ice, drag in soft ground
        in_contact = self.sensor.data.net_forces_w.torch[:, self.feet].norm(dim=-1) > 1.0
        speed = data.body_lin_vel_w.torch[:, self.feet, :2].norm(dim=-1)
        self.slip = (speed * in_contact).sum(1) / in_contact.sum(1).clamp(min=1)

    @property
    def true_force(self) -> torch.Tensor:
        return self.term.applied_force_w
