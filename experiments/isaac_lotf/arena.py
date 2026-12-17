"""The robot: the arena task (`oamt.arena`) on Newton, the log of one of its environments, a policy's evaluation."""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import gymnasium as gym
import torch
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from sensors import Sensors
from sim import LEGS, MARGIN, Sim, State, by_leg
from tensordict import TensorDict

from oamt.arena.env import ArenaVelocityCommand, base_pos

Policy = Callable[[object], torch.Tensor]
HOLD = 2.0  # [s]
DRIVE = (1.0, 0.5, 1.0)  # forward, sideways [m/s] and turning [rad/s], at most
JOINTS = [f"{leg}_{joint}" for leg in LEGS for joint in ("HAA", "HFE", "KFE")]


def task(ground: str) -> str:
    return f"Oamt-Arena-{ground.title().replace('_', '')}-AnymalD"


def make_env(ground: str, cfg: ManagerBasedRLEnvCfg, num_envs: int) -> RslRlVecEnvWrapper:
    cfg.scene.num_envs = num_envs
    return RslRlVecEnvWrapper(cast(ManagerBasedRLEnv, gym.make(task(ground), cfg=cfg)))


def robot_state(env: RslRlVecEnvWrapper) -> State:
    """Every environment's state as `sim.Sim` holds it: positions from the environment's origin, on its ground."""
    base = cast(ManagerBasedRLEnv, env.unwrapped)
    robot = base.scene["robot"]
    data, motors = robot.data, robot.newton_actuator_adapter
    joints, _ = robot.find_joints(JOINTS, preserve_order=True)
    quat = data.root_link_quat_w.torch[:, [3, 0, 1, 2]]  # Isaac Lab's are x y z w
    q = [
        base_pos(base) - quat.new_tensor([0.0, 0.0, MARGIN]),
        quat,
        data.joint_pos.torch[:, joints],
    ]
    v = [data.root_link_lin_vel_w.torch, data.root_link_ang_vel_b.torch]
    v = torch.cat([*v, data.joint_vel.torch[:, joints]], 1)
    # Newton runs the motor network; its joints are in the model's order within each environment
    (motor,), (memory,) = motors.actuators, motors._states_a  # noqa: SLF001  # no public access
    order = torch.as_tensor(motor.indices.numpy().astype(int), device=v.device).argsort()
    h, c = (
        x.permute(1, 0, 2)[order].unflatten(0, (env.num_envs, 12)).clone()
        for x in (memory.drive_state.hidden, memory.drive_state.cell)
    )
    return dict(q=torch.cat(q, 1), v=v, warm=torch.zeros_like(v), h=h, c=c)


class Observer:
    """The policy's observations, of the readings of `sensors`; without, the task's own: all but exact."""

    def __init__(self, env: RslRlVecEnvWrapper, sim: Sim, sensors: Sensors | None) -> None:
        self.env, self.sim, self.sensors = env, sim, sensors
        self.last = torch.zeros(env.num_envs, 12, device=env.device)
        self.reading: State = {}

    def __call__(self, obs: TensorDict, fresh: torch.Tensor) -> TensorDict:
        if self.sensors is not None:
            self.reading = self.sensors.read(robot_state(self.env), fresh)
            self.last = self.last * ~fresh[:, None]
            obs["policy"] = self.sim.observe(self.reading, obs["policy"][:, 9:12], self.last)
        return obs


@torch.inference_mode()
def collect(
    env: RslRlVecEnvWrapper,
    sim: Sim,
    policy: Policy,
    seconds: float,
    seed: int,
    sensors: Sensors | None = None,
) -> State:
    """The log of the first environment's robot walking for `seconds`: one robot's data, though all of them step.

    It is driven around at random, a new command every `HOLD`: the arena's own commands stop a robot that has to turn
    toward its target first, and one that cannot turn stands there. Each row holds the state, the action taken in it,
    and whether the robot was reset into it; with `sensors`, their reading for the state, and the state as `true_*`.
    """
    torch.manual_seed(seed)
    env.reset()
    observe, rows = Observer(env, sim, sensors), []
    fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    obs = observe(env.get_observations(), fresh)
    last = torch.zeros(1, 12, device=env.device)
    limits, command = torch.tensor(DRIVE, device=env.device), None
    for t in range(round(seconds / env.unwrapped.step_dt)):
        if t % round(HOLD / env.unwrapped.step_dt) == 0:
            command = limits * (2 * torch.rand(env.num_envs, 3, device=env.device) - 1)
        obs["policy"][:, 9:12] = command
        action = policy(obs)
        row = {k: x[:1].clone() for k, x in robot_state(env).items()}
        row |= {f"true_{k}": row[k] for k in ("q", "v", "h", "c")}
        row |= {k: x[:1].clone() for k, x in observe.reading.items()}
        rows.append(row | dict(act=action[:1].clone(), last=last, fresh=fresh[:1].cpu()))
        observe.last = action.clone()
        obs, _, dones, extras = env.step(action)
        fresh = dones.bool()
        rows[-1]["fell"] = (fresh & ~extras["time_outs"].bool())[:1].cpu()
        obs = observe(obs, fresh)
        last = action[:1].clone() * ~fresh[:1, None]
    return {k: torch.cat([row[k] for row in rows]) for k in rows[0]}


@torch.inference_mode()
def evaluate(
    env: RslRlVecEnvWrapper,
    sim: Sim,
    policy: Policy,
    sensors: Sensors | None = None,
    seed: int = 42,
) -> dict[str, float]:
    """One episode per environment: falls, targets reached per episode, and the tracking errors while it lasts."""
    torch.manual_seed(seed)
    base = cast(ManagerBasedRLEnv, env.unwrapped)
    env.reset()
    observe = Observer(env, sim, sensors)
    everyone = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    obs = observe(env.get_observations(), everyone)
    robot, command = base.scene["robot"], base.command_manager.get_term("base_velocity")
    command = cast(ArenaVelocityCommand, command)
    live = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    was_near, fell, left = (torch.zeros_like(live) for _ in range(3))
    reached, v_err, w_err, steps = torch.zeros(4, env.num_envs, device=env.device)
    while live.any():
        near = (base_pos(base)[:, :2] - command.target).norm(dim=1) < command.arena.arrived
        reached += live & near & ~was_near
        was_near = near
        goal = command.command
        v, w = robot.data.root_lin_vel_b.torch[:, :2], robot.data.root_ang_vel_b.torch[:, 2]
        v_err += live * (goal[:, :2] - v).norm(dim=1)
        w_err += live * (goal[:, 2] - w).abs()
        steps += live
        action = policy(obs)
        observe.last = action.clone()
        obs, _, dones, extras = env.step(action)
        obs = observe(obs, dones.bool())
        fell |= live & dones.bool() & ~extras["time_outs"].bool()
        left |= live & base.termination_manager.get_term("left") & ~fell
        live &= ~dones.bool()
    n = env.num_envs
    return dict(
        falls=fell.float().mean().item(),
        left=left.float().mean().item(),  # the arena, which ends the episode too
        targets=reached.mean().item(),
        targets_se=(reached.std() / n**0.5).item(),
        v_err=(v_err.sum() / steps.sum()).item(),
        w_err=(w_err.sum() / steps.sum()).item(),
    )


def windows(log: State, k: int) -> tuple[State, State]:
    """Every stretch of `k` control steps without a reset: its start states, and its actions and next states."""
    n = len(log["fresh"])
    starts = [i for i in range(n - k) if not log["fresh"][i + 1 : i + k + 1].any()]
    i = torch.tensor(starts, device=log["q"].device)
    j = i[:, None] + torch.arange(k, device=i.device)
    start = {key: log[key][i] for key in ("q", "v", "warm", "h", "c")}
    after = dict(act=by_leg(log["act"][j]), q=log["q"][j + 1], v=log["v"][j + 1])
    return start, after


def load_log(path: Path, device: str) -> State:
    return torch.load(path, map_location=device)
