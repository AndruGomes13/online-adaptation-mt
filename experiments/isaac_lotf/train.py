"""The arena's task in NablaEngine as an rsl_rl environment: the repo's PPO adapts a checkpoint in it."""

import copy
import math
from collections.abc import Callable

import torch
from rsl_rl.env import VecEnv
from sim import ACTION_SCALE, DT, Sim, State, by_joint, by_leg, rotate_inv
from tensordict import TensorDict

from oamt.arena.env import ARENA_FALL_HEIGHT, ArenaCfg, steer

Friction = Callable[[int], torch.Tensor]
KNEE = 0.07  # [m] radius of the collider there
# of the policy observation, per entry (Isaac Lab's velocity task)
NOISE = [0.1] * 3 + [0.2] * 3 + [0.05] * 3 + [0.0] * 3 + [0.01] * 12 + [1.5] * 12 + [0.0] * 12


FALL = -40.0
PUSH, PUSH_EVERY = (
    0.5,
    12.5,
)  # [m/s] a push's change of the base's velocity, [s] between them on average


class Anchor:
    """Holds the policy's mean actions near the start policy's, as a loss in PPO's slot for its symmetry loss."""

    use_mirror_loss = True

    def __init__(self, actor: torch.nn.Module, weight: float) -> None:
        self.start, self.mirror_loss_coeff = copy.deepcopy(actor).requires_grad_(False), weight

    def augment_batch(self, batch: object, size: int) -> None: ...

    def compute_loss(self, actor: torch.nn.Module, batch: object, size: int) -> torch.Tensor:
        obs = batch.observations[:size]  # ty: ignore[unresolved-attribute]
        return (actor(obs) - self.start(obs)).square().mean()


class NablaEnv(VecEnv):
    """The observations, commands and falls of the arena's ANYmal-D, with its training's pushes.

    Its rewards too (`RewardsCfgTrain`), changed as for adaptation in the arena itself (#70): falls cost `FALL`,
    turning counts twice and joint accelerations a tenth. Half of the episodes start in `starts`, states from the
    robot's log.
    """

    def __init__(
        self,
        sim: Sim,
        num_envs: int,
        friction: Friction,
        starts: State | None,
        push: float = PUSH,
    ) -> None:
        self.sim, self.num_envs, self.num_actions, self.device = sim, num_envs, 12, sim.device
        self.friction, self.starts, self.arena, self.cfg = friction, starts, ArenaCfg(), {}
        self.push, self.pushes = push, DT / PUSH_EVERY
        self.max_episode_length = round(self.arena.max_time / DT)
        d, n = self.device, num_envs
        self.noise = torch.tensor(NOISE, device=d)
        self.falls = self.reward = torch.zeros((), device=d)  # per second, of the last step
        self.s = sim.rest(n)
        self.mu, self.direction, self.speed, self.since = torch.zeros(4, n, device=d)
        self.target, self.last = torch.zeros(n, 2, device=d), torch.zeros(n, 12, device=d)
        self.air = torch.zeros(n, 4, device=d)
        self.standing = torch.zeros(n, dtype=torch.bool, device=d)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=d)
        self.reset(torch.ones(n, dtype=torch.bool, device=d))
        self.episode_length_buf = torch.randint(self.max_episode_length, (n,), device=d)

    def uniform(self, shape: tuple[int, ...], low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(shape, device=self.device)

    def reset(self, done: torch.Tensor) -> None:
        n, d = self.num_envs, self.device
        new, last = self.sim.rest(n), torch.zeros(n, 12, device=d)
        yaw = self.uniform((n,), -math.pi, math.pi)
        new["q"][:, 2] = 0.65
        new["q"][:, 3], new["q"][:, 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
        new["q"][:, 7:] *= self.uniform((n, 12), 0.5, 1.5)
        if self.starts is not None:
            i = torch.randint(len(self.starts["q"]), (n,), device=d)
            use = torch.rand(n, device=d) < 0.5
            new = {k: self.pick(use, self.starts[k][i], x) for k, x in new.items()}
            last = self.pick(use, self.starts["last"][i], last)
        self.s = {k: self.pick(done, x, self.s[k]) for k, x in new.items()}
        self.last = self.pick(done, last, self.last)
        self.mu = torch.where(done, self.friction(n), self.mu)
        self.air = self.pick(done, torch.zeros_like(self.air), self.air)
        self.episode_length_buf = torch.where(done, 0, self.episode_length_buf)
        self.resample(done)

    @staticmethod
    def pick(mask: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return torch.where(mask.view(-1, *[1] * (a.dim() - 1)), a, b)

    def resample(self, which: torch.Tensor) -> None:
        n, half = self.num_envs, self.arena.size / 2 - self.arena.margin
        self.target = self.pick(which, self.uniform((n, 2), -half, half), self.target)
        self.direction = torch.where(
            which, self.uniform((n,), *self.arena.direction), self.direction
        )
        self.speed = torch.where(which, self.uniform((n,), *self.arena.speed), self.speed)
        self.standing = torch.where(which, self.uniform((n,), 0, 1) < 0.02, self.standing)
        self.since = torch.where(which, 0.0, self.since)

    def command(self) -> torch.Tensor:
        q = self.s["q"]
        heading = torch.atan2(
            2 * (q[:, 3] * q[:, 6] + q[:, 4] * q[:, 5]), 1 - 2 * (q[:, 5] ** 2 + q[:, 6] ** 2)
        )
        goal = steer(q[:, :2], heading, self.target, self.direction, self.speed, 0.5, (-1.0, 1.0))
        return goal * ~self.standing[:, None]

    def body(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The base's velocity (of its centre of mass, as Isaac Lab's), turn rate and gravity, in its own frame."""
        q, v = self.s["q"], self.s["v"]
        w, down = v[:, 3:6], q.new_tensor([0.0, 0.0, -1.0]).expand(len(q), 3)
        vel = rotate_inv(q[:, 3:7], v[:, :3]) + torch.linalg.cross(
            w, self.sim.base_com.expand_as(w)
        )
        return vel, w, rotate_inv(q[:, 3:7], down)

    def get_observations(self) -> TensorDict:
        q, v = self.s["q"], self.s["v"]
        joints = [by_joint(q[:, 7:] - self.sim.q0), by_joint(v[:, 6:])]
        obs = torch.cat([*self.body(), self.command(), *joints, self.last], 1)
        obs = obs + self.noise * (2 * torch.rand_like(obs) - 1)
        return TensorDict({"policy": obs}, batch_size=[self.num_envs], device=self.device)

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        goal, sim = self.command(), self.sim
        s = sim.step(self.s, sim.q0 + ACTION_SCALE * by_leg(actions), self.mu)
        bad = ~(torch.isfinite(s["q"]).all(1) & torch.isfinite(s["v"]).all(1))
        bad |= s["v"].abs().amax(1) > 100
        s = {k: self.pick(bad, sim.rest(1)[k].expand_as(x) if k in self.s else 0 * x, x)
             for k, x in s.items()}  # fmt: skip
        tau, acc = s.pop("tau").nan_to_num(), s.pop("acc").nan_to_num()
        self.s = s
        vel, w, gravity = self.body()
        foot, _, knee, _ = sim.feet(s["q"], s["v"])
        down = foot[..., 2] < 0.002
        stepping = goal[:, :2].norm(dim=1) > 0.1
        landed = down & (self.air > 0)
        air_time = ((self.air - 0.5) * landed).sum(1) * stepping
        self.air = torch.where(down, 0.0, self.air + DT)
        still = goal.norm(dim=1) < 0.05
        reward = DT * (
            1.0 * torch.exp(-(goal[:, :2] - vel[:, :2]).square().sum(1) / 0.25)
            + 1.0 * torch.exp(-(goal[:, 2] - w[:, 2]).square() / 0.25)
            - 2.0 * vel[:, 2].square()
            - 0.05 * w[:, :2].square().sum(1)
            - 1.0e-5 * tau.square().sum(1)
            - 2.5e-8 * acc.square().sum(1)
            - 0.01 * (actions - self.last).square().sum(1)
            + 0.125 * air_time
            - 1.0 * (knee < KNEE).sum(1)
            - 1.0 * (s["q"][:, 7:] - sim.q0).abs().sum(1) * still
        )
        self.last = actions.clone()
        self.episode_length_buf = self.episode_length_buf + 1
        self.since = self.since + DT
        fell = bad | (gravity[:, 2] > -0.5) | (s["q"][:, 2] < ARENA_FALL_HEIGHT)
        out = self.episode_length_buf >= self.max_episode_length
        arrived = (s["q"][:, :2] - self.target).norm(dim=1) < self.arena.arrived
        self.resample(arrived | (self.since >= 10.0))
        self.reset(fell | out)
        pushed = torch.rand(self.num_envs, device=self.device) < self.pushes
        self.s["v"][:, :2] += pushed[:, None] * self.uniform(
            (self.num_envs, 2), -self.push, self.push
        )
        extras = {
            "time_outs": out & ~fell,
            "arrived": arrived,
            "log": {"/falls": fell.float().mean() / DT, "/targets": arrived.float().mean() / DT},
        }
        self.falls, self.reward = fell.float().mean() / DT, reward.mean() / DT
        return self.get_observations(), reward * ~bad + FALL * fell, (fell | out).long(), extras


@torch.no_grad()
def evaluate(
    sim: Sim, friction: Friction, policy: Callable, num_envs: int = 512
) -> dict[str, float]:
    """The arena's evaluation (`arena.evaluate`) in the simulator: whether it is a fair copy of the arena."""
    env = NablaEnv(sim, num_envs, friction, None, push=0.0)
    env.episode_length_buf[:] = 0
    live = torch.ones(num_envs, dtype=torch.bool, device=sim.device)
    reached, fell, v_err, w_err, steps = torch.zeros(5, num_envs, device=sim.device)
    for _ in range(env.max_episode_length):
        obs, goal = env.get_observations(), env.command()
        vel, w, _ = env.body()
        v_err += live * (goal[:, :2] - vel[:, :2]).norm(dim=1)
        w_err += live * (goal[:, 2] - w[:, 2]).abs()
        steps += live
        _, _, dones, extras = env.step(policy(obs))
        reached += live & extras["arrived"]
        fell += live & dones.bool() & ~extras["time_outs"]
        live &= ~dones.bool()
    total = steps.sum()
    return dict(
        falls=fell.mean().item(),
        targets=reached.mean().item(),
        v_err=(v_err.sum() / total).item(),
        w_err=(w_err.sum() / total).item(),
    )
