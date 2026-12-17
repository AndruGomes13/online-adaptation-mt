"""The arena's task in NablaEngine as an rsl_rl environment: the repo's PPO adapts a checkpoint in it."""

import copy
import math
from collections.abc import Callable

import torch
from rsl_rl.env import VecEnv
from sensors import Sensors
from sim import ACTION_SCALE, DT, Sim, State, by_leg
from tensordict import TensorDict

from oamt.arena.env import ARENA_FALL_HEIGHT, ArenaCfg, steer

Friction = Callable[[int], torch.Tensor]
KNEE = 0.07  # [m] radius of the collider there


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
        sensors: Sensors | None = None,
    ) -> None:
        self.sim, self.num_envs, self.num_actions, self.device = sim, num_envs, 12, sim.device
        self.friction, self.starts, self.arena, self.cfg = friction, starts, ArenaCfg(), {}
        self.push, self.pushes = push, DT / PUSH_EVERY
        self.max_episode_length = round(self.arena.max_time / DT)
        d, n = self.device, num_envs
        self.sensors = sensors or Sensors()
        self.falls = self.reward = torch.zeros((), device=d)  # per second, of the last step
        self.s = sim.rest(n)
        self.mu, self.direction, self.speed, self.since = torch.zeros(4, n, device=d)
        self.target, self.last = torch.zeros(n, 2, device=d), torch.zeros(n, 12, device=d)
        self.air = torch.zeros(n, 4, device=d)
        self.standing = torch.zeros(n, dtype=torch.bool, device=d)
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=d)
        everyone = torch.ones(n, dtype=torch.bool, device=d)
        self.reset(everyone)
        self.observe(everyone)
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

    def observe(self, fresh: torch.Tensor) -> None:
        obs = self.sim.observe(self.sensors.read(self.s, fresh), self.command(), self.last)
        self.obs = TensorDict({"policy": obs}, batch_size=[self.num_envs], device=self.device)

    def get_observations(self) -> TensorDict:
        return self.obs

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
        vel, w, gravity = sim.body(self.s)
        foot, _, knee, _ = sim.feet(s["q"], s["v"])
        down = (
            foot[..., 2] < max(float(sim.floor), 0.0) + 0.002
        )  # on the floor, or in what covers it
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
        left = (s["q"][:, :2].abs() > self.arena.size / 2).any(1)
        out = left | (self.episode_length_buf >= self.max_episode_length)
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
            "left": left & ~fell,
            "log": {"/falls": fell.float().mean() / DT, "/targets": arrived.float().mean() / DT},
        }
        self.falls, self.reward = fell.float().mean() / DT, reward.mean() / DT
        self.observe(fell | out)
        return self.obs, reward * ~bad + FALL * fell, (fell | out).long(), extras


@torch.no_grad()
def evaluate(
    sim: Sim,
    friction: Friction,
    policy: Callable,
    sensors: Sensors | None = None,
    num_envs: int = 2048,
) -> dict[str, float]:
    """The arena's evaluation (`arena.evaluate`) in the simulator: whether it is a fair copy of the arena."""
    env = NablaEnv(sim, num_envs, friction, None, push=0.0, sensors=sensors)
    env.episode_length_buf[:] = 0
    live = torch.ones(num_envs, dtype=torch.bool, device=sim.device)
    reached, fell, left, v_err, w_err, steps = torch.zeros(6, num_envs, device=sim.device)
    for _ in range(env.max_episode_length):
        obs, goal = env.get_observations(), env.command()
        vel, w, _ = sim.body(env.s)
        v_err += live * (goal[:, :2] - vel[:, :2]).norm(dim=1)
        w_err += live * (goal[:, 2] - w[:, 2]).abs()
        steps += live
        _, _, dones, extras = env.step(policy(obs))
        reached += live & extras["arrived"]
        fell += live & dones.bool() & ~extras["time_outs"]
        left += live & extras["left"]
        live &= ~dones.bool()
    total = steps.sum()
    return dict(
        falls=fell.mean().item(),
        left=left.mean().item(),
        targets=reached.mean().item(),
        targets_se=(reached.std() / num_envs**0.5).item(),
        v_err=(v_err.sum() / total).item(),
        w_err=(w_err.sum() / total).item(),
    )
