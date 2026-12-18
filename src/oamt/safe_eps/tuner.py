"""Online choice of the budget eps, one value per env, from per-step signals (plain torch, vectorized over envs).

Every tuner takes a `Signals` per control step and returns the eps the policy reads next. The signals are what a
robot has: the observer's external force estimate (as a share of the force at eps = 1), the safety margin, the step's
reward, foot slip, the commanded speed.

- `Fixed`: one eps throughout.
- `Conformal`: eps <- clip(eps + eta (loss - target)), loss = observed force above the budget or a near miss
  (Lekeufack et al.'s conformal controller, ACI); violations push eps up, clean steps relax it by eta target.
  Below `critical` margin a backstop plays eps_max for `hold_s`.
- `RareEvent` (Workstream 3): the conformal update gated by a CUSUM on the loss, so a lone transient only triggers
  the backstop's hold, and a floor after a severe event that decays with clean time spent in comparable states
  (bins of commanded speed and foot slip), not with wall-clock time.
- `Probing` (Workstream 4): the conformal tuner plus short probes below the current eps while the margin is high,
  taking a probe without a near miss as evidence to relax further.
- `Binary` (GRAM-like): eps_min, eps_max for `hold_s` after the same signals fire.
- `Bandit` (Zeng & Dixit-like): UCB over a grid of eps, one arm per window of `window_s`, scored by mean reward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class Signals:
    force: torch.Tensor  # (n,) observed external force / max_force
    margin: torch.Tensor  # (n,) 1 nominal, 0 at the fall limit
    reward: torch.Tensor  # (n,) this step's reward
    slip: torch.Tensor  # (n,) [m/s] horizontal speed of the stance feet
    speed_cmd: torch.Tensor  # (n,) [m/s] commanded planar speed


@dataclass
class Bounds:
    eps_min: float = 0.0
    eps_max: float = 1.0


class Tuner:
    """Base: `eps` holds the value applied now; `step` returns the next."""

    def __init__(
        self, n: int, device: torch.device | str, bounds: Bounds, start: float | None = None
    ) -> None:
        self.bounds = bounds
        self.eps = torch.full((n,), bounds.eps_max if start is None else start, device=device)
        self.backstop = torch.zeros(n, dtype=torch.bool, device=device)  # backstop played this step

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        raise NotImplementedError

    def reset(self, ids: torch.Tensor) -> None:
        self.eps[ids] = self.bounds.eps_max


class Fixed(Tuner):
    def __init__(self, n: int, device: torch.device | str, eps: float) -> None:
        super().__init__(n, device, Bounds(eps, eps), eps)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        return self.eps

    def reset(self, ids: torch.Tensor) -> None:
        pass


@dataclass
class ConformalCfg:
    eta: float = 0.02  # per step (50 Hz): 0.02 / 0.05 target relaxes at 0.05 eps per second
    target: float = 0.05  # long-run share of steps with a loss
    near_miss: float = 0.5  # margin below this is a loss
    critical: float = 0.25  # margin below this plays the backstop
    hold_s: float = 1.0  # [s] the backstop plays eps_max this long
    force_slack: float = 0.0  # loss when force > eps + slack (the observer's noise)


class Conformal(Tuner):
    def __init__(
        self, n: int, device: torch.device | str, bounds: Bounds, cfg: ConformalCfg
    ) -> None:
        super().__init__(n, device, bounds)
        self.cfg = cfg
        self.level = self.eps.clone()  # the conformal state; eps adds the backstop on top
        self.hold = torch.zeros(n, device=device)  # [s] of backstop left
        self.loss = torch.zeros(n, device=device)

    def losses(self, s: Signals) -> torch.Tensor:
        over = s.force > self.eps + self.cfg.force_slack
        return (over | (s.margin < self.cfg.near_miss)).float()

    def update_level(self, s: Signals, loss: torch.Tensor, dt: float) -> None:
        b = self.bounds
        self.level = (self.level + self.cfg.eta * (loss - self.cfg.target)).clamp(
            b.eps_min, b.eps_max
        )

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        self.loss = self.losses(s)  # judged against the eps applied during the step
        self.update_level(s, self.loss, dt)
        critical = s.margin < self.cfg.critical
        self.hold = torch.where(
            critical, torch.full_like(self.hold, self.cfg.hold_s), (self.hold - dt).clamp(min=0)
        )
        self.backstop = self.hold > 0
        self.eps = torch.where(
            self.backstop, torch.full_like(self.level, self.bounds.eps_max), self.floor(s)
        )
        return self.eps

    def floor(self, s: Signals) -> torch.Tensor:
        return self.level

    def reset(self, ids: torch.Tensor) -> None:
        super().reset(ids)
        self.level[ids] = self.bounds.eps_max
        self.hold[ids] = 0.0


@dataclass
class RareEventCfg(ConformalCfg):
    detector: bool = True  # CUSUM gate on the conformal update
    floor: bool = True  # evidence-decaying floor after severe events
    cusum_k: float = 0.05  # drift allowance above the target rate
    cusum_h: float = 2.0  # alarm threshold (a lone loss adds < 1)
    cusum_reset_s: float = 2.0  # [s] without a loss ends an alarm
    severe: float = 0.25  # margin below this, or force above eps_max, is a severe event
    floor_tau_s: float = 20.0  # [s] of clean time in a state bin to decay the floor by e
    speed_bins: tuple[float, ...] = (0.3, 0.8)  # [m/s] commanded speed edges
    slip_bins: tuple[float, ...] = (0.15,)  # [m/s] stance slip edges


class RareEvent(Conformal):
    """`Conformal` with the CUSUM gate and the rare-event floor; either can be switched off for the ablation.

    Gate: S <- max(0, S + loss - target - k); while S > h (an alarm, ended by `cusum_reset_s` without a loss), the
    conformal update counts losses; otherwise it sees none, so a lone transient does not move the level (the backstop
    still holds eps_max through it). The update never stops relaxing: outside an alarm clean steps relax as before.
    Floor: a severe event sets floor = eps_max in every state bin and zeroes their clean time; each clean step adds
    dt to its bin's clean time E_b, and the floor in bin b is eps_max exp(-E_b / tau).
    """

    def __init__(
        self, n: int, device: torch.device | str, bounds: Bounds, cfg: RareEventCfg
    ) -> None:
        super().__init__(n, device, bounds, cfg)
        self.cfg: RareEventCfg = cfg
        self.cusum = torch.zeros(n, device=device)
        self.alarm = torch.zeros(n, dtype=torch.bool, device=device)
        self.quiet = torch.zeros(n, device=device)  # [s] since the last loss
        num_bins = (len(cfg.speed_bins) + 1) * (len(cfg.slip_bins) + 1)
        self.clean = torch.full(
            (n, num_bins), math.inf, device=device
        )  # [s] per bin since the last severe event
        self.bin = torch.zeros(n, dtype=torch.long, device=device)

    def state_bin(self, s: Signals) -> torch.Tensor:
        speed = torch.bucketize(
            s.speed_cmd, torch.tensor(self.cfg.speed_bins, device=s.speed_cmd.device)
        )
        slip = torch.bucketize(s.slip, torch.tensor(self.cfg.slip_bins, device=s.slip.device))
        return speed * (len(self.cfg.slip_bins) + 1) + slip

    def update_level(self, s: Signals, loss: torch.Tensor, dt: float) -> None:
        cfg = self.cfg
        if cfg.detector:
            self.cusum = (self.cusum + loss - cfg.target - cfg.cusum_k).clamp(min=0.0)
            self.quiet = torch.where(loss > 0, torch.zeros_like(self.quiet), self.quiet + dt)
            self.alarm = (self.alarm | (self.cusum > cfg.cusum_h)) & (
                self.quiet < cfg.cusum_reset_s
            )
            self.cusum = torch.where(
                self.alarm | (self.quiet < cfg.cusum_reset_s),
                self.cusum,
                torch.zeros_like(self.cusum),
            )
            loss = loss * self.alarm
        super().update_level(s, loss, dt)
        if cfg.floor:
            self.bin = self.state_bin(s)
            severe = (s.margin < cfg.severe) | (s.force > self.bounds.eps_max)
            self.clean[severe] = 0.0
            rows = torch.arange(len(self.bin), device=self.bin.device)
            clean_step = (loss == 0) & ~severe
            self.clean[rows, self.bin] += dt * clean_step

    def floor(self, s: Signals) -> torch.Tensor:
        if not self.cfg.floor:
            return self.level
        rows = torch.arange(len(self.bin), device=self.bin.device)
        clean = self.clean[rows, self.state_bin(s)]
        floor = self.bounds.eps_max * torch.exp(-clean / self.cfg.floor_tau_s)
        return torch.maximum(self.level, floor)

    def reset(self, ids: torch.Tensor) -> None:
        super().reset(ids)
        self.cusum[ids] = 0.0
        self.alarm[ids] = False
        self.quiet[ids] = 0.0
        self.clean[ids] = math.inf


@dataclass
class ProbingCfg(ConformalCfg):
    safe_margin: float = 0.75  # probe only while the margin stays above this
    probe_depth: float = 0.2  # eps below the level during a probe
    probe_s: float = 1.0  # [s]
    every_s: float = 4.0  # [s] between probes
    accept: float = 0.5  # a clean probe moves the level this share of the depth down


class Probing(Conformal):
    """Short probes below the level, taken as evidence to relax.

    A probe plays level - depth for `probe_s`; aborted (back to the level) on any loss or a margin below
    `safe_margin`. A probe that ends clean lowers the level by `accept` x depth: evidence the passive tuner gathers
    only by relaxing at eta x target per step.
    """

    def __init__(self, n: int, device: torch.device | str, bounds: Bounds, cfg: ProbingCfg) -> None:
        super().__init__(n, device, bounds, cfg)
        self.cfg: ProbingCfg = cfg
        self.probe_left = torch.zeros(n, device=device)
        self.since_probe = torch.zeros(n, device=device)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        cfg, b = self.cfg, self.bounds
        probing = self.probe_left > 0
        loss = self.losses(s)
        abort = probing & ((loss > 0) | (s.margin < cfg.safe_margin))
        # a probe's own losses are the experiment's: they count, against the probed eps
        self.loss = loss
        self.update_level(s, loss, dt)
        self.probe_left = torch.where(
            abort, torch.zeros_like(self.probe_left), (self.probe_left - dt).clamp(min=0)
        )
        finished = probing & ~abort & (self.probe_left <= 0)
        self.level = torch.where(
            finished,
            (self.level - cfg.accept * cfg.probe_depth).clamp(b.eps_min, b.eps_max),
            self.level,
        )
        self.since_probe = torch.where(
            probing, torch.zeros_like(self.since_probe), self.since_probe + dt
        )
        start = (
            (~probing)
            & (self.since_probe >= cfg.every_s)
            & (s.margin > cfg.safe_margin)
            & (self.level > b.eps_min)
        )
        self.probe_left = torch.where(
            start, torch.full_like(self.probe_left, cfg.probe_s), self.probe_left
        )
        critical = s.margin < cfg.critical
        self.hold = torch.where(
            critical, torch.full_like(self.hold, cfg.hold_s), (self.hold - dt).clamp(min=0)
        )
        self.backstop = self.hold > 0
        probe_eps = (self.level - cfg.probe_depth * (self.probe_left > 0)).clamp(
            b.eps_min, b.eps_max
        )
        self.eps = torch.where(self.backstop, torch.full_like(self.level, b.eps_max), probe_eps)
        return self.eps

    def reset(self, ids: torch.Tensor) -> None:
        super().reset(ids)
        self.probe_left[ids] = 0.0
        self.since_probe[ids] = 0.0


@dataclass
class BinaryCfg:
    threshold_force: float = 0.3  # observed force / max_force that switches to eps_max
    near_miss: float = 0.5
    hold_s: float = 3.0


class Binary(Tuner):
    def __init__(self, n: int, device: torch.device | str, bounds: Bounds, cfg: BinaryCfg) -> None:
        super().__init__(n, device, bounds, bounds.eps_min)
        self.cfg = cfg
        self.hold = torch.zeros(n, device=device)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        fire = (s.force > self.cfg.threshold_force) | (s.margin < self.cfg.near_miss)
        self.hold = torch.where(
            fire, torch.full_like(self.hold, self.cfg.hold_s), (self.hold - dt).clamp(min=0)
        )
        self.backstop = fire
        self.eps = torch.where(self.hold > 0, self.bounds.eps_max, self.bounds.eps_min)
        return self.eps

    def reset(self, ids: torch.Tensor) -> None:
        self.eps[ids] = self.bounds.eps_min
        self.hold[ids] = 0.0


@dataclass
class BanditCfg:
    arms: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    window_s: float = 2.0  # [s] one pull
    c: float = 1.0  # exploration
    reward_scale: float = (
        1.0  # rewards divided by this before UCB (about the per-step reward's range)
    )


class Bandit(Tuner):
    """UCB1 per env over the arms.

    Each pull plays an arm for a window and scores its mean step reward. Arms are pulled once each first, the
    safest (largest eps) first.
    """

    def __init__(self, n: int, device: torch.device | str, bounds: Bounds, cfg: BanditCfg) -> None:
        super().__init__(n, device, bounds)
        self.cfg = cfg
        self.arms = torch.tensor(cfg.arms, device=device)
        k = len(cfg.arms)
        self.count = torch.zeros(n, k, device=device)
        self.mean = torch.zeros(n, k, device=device)
        self.arm = torch.full((n,), k - 1, dtype=torch.long, device=device)
        self.window = torch.zeros(n, device=device)
        self.acc = torch.zeros(n, device=device)
        self.eps = self.arms[self.arm].clone()

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        self.acc += s.reward / self.cfg.reward_scale * dt
        self.window += dt
        done = self.window >= self.cfg.window_s - 1e-6
        if done.any():
            rows = done.nonzero().flatten()
            arm = self.arm[rows]
            value = self.acc[rows] / self.window[rows]
            c = self.count[rows, arm] + 1
            self.count[rows, arm] = c
            self.mean[rows, arm] += (value - self.mean[rows, arm]) / c
            total = self.count[rows].sum(1, keepdim=True)
            ucb = self.mean[rows] + self.cfg.c * torch.sqrt(
                2 * torch.log(total.clamp(min=1)) / self.count[rows].clamp(min=1e-9)
            )
            untried = self.count[rows] == 0
            # untried arms first, from the largest eps down
            order = torch.arange(len(self.cfg.arms), device=ucb.device).float()
            ucb = torch.where(untried, 1e9 + order, ucb)
            self.arm[rows] = ucb.argmax(1)
            self.window[rows] = 0.0
            self.acc[rows] = 0.0
        self.eps = self.arms[self.arm]
        return self.eps

    def reset(self, ids: torch.Tensor) -> None:
        self.count[ids] = 0.0
        self.mean[ids] = 0.0
        self.arm[ids] = len(self.cfg.arms) - 1
        self.window[ids] = 0.0
        self.acc[ids] = 0.0
        self.eps[ids] = self.arms[-1]


@dataclass
class OracleCfg:
    margin: float = 0.0  # added to the true level


class Oracle(Tuner):
    """eps = the scenario's true level (set each step through `level`) + margin."""

    def __init__(
        self,
        n: int,
        device: torch.device | str,
        bounds: Bounds,
        cfg: OracleCfg | None = None,
    ) -> None:
        super().__init__(n, device, bounds)
        self.cfg = cfg or OracleCfg()
        self.level = torch.zeros(n, device=device)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        self.eps = (self.level + self.cfg.margin).clamp(self.bounds.eps_min, self.bounds.eps_max)
        return self.eps
