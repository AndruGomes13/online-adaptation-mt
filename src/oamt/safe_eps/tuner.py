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
- `Hybrid`, `HybridProbing`: conformal (or probing) plus a fast over-force trigger that holds eps_max, optionally
  after `persist_s` of force (contributed by an independent review; the conformal bound is kept).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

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
    force_slack: float = (
        0.01  # loss when force > eps + slack: 2 N, above the observer's noise in sim
    )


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
    detector: bool = True  # CUSUM split of transients from persistent change
    floor: bool = True  # evidence-decaying floor after severe events
    cusum_k: float = 0.2  # drift allowance above the target rate
    cusum_h: float = 15.0  # alarm threshold: ~0.4 s of steady loss; a 0.3 s shove seen through the lag stays below
    debt_cap: float = 0.3  # largest deferred raise of eps; losses beyond it raise eps at once
    severe: float = 0.25  # margin below this is a severe event
    severe_force_s: float = (
        0.1  # [s] of force above eps_max in a row is one too (a lone glitch is not)
    )
    floor_tau_s: float = 20.0  # [s] of clean time in a state bin to decay the floor by e
    speed_bins: tuple[float, ...] = (0.3, 0.8)  # [m/s] commanded speed edges
    slip_bins: tuple[float, ...] = (
        0.3,
    )  # [m/s] stance slip edges: slipping, not normal stance motion
    slip_tau_s: float = 1.0  # [s] low-pass of the slip before binning
    slip_hysteresis: float = (
        0.05  # [m/s] the bin changes only this far past an edge (a Schmitt trigger)
    )


class RareEvent(Conformal):
    """`Conformal` with a transient/persistent split and a rare-event floor; either can be off for the ablation.

    Split: S <- max(0, S + loss - target - k); S > h is an alarm (a persistent change). Outside an alarm a loss does
    not raise the level: its eta goes to a debt instead, and clean steps pay the debt (eta target each) before they
    relax the level. An alarm moves the whole debt into the level at once; a debt past `debt_cap` spills into the level.
    So level + debt moves exactly as the plain conformal level would, and its long-run bound holds with the debt cap
    added: (1/T) sum(loss - target) <= (range + eta + debt_cap) / (eta T).
    Floor: a severe event (margin below `severe`, or force above eps_max for `severe_force_s`) sets the floor to
    eps_max in every state bin and zeroes their clean time; each clean step (no loss) adds dt to its bin's clean time
    E_b, and the floor in bin b is eps_max exp(-E_b / tau). The floor only raises eps, so the bound still holds.
    """

    def __init__(
        self, n: int, device: torch.device | str, bounds: Bounds, cfg: RareEventCfg
    ) -> None:
        super().__init__(n, device, bounds, cfg)
        self.cfg: RareEventCfg = cfg
        self.cusum = torch.zeros(n, device=device)
        self.alarm = torch.zeros(n, dtype=torch.bool, device=device)
        self.debt = torch.zeros(n, device=device)
        self.over_s = torch.zeros(n, device=device)  # [s] of force above eps_max in a row
        num_bins = (len(cfg.speed_bins) + 1) * (len(cfg.slip_bins) + 1)
        # [s] of clean time per bin since the last severe event
        self.clean = torch.full((n, num_bins), math.inf, device=device)
        self.bin = torch.zeros(n, dtype=torch.long, device=device)
        self.slip = torch.zeros(n, device=device)  # low-passed
        self.slip_bin = torch.zeros(n, dtype=torch.long, device=device)
        inf = torch.tensor([math.inf], device=device)
        edges = torch.tensor(cfg.slip_bins, device=device)
        self.slip_up = torch.cat([edges + cfg.slip_hysteresis, inf])  # leave bin b upward past this
        self.slip_down = torch.cat(
            [-inf, edges - cfg.slip_hysteresis]
        )  # leave bin b downward below this

    def state_bin(self, s: Signals) -> torch.Tensor:
        """Bin of the commanded speed and of the low-passed slip (sticky: `update_slip_bin`)."""
        speed = torch.bucketize(
            s.speed_cmd, torch.tensor(self.cfg.speed_bins, device=s.speed_cmd.device)
        )
        return speed * (len(self.cfg.slip_bins) + 1) + self.slip_bin

    def update_slip_bin(self, slip: torch.Tensor, dt: float) -> None:
        self.slip += min(dt / self.cfg.slip_tau_s, 1.0) * (slip - self.slip)
        target = torch.bucketize(self.slip, self.slip_up[:-1])
        up = self.slip > self.slip_up[self.slip_bin]
        down = self.slip < self.slip_down[self.slip_bin]
        self.slip_bin = torch.where(up | down, target, self.slip_bin)

    def update_level(self, s: Signals, loss: torch.Tensor, dt: float) -> None:
        cfg, b = self.cfg, self.bounds
        if not cfg.detector:
            super().update_level(s, loss, dt)
        else:
            self.cusum = (self.cusum + loss - cfg.target - cfg.cusum_k).clamp(min=0.0)
            self.alarm = self.cusum > cfg.cusum_h
            # every step adds eta (loss - target) to level + debt, as the plain update adds it to the level
            change = cfg.eta * (loss - cfg.target)
            deferred = ~self.alarm & (change > 0)
            paying = (change < 0) & (self.debt > 0)
            debt = torch.where(deferred, self.debt + change, self.debt)
            debt = torch.where(paying, (debt + change).clamp(min=0.0), debt)
            # what the level gets: the change not deferred or paid, the whole debt on an alarm, a spill past the cap
            level_change = torch.where(deferred | paying, torch.zeros_like(change), change)
            level_change = level_change + torch.where(
                paying, (self.debt + change).clamp(max=0.0), 0.0
            )
            level_change = level_change + torch.where(self.alarm, debt, 0.0)
            debt = torch.where(self.alarm, torch.zeros_like(debt), debt)
            spill = (debt - cfg.debt_cap).clamp(min=0.0)
            self.debt = debt - spill
            self.level = (self.level + level_change + spill).clamp(b.eps_min, b.eps_max)
        if cfg.floor:
            self.update_slip_bin(s.slip, dt)
            self.bin = self.state_bin(s)
            self.over_s = torch.where(
                s.force > b.eps_max, self.over_s + dt, torch.zeros_like(self.over_s)
            )
            severe = (s.margin < cfg.severe) | (self.over_s >= cfg.severe_force_s - 1e-6)
            self.clean[severe] = 0.0
            rows = torch.arange(len(self.bin), device=self.bin.device)
            self.clean[rows, self.bin] += dt * ((loss == 0) & ~severe)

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
        self.debt[ids] = 0.0
        self.over_s[ids] = 0.0
        self.slip[ids] = 0.0
        self.slip_bin[ids] = 0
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


class Bandit(Tuner):
    """Empirical-Bernstein UCB per env over the arms (as Zeng & Dixit), on each window's mean step reward.

    UCB = mean + sqrt(2 var ln t / n) + 3 R ln t / n, R the range of all window values seen so far, so the bonus
    scales with the rewards whatever their units. A window scores its reward per step over its full length; a fall
    (`reset`) scores the open window below the worst value seen, as a truncated episodic return would. Arms are
    pulled once each first, the largest eps first. The statistics persist across resets.
    """

    def __init__(self, n: int, device: torch.device | str, bounds: Bounds, cfg: BanditCfg) -> None:
        super().__init__(n, device, bounds)
        self.cfg = cfg
        self.arms = torch.tensor(cfg.arms, device=device)
        k = len(cfg.arms)
        self.count = torch.zeros(n, k, device=device)
        self.mean = torch.zeros(n, k, device=device)
        self.m2 = torch.zeros(n, k, device=device)  # sum of squared deviations (Welford)
        self.low = torch.full((n,), math.inf, device=device)
        self.high = torch.full((n,), -math.inf, device=device)
        self.arm = torch.full((n,), k - 1, dtype=torch.long, device=device)
        self.window = torch.zeros(n, device=device)
        self.acc = torch.zeros(n, device=device)
        self.eps = self.arms[self.arm].clone()

    def ucb(self, rows: torch.Tensor) -> torch.Tensor:
        count = self.count[rows]
        n_ = count.clamp(min=1.0)
        log_t = torch.log(count.sum(1, keepdim=True).clamp(min=2.0))
        var = self.m2[rows] / n_
        spread = (self.high[rows] - self.low[rows]).clamp(min=1e-9).unsqueeze(1)
        bonus = torch.sqrt(2 * var * log_t / n_) + 3 * spread * log_t / n_
        order = torch.arange(len(self.cfg.arms), device=count.device).float()
        return torch.where(count == 0, 1e9 + order, self.mean[rows] + bonus)

    def score(self, rows: torch.Tensor, value: torch.Tensor, fell: bool = False) -> None:
        arm = self.arm[rows]
        if not fell:  # the range comes from fall-free windows only, so fall scores cannot compound
            self.low[rows] = torch.minimum(self.low[rows], value)
            self.high[rows] = torch.maximum(self.high[rows], value)
        c = self.count[rows, arm] + 1
        delta = value - self.mean[rows, arm]
        self.count[rows, arm] = c
        self.mean[rows, arm] += delta / c
        self.m2[rows, arm] += delta * (value - self.mean[rows, arm])
        self.arm[rows] = self.ucb(rows).argmax(1)
        self.window[rows] = 0.0
        self.acc[rows] = 0.0

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        self.dt = dt
        self.acc += s.reward
        self.window += dt
        done = self.window >= self.cfg.window_s - 1e-6
        if done.any():
            rows = done.nonzero().flatten()
            # the window's reward per step over its full length
            self.score(rows, self.acc[rows] / (self.cfg.window_s / dt))
        self.eps = self.arms[self.arm]
        return self.eps

    def reset(self, ids: torch.Tensor) -> None:
        """A fall: its window scores below the worst value seen (or its reward per step minus 1 before any)."""
        spread = (self.high[ids] - self.low[ids]).nan_to_num(0.0, posinf=0.0, neginf=0.0)
        fallback = self.acc[ids] / (self.cfg.window_s / getattr(self, "dt", 0.02)) - 1.0
        value = torch.where(self.low[ids].isfinite(), self.low[ids] - spread - 1e-6, fallback)
        self.score(ids, value, fell=True)
        self.eps[ids] = self.arms[self.arm[ids]]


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


@dataclass
class TriggerCfg:
    """A fast over-force trigger (the binary switch's), held for `hold_s`; `persist_s` of force first."""

    force: float = 0.3  # share of max force (60 N)
    near_miss: float = 0.5
    hold_s: float = 3.0
    persist_s: float = 0.0


class Trigger:
    def __init__(self, n: int, device: torch.device | str, cfg: TriggerCfg) -> None:
        self.cfg = cfg
        self.hold = torch.zeros(n, device=device)
        self.over_s = torch.zeros(n, device=device)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        """True where eps_max is held."""
        over = s.force > self.cfg.force
        self.over_s = torch.where(over, self.over_s + dt, torch.zeros_like(self.over_s))
        fire = (over & (self.over_s >= self.cfg.persist_s - 1e-6)) | (s.margin < self.cfg.near_miss)
        self.hold = torch.where(
            fire, torch.full_like(self.hold, self.cfg.hold_s), (self.hold - dt).clamp(min=0)
        )
        return self.hold > 0

    def reset(self, ids: torch.Tensor) -> None:
        self.hold[ids] = 0.0
        self.over_s[ids] = 0.0


@dataclass
class HybridCfg(ConformalCfg):
    trigger: TriggerCfg = field(default_factory=TriggerCfg)


class Hybrid(Conformal):
    """Conformal, overridden by eps_max while a fast over-force trigger holds (contributed by an independent review).

    The conformal level keeps its own recursion and the loss is judged at the applied eps, so the bound holds.
    """

    def __init__(self, n: int, device: torch.device | str, bounds: Bounds, cfg: HybridCfg) -> None:
        super().__init__(n, device, bounds, cfg)
        self.trigger = Trigger(n, device, cfg.trigger)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        super().step(s, dt)
        on = self.trigger.step(s, dt)
        self.eps = torch.where(on, torch.full_like(self.eps, self.bounds.eps_max), self.eps)
        self.backstop = self.backstop | on
        return self.eps

    def reset(self, ids: torch.Tensor) -> None:
        super().reset(ids)
        self.trigger.reset(ids)


@dataclass
class HybridProbingCfg(ProbingCfg):
    trigger: TriggerCfg = field(default_factory=TriggerCfg)


class HybridProbing(Probing):
    """Probing plus the same trigger, which also ends a probe."""

    def __init__(
        self, n: int, device: torch.device | str, bounds: Bounds, cfg: HybridProbingCfg
    ) -> None:
        super().__init__(n, device, bounds, cfg)
        self.trigger = Trigger(n, device, cfg.trigger)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        super().step(s, dt)
        on = self.trigger.step(s, dt)
        self.probe_left = torch.where(on, torch.zeros_like(self.probe_left), self.probe_left)
        self.eps = torch.where(on, torch.full_like(self.eps, self.bounds.eps_max), self.eps)
        self.backstop = self.backstop | on
        return self.eps

    def reset(self, ids: torch.Tensor) -> None:
        super().reset(ids)
        self.trigger.reset(ids)
