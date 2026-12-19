"""Online choice of the budget eps, one value per env, from per-step signals (plain torch, vectorized over envs).

Every tuner takes a `Signals` per control step and returns the eps the policy reads next.

- `Fixed`: one eps throughout.
- `Conformal`: eps <- clip(eps + eta (loss - target)), loss = observed force above the budget or a near miss
  (Lekeufack et al.'s conformal controller, ACI); violations push eps up, clean steps relax it by eta target.
  Below `critical` margin a backstop plays eps_max for `hold_s`. An optional `Trigger` also plays eps_max.
- `Binary` (GRAM-like): eps_min, or eps_max while the trigger holds.
- `Oracle`: the scenario's true level, set from outside.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class Signals:
    force: torch.Tensor  # (n,) observed external force / max_force
    margin: torch.Tensor  # (n,) 1 nominal, 0 at the fall limit
    eps: torch.Tensor  # (n,) the eps applied during the step (a family's: the acting member's)

    def __getitem__(self, ids: torch.Tensor) -> Signals:
        return Signals(self.force[ids], self.margin[ids], self.eps[ids])


@dataclass
class Bounds:
    eps_min: float = 0.0
    eps_max: float = 1.0


class Tuner:
    """Base: `step` returns the next eps, also kept in `eps`."""

    def __init__(self, n: int, device: torch.device | str, bounds: Bounds, start: float) -> None:
        self.bounds = bounds
        self.eps = torch.full((n,), start, device=device)
        self.backstop = torch.zeros(n, dtype=torch.bool, device=device)  # eps_max forced this step

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        raise NotImplementedError


class Fixed(Tuner):
    def __init__(self, n: int, device: torch.device | str, eps: float) -> None:
        super().__init__(n, device, Bounds(eps, eps), eps)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        return self.eps


@dataclass
class TriggerCfg:
    force: float = 0.3  # observed force / max_force (60 N) that fires
    near_miss: float = 0.5  # margin below this fires too
    hold_s: float = 3.0  # [s] eps_max is held this long after the last firing
    persist_s: float = 0.0  # [s] the force must stay above `force` this long first


class Trigger:
    def __init__(self, n: int, device: torch.device | str, cfg: TriggerCfg) -> None:
        self.cfg = cfg
        self.hold = torch.zeros(n, device=device)
        self.over_s = torch.zeros(n, device=device)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        """True where eps_max is held."""
        over = s.force > self.cfg.force
        self.over_s = torch.where(over, self.over_s + dt, 0.0)
        fire = (over & (self.over_s >= self.cfg.persist_s - 1e-6)) | (s.margin < self.cfg.near_miss)
        self.hold = torch.where(fire, self.cfg.hold_s, (self.hold - dt).clamp(min=0))
        return self.hold > 0


@dataclass
class ConformalCfg:
    eta: float = 0.02  # per step; clean steps relax eps by eta x target x 50 Hz = 0.05 per second
    target: float = 0.05  # long-run share of steps with a loss
    near_miss: float = 0.5  # margin below this is a loss
    critical: float = 0.25  # margin below this plays the backstop
    hold_s: float = 1.0  # [s] the backstop plays eps_max this long
    # loss when force > eps + slack: 2 N, above the observer's noise in sim
    force_slack: float = 0.01
    trigger: TriggerCfg | None = None


class Conformal(Tuner):
    """Only the conformal recursion moves the level; the backstop and the trigger raise eps above it.

    The loss is judged at the eps applied, so the long-run bound
    (1/T) sum(loss - target) <= (range + eta) / (eta T) holds as long as no step at eps_max is a
    loss; near misses and forces past eps_max break that, and the clamp then drops their raise.
    """

    def __init__(
        self, n: int, device: torch.device | str, bounds: Bounds, cfg: ConformalCfg
    ) -> None:
        super().__init__(n, device, bounds, bounds.eps_max)
        self.cfg = cfg
        self.level = self.eps.clone()
        self.hold = torch.zeros(n, device=device)  # [s] of backstop left
        self.loss = torch.zeros(n, device=device)
        self.trigger = None if cfg.trigger is None else Trigger(n, device, cfg.trigger)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        cfg, b = self.cfg, self.bounds
        self.loss = ((s.force > s.eps + cfg.force_slack) | (s.margin < cfg.near_miss)).float()
        self.level = (self.level + cfg.eta * (self.loss - cfg.target)).clamp(b.eps_min, b.eps_max)
        self.hold = torch.where(s.margin < cfg.critical, cfg.hold_s, (self.hold - dt).clamp(min=0))
        self.backstop = self.hold > 0
        if self.trigger is not None:
            self.backstop |= self.trigger.step(s, dt)
        self.eps = torch.where(self.backstop, b.eps_max, self.level)
        return self.eps


class Binary(Tuner):
    def __init__(self, n: int, device: torch.device | str, bounds: Bounds, cfg: TriggerCfg) -> None:
        super().__init__(n, device, bounds, bounds.eps_min)
        self.trigger = Trigger(n, device, cfg)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        self.backstop = self.trigger.step(s, dt)
        self.eps = torch.where(self.backstop, self.bounds.eps_max, self.bounds.eps_min)
        return self.eps


class Oracle(Tuner):
    """eps = the scenario's true level, which the caller sets in `level` before each step."""

    def __init__(self, n: int, device: torch.device | str, bounds: Bounds) -> None:
        super().__init__(n, device, bounds, bounds.eps_max)
        self.level = torch.zeros(n, device=device)

    def step(self, s: Signals, dt: float) -> torch.Tensor:
        self.eps = self.level.clamp(self.bounds.eps_min, self.bounds.eps_max)
        return self.eps


def family_member(
    member_eps: torch.Tensor,
    current: torch.Tensor | None,
    eps: torch.Tensor,
    hysteresis: float = 0.05,
) -> torch.Tensor:
    """Which of a family of fixed-eps policies (`member_eps` ascending) acts for a tuner's `eps`.

    The member of the smallest eps at or above it: at the start (`current` None) and up at once, down only once `eps`
    is `hysteresis` below the next lower member (or at 0 for member 0), so an eps jittering around one does not chatter.
    """
    target = torch.searchsorted(member_eps, eps - 1e-6).clamp(max=len(member_eps) - 1)
    if current is None:
        return target
    lower = member_eps[(current - 1).clamp(min=0)]
    down = (target < current) & (eps <= (lower - hysteresis).clamp(min=0.0))
    return torch.where((target > current) | down, target, current)
