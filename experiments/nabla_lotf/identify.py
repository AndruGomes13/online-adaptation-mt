"""Fit the simulator's ground to a short log by replaying it under many candidate grounds (cross-entropy method)."""

import torch
from sim import NOMINAL, Sim

LO = (0.03, 0.02, 0.1, -40.0, 0.0)
HI = (1.2, 0.25, 2.0, 120.0, 6000.0)


def windows(sim, log, k):
    """Start states and the `k` actions and states that follow, for every stretch of the log without a reset."""
    t = {n: torch.as_tensor(x, dtype=torch.float32, device=sim.device) for n, x in log.items() if n != "fresh"}
    fresh = log["fresh"]
    i = torch.tensor(
        [i for i in range(1, len(fresh) - k) if not fresh[i : i + k + 1].any()], device=sim.device
    )
    pos = sim.feet(t["qpos"])
    start = dict(qpos=t["qpos"][i], qvel=t["qvel"][i], foot_pos=pos[i], foot_vel=(pos[i] - pos[i - 1]) / 0.02)
    start["warm"] = torch.zeros_like(start["qvel"])
    j = i[:, None] + torch.arange(k, device=sim.device)
    return start, t["act"][j], t["qpos"][j + 1], t["qvel"][j + 1]


def replay_error(sim, data, ground):
    """Mean error of each candidate ground (C, 5) over the windows; robust to a few bad ones."""
    start, act, qpos, qvel = data
    c, w = len(ground), len(act)
    s = {k: v.repeat(c, *[1] * (v.dim() - 1)) for k, v in start.items()}
    g = ground.repeat_interleave(w, 0)
    scale = torch.tensor([0.1] * 3 + [0.3] * 3 + [1.0] * 12, device=sim.device)
    err = 0.0
    for t in range(act.shape[1]):
        s = sim.physics(s, sim.q0 + 0.5 * act[:, t].repeat(c, 1), g)
        e = ((s["qvel"] - qvel[:, t].repeat(c, 1)) / scale).square().mean(1)
        e = e + ((s["qpos"][:, 7:] - qpos[:, t, 7:].repeat(c, 1)) / 0.03).square().mean(1)
        e = e + ((s["qpos"][:, 2] - qpos[:, t, 2].repeat(c)) / 0.01).square()
        err = err + torch.log1p(e.nan_to_num(1e6))
    return err.view(c, w).mean(1) / act.shape[1]


@torch.no_grad()
def identify(sim: Sim, log, k=10, n_windows=96, candidates=128, rounds=12):
    """The fitted ground's mean and spread, and the replay error of the nominal and the fitted ground."""
    data = windows(sim, log, k)
    pick = torch.linspace(0, len(data[1]) - 1, min(n_windows, len(data[1])), device=sim.device).long()
    data = ({n: x[pick] for n, x in data[0].items()}, *(x[pick] for x in data[1:]))
    lo, hi = (torch.tensor(x, device=sim.device) for x in (LO, HI))
    log_dims = torch.tensor([True, True, True, False, False], device=sim.device)
    enc = lambda g: torch.where(log_dims, (g.clamp(min=1e-9) / lo.clamp(min=1e-9)).log() / (hi / lo.clamp(min=1e-9)).log(), (g - lo) / (hi - lo))  # noqa: E731,E501
    dec = lambda x: torch.where(log_dims, lo.clamp(min=1e-9) * (hi / lo.clamp(min=1e-9)) ** x, lo + (hi - lo) * x)  # noqa: E731,E501
    mean, std = torch.full((5,), 0.5, device=sim.device), torch.full((5,), 0.4, device=sim.device)
    for _ in range(rounds):
        x = (mean + std * torch.randn(candidates, 5, device=sim.device)).clamp(0, 1)
        e = replay_error(sim, data, dec(x))
        best = x[e.argsort()[:12]]
        mean, std = best.mean(0), best.std(0) + 0.005
    fit = dec(mean)
    nominal = torch.tensor(NOMINAL, device=sim.device)
    e = replay_error(sim, data, torch.stack([nominal, fit]))
    return fit, dec((mean + std).clamp(0, 1)) - fit, e.tolist()
