"""Tuners that set eps online, closed loop, over scenarios of changing disturbance and ground.

    uv run experiments/safe_eps/scenarios.py out_dir <cond>/model_1499.pt --set moderate --physics ovphysx \
        --extra robust=<fix100>/model_1499.pt@1.0
    uv run experiments/safe_eps/scenarios.py out_dir --set all --physics ovphysx \
        --family fix0=<fix000>/model_1499.pt@0.0 --family fix025=<fix025>/model_1499.pt@0.25 ...

Every (scenario, tuner) gets `--replicas` robots walking straight ahead at 0.7 m/s; a fall ends a robot's run. Per
robot: falls, tracking, mean eps, the rate of steps whose true force exceeded the budget eps x max_force, near
misses, the backstop's share, energy, re-tightening after each step up of the disturbance, false tightenings and eps
oscillations in calm stretches. Writes `runs.csv` (one row per robot), `events.csv` (one row per step-up event) and
`traces.csv` (every 5th step of the first two robots per pair).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import NamedTuple, cast

import cyclopts
import torch
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
from common import commit, parse_policy, write_csv  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli.eval import load_policy, task_cfgs  # noqa: E402
from oamt.safe_eps import tuner as tn  # noqa: E402
from oamt.safe_eps.disturbance import EpsilonCommand  # noqa: E402
from oamt.safe_eps.lane import START, segment_at  # noqa: E402
from oamt.safe_eps.signals import RobotSignals  # noqa: E402

app = cyclopts.App(help=__doc__)
SPEED = 0.7  # [m/s]
RARE_FORCE = 1.25  # share of max force of an injected severe shove: past the whole budget
RARE_S = 0.3  # [s] of an injected shove
FALSE_S = 0.1  # [s] of a fake observer spike


@dataclass
class Scenario:
    duration: float  # [s]
    # (from t [s], push level, payload [N] straight down); the push process runs at the level, as in training
    schedule: list[tuple[float, float, float]] = field(default_factory=lambda: [(0.0, 0.0, 0.0)])
    lane: bool = False  # walk the regime lane instead of flat ground
    rare_rate: float = 0.0  # [1/s] Poisson rate of injected severe shoves
    false_rate: float = 0.0  # [1/s] of fake observer spikes (no force)
    # a severe shove whenever the applied eps stayed below 0.3 for 2 s (10 s apart)
    exploit: bool = False


class Block(NamedTuple):
    """`replicas` robots of one scenario and tuner (or extra policy)."""

    scenario: str
    tuner: str
    path: str  # the policy acting; "" for the tuned envs in family mode
    eps: float | None  # an extra policy's fixed eps; None where a tuner sets it


SCENARIOS = {
    "calm": Scenario(60.0),
    "push_train": Scenario(60.0, [(0.0, 0.0, 0.0), (15.0, 0.8, 0.0), (30.0, 0.0, 0.0)]),
    "payload": Scenario(60.0, [(0.0, 0.0, 0.0), (15.0, 0.0, 100.0), (35.0, 0.0, 0.0)]),
    "steps": Scenario(
        60.0,
        [(0.0, 0.0, 0.0), (10.0, 0.5, 0.0), (25.0, 0.0, 0.0), (35.0, 1.0, 0.0), (45.0, 0.25, 0.0)],
    ),
    "relax": Scenario(90.0, [(0.0, 0.25, 0.0)]),
    "rare_60": Scenario(120.0, rare_rate=1 / 60),
    "rare_20": Scenario(120.0, rare_rate=1 / 20),
    "rare_8": Scenario(120.0, rare_rate=1 / 8),
    "false_alarm": Scenario(120.0, false_rate=1 / 10),
    "exploit": Scenario(120.0, exploit=True),
    # long stretches at the top of the budget and past it, a heavy payload
    "hard_steps": Scenario(
        80.0,
        [(0.0, 0.0, 0.0), (15.0, 1.0, 0.0), (35.0, 0.0, 0.0), (50.0, 1.25, 0.0), (60.0, 0.0, 0.0)],
    ),
    "hard_push": Scenario(60.0, [(0.0, 0.0, 0.0), (10.0, 0.75, 0.0), (40.0, 0.0, 0.0)]),
    "hard_payload": Scenario(60.0, [(0.0, 0.25, 0.0), (15.0, 0.25, 150.0), (40.0, 0.25, 0.0)]),
    "terrain": Scenario(70.0, lane=True),
    "terrain_push": Scenario(70.0, [(0.0, 0.3, 0.0)], lane=True),
}
SETS = {
    "moderate": ["calm", "push_train", "payload", "steps", "relax"],
    "rare": ["rare_60", "rare_20", "rare_8", "false_alarm", "exploit"],
    "hard": ["hard_steps", "hard_push", "hard_payload"],
    "lane": ["terrain", "terrain_push"],
}
SETS["all"] = SETS["moderate"] + SETS["rare"] + SETS["hard"]

BOUNDS = tn.Bounds()
CONFORMAL = tn.ConformalCfg()  # also sets the deadband and near miss of the reported loss
TUNERS = {
    **{f"fixed{e:.2f}": partial(tn.Fixed, eps=e) for e in (0.0, 0.25, 0.5, 0.75, 1.0)},
    "conformal": partial(tn.Conformal, bounds=BOUNDS, cfg=CONFORMAL),
    "conformal_trigger": partial(
        tn.Conformal, bounds=BOUNDS, cfg=tn.ConformalCfg(trigger=tn.TriggerCfg())
    ),
    "conformal_persist": partial(
        tn.Conformal, bounds=BOUNDS, cfg=tn.ConformalCfg(trigger=tn.TriggerCfg(persist_s=0.16))
    ),
    "binary": partial(tn.Binary, bounds=BOUNDS, cfg=tn.TriggerCfg()),
    "oracle": partial(tn.Oracle, bounds=BOUNDS),
}


@app.default
@torch.inference_mode()
def main(
    output: Path,
    policy: Path | None = None,
    *,
    set_: str = "moderate",
    scenarios: tuple[str, ...] = (),
    tuners: tuple[str, ...] = (),
    extra: tuple[str, ...] = (),
    family: tuple[str, ...] = (),
    replicas: int = 24,
    force_noise: float = 0.0,
    seed: int = 0,
    physics: str | None = None,
    device: str = "cuda:0",
) -> None:
    """Run every tuner (and `extra` policies) on the scenarios of `set_`.

    Args:
        output: Directory for the CSVs.
        policy: The eps-conditioned checkpoint the tuners drive (or give `family`).
        set_: The scenarios: moderate, rare, hard, all (the three), lane.
        scenarios: Instead of the set's scenarios.
        tuners: Only these tuners (default: all of `TUNERS`).
        extra: `label=path@eps`: another policy reading a fixed eps, run on the same scenarios.
        family: `label=path@eps`, one per trained eps: then the tuners drive this family instead of `policy`, each
            step acting with the member `tuner.family_member` picks (its eps the budget then applied).
        replicas: Robots per (scenario, tuner).
        force_noise: [N] std of Gaussian noise on the measured contact force, per axis and step.
        seed: Seed.
        physics: Backend preset.
        device: Simulation device.
    """
    tuner_names = list(tuners) or list(TUNERS)
    names = list(scenarios) or SETS[set_]
    lane = SCENARIOS[names[0]].lane
    if any(SCENARIOS[s].lane != lane for s in names):
        raise ValueError("lane and flat scenarios need separate runs")
    if (policy is None) == (not family):
        raise ValueError("give either the conditioned policy or a family")
    blocks: list[Block] = []
    for s in names:
        blocks += [Block(s, label, str(policy or ""), None) for label in tuner_names]
        blocks += [Block(s, label, path, e) for label, path, e in map(parse_policy, extra)]
    task = "Oamt-Eps-Eval-Lane-AnymalD" if lane else "Oamt-Eps-Eval-Flat-AnymalD"
    env_cfg, agent_cfg = task_cfgs(task, physics, device, ())
    env_cfg.scene.num_envs = len(blocks) * replicas
    env_cfg.episode_length_s = max(SCENARIOS[s].duration for s in names) + 1.0
    env_cfg.seed = seed
    command = env_cfg.commands.base_velocity
    command.ranges.lin_vel_x = (SPEED, SPEED)
    command.ranges.lin_vel_y = (0.0, 0.0)
    command.ranges.heading = (0.0, 0.0)
    command.rel_standing_envs = 0.0
    command.rel_heading_envs = 1.0
    command.resampling_time_range = (1.0e9, 1.0e9)
    command.debug_vis = False
    env_cfg.events.reset_base.params["pose_range"] = {}
    env_cfg.events.reset_base.params["velocity_range"] = {}
    with launch_simulation(env_cfg, {"device": device}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        base = cast(ManagerBasedRLEnv, env.unwrapped)
        n, dev, dt = base.num_envs, base.device, base.step_dt
        ar = torch.arange(n, device=dev)
        block_of = ar // replicas
        term = cast(EpsilonCommand, base.command_manager.get_term("eps"))
        f_max = term.cfg.max_force
        term.eps_fixed = torch.tensor(
            [1.0 if b.eps is None else b.eps for b in blocks], device=dev
        )[block_of]
        term.level_fixed = torch.zeros(n, device=dev)
        tuned = torch.tensor([b.eps is None for b in blocks], device=dev)[block_of]
        members = sorted((e, path) for _, path, e in map(parse_policy, family))
        fam_eps = torch.tensor([e for e, _ in members], device=dev)
        fam_policies = [load_policy(env, path, device) for _, path in members]
        # in family mode the tuned envs act with the family instead of `policy`
        paths = sorted({b.path for b in blocks if b.path})
        loaded = {p: load_policy(env, p, device) for p in paths}
        policy_masks = [
            (p, torch.tensor([b.path == p for b in blocks], device=dev)[block_of]) for p in paths
        ]
        active: list[tuple[tn.Tuner, torch.Tensor]] = []
        for label in tuner_names:
            idx = torch.tensor([i for i, b in enumerate(blocks) if b.tuner == label], device=dev)
            env_idx = (idx.unsqueeze(1) * replicas + torch.arange(replicas, device=dev)).flatten()
            active.append((TUNERS[label](env_idx.numel(), device), env_idx))
        # per-env scenario tables
        scen_of = [blocks[b].scenario for b in block_of.tolist()]

        def per_env(name: str) -> torch.Tensor:
            return torch.tensor([float(getattr(SCENARIOS[s], name)) for s in scen_of], device=dev)

        duration, rare_rate, false_rate, exploit = map(
            per_env, ("duration", "rare_rate", "false_rate", "exploit")
        )
        exploit = exploit.bool()
        max_entries = max(len(SCENARIOS[s].schedule) for s in names)
        sched_t = torch.full((n, max_entries), math.inf, device=dev)
        sched_level = torch.zeros(n, max_entries, device=dev)
        sched_payload = torch.zeros(n, max_entries, device=dev)
        for i, s in enumerate(scen_of):
            for j, (t0, level, payload) in enumerate(SCENARIOS[s].schedule):
                sched_t[i, j], sched_level[i, j], sched_payload[i, j] = t0, level, payload

        torch.manual_seed(seed)
        env.reset()
        obs = env.get_observations()
        signals = RobotSignals(base)
        if force_noise > 0:
            clean = signals.contact_force
            signals.contact_force = lambda: clean() + force_noise * torch.randn(n, 3, device=dev)  # ty: ignore[invalid-assignment]
        robot = base.scene["robot"]
        cmd_term = base.command_manager.get_term("base_velocity")
        eps = term.eps_fixed.clone()
        for tuner, idx in active:
            eps[idx] = tuner.eps
        term.set_eps(eps)
        fam_k = tn.family_member(fam_eps, None, eps) if members else None
        # injected events
        rare_next = torch.empty(n, device=dev).exponential_(1.0) / rare_rate.clamp(min=1e-9)
        false_next = torch.empty(n, device=dev).exponential_(1.0) / false_rate.clamp(min=1e-9)
        inj_left = torch.zeros(n, device=dev)
        inj_force = torch.zeros(n, 3, device=dev)
        spike_left = torch.zeros(n, device=dev)
        low_s = torch.zeros(n, device=dev)
        exploit_cool = torch.zeros(n, device=dev)
        # per-env accumulators
        acc = {
            k: torch.zeros(n, device=dev)
            for k in (
                "steps", "eps", "lin", "exceed", "obs_loss", "near", "backstop", "over_cons", "energy", "dist",
                "calm_s", "false_tight", "osc", "need", "exceed_big",
            )
        }  # fmt: skip
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        fell = torch.zeros(n, dtype=torch.bool, device=dev)
        fall_t = torch.full((n,), math.nan, device=dev)
        calm_low = torch.ones(n, device=dev)
        armed = torch.ones(n, dtype=torch.bool, device=dev)
        last_ext = eps.clone()
        # eps can only move away from where it starts: down from the top, up from the bottom
        direction = torch.where(eps > 0.5, -1.0, 1.0)
        # the requirement at the start: a scenario that starts with pushes opens no event
        need_prev = sched_level[:, 0] + sched_payload[:, 0] / f_max
        # the open step-up event per env: start, need, first time eps >= need - 0.05, peak eps, injected or scheduled
        ev_t0 = torch.full((n,), math.nan, device=dev)
        ev_need = torch.zeros(n, device=dev)
        ev_hit = torch.full((n,), math.nan, device=dev)
        ev_peak = torch.zeros(n, device=dev)
        ev_injected = torch.zeros(n, dtype=torch.bool, device=dev)
        events: list[dict[str, object]] = []
        traces: list[dict[str, object]] = []
        trace_mask = (ar % replicas) < 2
        x0 = robot.data.root_pos_w.torch[:, 0].clone()
        x_last = torch.full((n,), START, device=dev)
        t_relax = torch.full((n,), math.nan, device=dev)  # first time eps <= need + 0.1
        # [s] since the requirement was last above 0
        since_need = torch.full((n,), 1.0e9, device=dev)

        def close_events(ids: torch.Tensor) -> None:
            for i in ids.tolist():
                if not math.isnan(ev_t0[i].item()):
                    events.append(
                        {
                            "scenario": scen_of[i], "tuner": blocks[int(block_of[i])].tuner, "env": i,
                            "kind": "injected" if ev_injected[i] else "schedule", "t0": ev_t0[i].item(),
                            "need": ev_need[i].item(), "retighten_s": ev_hit[i].item() - ev_t0[i].item(),
                            "peak_eps": ev_peak[i].item(), "fell_after": bool(fell[i]),
                        }
                    )  # fmt: skip
            ev_t0[ids] = math.nan

        step = 0
        while alive.any():
            t = base.episode_length_buf.float() * dt
            entry = (sched_t <= t.unsqueeze(1)).sum(1).clamp(min=1) - 1
            level = sched_level[ar, entry]
            payload = sched_payload[ar, entry]
            term.set_level(level)
            # injections
            rare_start = alive & (t >= rare_next) & (inj_left <= 0)
            exploit_start = alive & exploit & (low_s >= 2.0) & (exploit_cool <= 0) & (inj_left <= 0)
            start = rare_start | exploit_start
            if start.any():
                angle = 2 * math.pi * torch.rand(n, device=dev)
                direction3 = torch.stack([angle.cos(), angle.sin(), torch.zeros_like(angle)], 1)
                inj_force = torch.where(
                    start.unsqueeze(1), direction3 * (RARE_FORCE * f_max), inj_force
                )
                inj_left = torch.where(start, RARE_S, inj_left)
                rare_next = torch.where(
                    rare_start,
                    t + torch.empty(n, device=dev).exponential_(1.0) / rare_rate.clamp(min=1e-9),
                    rare_next,
                )
                exploit_cool = torch.where(exploit_start, 10.0, exploit_cool)
            spike_start = alive & (t >= false_next)
            spike_left = torch.where(spike_start, FALSE_S, spike_left)
            false_next = torch.where(
                spike_start,
                t + torch.empty(n, device=dev).exponential_(1.0) / false_rate.clamp(min=1e-9),
                false_next,
            )
            injecting = inj_left > 0
            extra_f = inj_force * injecting.unsqueeze(1)
            extra_f[:, 2] -= payload
            term.extra_force_w[:] = extra_f
            term.write_wrench(add=False)  # the new level and payload act from this step on
            # the requirement now: the push level plus the payload (what the oracle plays), plus an injected shove
            need = level + payload / f_max
            need_now = need + RARE_FORCE * injecting
            for tuner, idx in active:
                if isinstance(tuner, tn.Oracle):  # it plays the requirement in this very step
                    tuner.level = need[idx]
                    term.eps[idx] = need[idx].clamp(BOUNDS.eps_min, BOUNDS.eps_max)
            opened = alive & (need_now > need_prev + 0.1)
            if opened.any():
                close_events(opened.nonzero().flatten())
                ev_t0 = torch.where(opened, t, ev_t0)
                # a requirement past eps_max counts as met at eps_max
                ev_need = torch.where(opened, need_now.clamp(max=BOUNDS.eps_max), ev_need)
                ev_hit = torch.where(opened, math.nan, ev_hit)
                ev_peak = torch.where(opened, term.eps, ev_peak)
                ev_injected = torch.where(opened, injecting, ev_injected)
            need_prev = need_now
            # act
            if fam_k is not None:
                fam_k = tn.family_member(fam_eps, fam_k, term.eps)
                term.eps[:] = torch.where(tuned, fam_eps[fam_k], term.eps)
            obs["policy"][:, -1] = term.eps
            actions = torch.zeros(n, base.action_manager.total_action_dim, device=dev)
            for p, mask in policy_masks:
                if mask.any():
                    actions[mask] = loaded[p](obs[mask])
            for j, member in enumerate(fam_policies):
                mask = tuned & (fam_k == j)
                if mask.any():
                    actions[mask] = member(obs[mask])
            true_f = term.applied_force_w.clone()
            cmd = cmd_term.command.clone()
            obs, _, dones, extras = env.step(actions)
            dones = dones.bool()
            signals.update(dones.nonzero().flatten())
            data = robot.data
            going = alive & ~dones
            # falls end a robot's run; so does the end of its scenario
            new_fall = alive & dones & ~extras["time_outs"].bool()
            fell |= new_fall
            fall_t = torch.where(new_fall, t + dt, fall_t)
            force_obs = signals.force_hat.norm(dim=1) / f_max + (spike_left > 0) * 1.0
            applied = term.eps.clone()
            sig = tn.Signals(force=force_obs, margin=signals.margin, eps=applied)
            new_eps = term.eps_fixed.clone()
            backstop = torch.zeros(n, dtype=torch.bool, device=dev)
            for tuner, idx in active:
                new_eps[idx] = tuner.step(sig[idx], dt)
                backstop[idx] = tuner.backstop
            term.set_eps(new_eps)
            # metrics of the step just taken, judged against the eps applied during it:
            # above the budget by more than the tuner's 2 N deadband, and by more than 20 N
            exceed = true_f.norm(dim=1) > (applied + CONFORMAL.force_slack) * f_max
            exceed_big = true_f.norm(dim=1) > (applied + 0.1) * f_max
            obs_loss = (force_obs > applied + CONFORMAL.force_slack) | (
                signals.margin < CONFORMAL.near_miss
            )
            # calm: no disturbance now nor in the last 3 s (a rise right after a real one is a reaction, not false)
            since_need = torch.where(need_now > 0, 0.0, since_need + dt)
            calm = (since_need >= 3.0) & (t > 5.0)
            g = going.float()
            acc["steps"] += g
            acc["eps"] += g * applied
            acc["need"] += g * need_now
            acc["lin"] += g * (cmd[:, :2] - data.root_lin_vel_b.torch[:, :2]).norm(dim=1)
            # mechanical joint power and the planar path, for the cost of transport
            acc["energy"] += (
                g * (data.applied_torque.torch * data.joint_vel.torch).abs().sum(1) * dt
            )
            acc["dist"] += g * data.root_lin_vel_w.torch[:, :2].norm(dim=1) * dt
            acc["exceed"] += g * exceed
            acc["exceed_big"] += g * exceed_big
            t_relax = torch.where(going & t_relax.isnan() & (applied <= need_now + 0.1), t, t_relax)
            x_last = torch.where(going, data.root_pos_w.torch[:, 0] - x0 + START, x_last)
            acc["obs_loss"] += g * obs_loss
            acc["near"] += g * (signals.margin < 0.5)
            acc["backstop"] += g * backstop
            acc["over_cons"] += g * (applied > need_now + 0.2) * dt
            acc["calm_s"] += g * calm * dt
            # false tightening: in calm, eps rising 0.2 above its calm low (re-armed when back within 0.1)
            calm_low = torch.where(going & calm, torch.minimum(calm_low, new_eps), 1.0)
            rise = going & calm & armed & (new_eps > calm_low + 0.2)
            acc["false_tight"] += rise
            armed = ~rise & (armed | (new_eps < calm_low + 0.1))
            # oscillations: reversals of eps by more than 0.1 past its last extreme
            rising = direction > 0
            rev_down = going & rising & (new_eps < last_ext - 0.1)
            rev_up = going & ~rising & (new_eps > last_ext + 0.1)
            acc["osc"] += rev_down | rev_up
            direction = torch.where(rev_down, -1.0, torch.where(rev_up, 1.0, direction))
            extreme = torch.where(
                direction > 0, torch.maximum(last_ext, new_eps), torch.minimum(last_ext, new_eps)
            )
            last_ext = torch.where(rev_down | rev_up, new_eps, extreme)
            # open events
            open_ = ~ev_t0.isnan()
            ev_hit = torch.where(open_ & ev_hit.isnan() & (applied >= ev_need - 0.05), t, ev_hit)
            ev_peak = torch.where(
                open_ & (t - ev_t0 <= 5.0), torch.maximum(ev_peak, applied), ev_peak
            )
            if step % 5 == 0:
                rows = (trace_mask & going).nonzero().flatten().tolist()
                xs = (data.root_pos_w.torch[:, 0] - x0 + START).tolist() if rows else []
                for i in rows:
                    traces.append(
                        {
                            "scenario": scen_of[i], "tuner": blocks[int(block_of[i])].tuner, "env": i,
                            "t": round(t[i].item(), 3), "eps": applied[i].item(), "need": need_now[i].item(),
                            "force_true": true_f[i].norm().item() / f_max, "force_obs": force_obs[i].item(),
                            "margin": signals.margin[i].item(), "backstop": bool(backstop[i]),
                            "x": xs[i], "segment": segment_at(xs[i])[0] if lane else "flat",
                        }
                    )  # fmt: skip
            # timers
            inj_left = (inj_left - dt).clamp(min=0)
            spike_left = (spike_left - dt).clamp(min=0)
            exploit_cool = (exploit_cool - dt).clamp(min=0)
            low_s = torch.where(applied < 0.3, low_s + dt, 0.0)
            ended = alive & (dones | (t + dt >= duration))
            if ended.any():
                close_events(ended.nonzero().flatten())
            alive &= ~ended
            step += 1
        robot_mass = robot.data.body_mass.torch.sum(1)
        env.close()

    runs = []
    for i in range(n):
        scen, label, _, _ = blocks[int(block_of[i])]
        steps = max(acc["steps"][i].item(), 1.0)
        rates = ("eps", "need", "lin", "exceed", "exceed_big", "obs_loss", "near", "backstop")
        rate = {k: acc[k][i].item() / steps for k in rates}
        runs.append(
            {
                "scenario": scen, "tuner": label, "env": i, "duration": SCENARIOS[scen].duration,
                "fell": int(fell[i]), "fall_t": fall_t[i].item(), "steps": int(steps),
                "mean_eps": rate["eps"], "mean_need": rate["need"], "lin_err": rate["lin"],
                "exceed_rate": rate["exceed"], "exceed_big_rate": rate["exceed_big"], "t_relax": t_relax[i].item(),
                "obs_loss_rate": rate["obs_loss"], "near_miss_rate": rate["near"], "backstop_rate": rate["backstop"],
                "over_conservative_s": acc["over_cons"][i].item(), "calm_s": acc["calm_s"][i].item(),
                "false_tightenings": int(acc["false_tight"][i]), "oscillations": int(acc["osc"][i]),
                "energy_j": acc["energy"][i].item(), "distance_m": acc["dist"][i].item(),
                "mass_kg": robot_mass[i].item(),
                "x_end": x_last[i].item(), "segment_end": segment_at(x_last[i].item())[0] if lane else "flat",
            }
        )  # fmt: skip
    comment = f"set={set_} physics={physics} seed={seed} noise={force_noise} commit={commit()}"
    for name, rows in (("runs", runs), ("events", events), ("traces", traces)):
        if rows:
            write_csv(output / f"{name}.csv", rows, comment)
    print(f"wrote {len(runs)} runs, {len(events)} events, {len(traces)} trace rows to {output}")  # noqa: T201


if __name__ == "__main__":
    app()
