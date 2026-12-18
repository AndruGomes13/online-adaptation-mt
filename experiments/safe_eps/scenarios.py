"""Workstreams 2-4: tuners that set eps online, closed loop, over scenarios of changing disturbance and ground.

    uv run experiments/safe_eps/scenarios.py <cond>/model_1499.pt out_dir --set ws2 --physics ovphysx \
        --extra robust=<fix100>/model_1499.pt@1.0 --extra nominal=<fix000>/model_1499.pt@0.0

Every (scenario, tuner) gets `--replicas` robots walking straight ahead at 0.7 m/s; a fall ends a robot's run. Per
robot: falls, tracking, mean eps, the rate of steps whose true force exceeded the budget eps x max_force, near
misses, the backstop's share, re-tightening after each step up of the disturbance, false tightenings and eps
oscillations in calm stretches. Writes `runs.csv` (one row per robot), `events.csv` (one row per step-up event) and
`traces.csv` (every 5th step of the first two robots per pair).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import cyclopts
import torch
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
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


@dataclass
class Scenario:
    duration: float  # [s]
    # (from t [s], push level, payload [N] straight down); the push process runs at the level, as in training
    schedule: list[tuple[float, float, float]] = field(default_factory=lambda: [(0.0, 0.0, 0.0)])
    lane: bool = False  # walk the regime lane instead of flat ground
    rare_rate: float = 0.0  # [1/s] Poisson rate of injected severe shoves
    rare_force: float = 1.25  # share of max force: past the whole budget (a severe event)
    rare_s: float = 0.3  # [s]
    false_rate: float = 0.0  # [1/s] of fake observer spikes (no force)
    false_s: float = 0.1  # [s]
    adversarial: bool = False  # a severe shove whenever eps stayed below 0.3 for 2 s (10 s apart)


SCENARIOS = {
    # Workstream 2
    "calm": Scenario(60.0),
    "push_train": Scenario(60.0, [(0.0, 0.0, 0.0), (15.0, 0.8, 0.0), (30.0, 0.0, 0.0)]),
    "payload": Scenario(60.0, [(0.0, 0.0, 0.0), (15.0, 0.0, 100.0), (35.0, 0.0, 0.0)]),
    "steps": Scenario(
        60.0,
        [(0.0, 0.0, 0.0), (10.0, 0.5, 0.0), (25.0, 0.0, 0.0), (35.0, 1.0, 0.0), (45.0, 0.25, 0.0)],
    ),
    "terrain": Scenario(70.0, lane=True),
    "terrain_push": Scenario(70.0, [(0.0, 0.3, 0.0)], lane=True),
    # Workstream 3
    "rare_60": Scenario(120.0, rare_rate=1 / 60),
    "rare_20": Scenario(120.0, rare_rate=1 / 20),
    "rare_8": Scenario(120.0, rare_rate=1 / 8),
    "false_alarm": Scenario(120.0, false_rate=1 / 10),
    "adversarial": Scenario(120.0, adversarial=True),
    "regime": Scenario(120.0, [(0.0, 0.0, 0.0), (30.0, 0.6, 0.0), (60.0, 0.0, 0.0)]),
    # Workstream 4
    "relax": Scenario(90.0, [(0.0, 0.25, 0.0)]),
    "relax_lane": Scenario(70.0, [(0.0, 0.25, 0.0)], lane=True),
    # hard: long stretches at the top of the budget and past it, a heavy payload
    "hard_steps": Scenario(
        80.0,
        [(0.0, 0.0, 0.0), (15.0, 1.0, 0.0), (35.0, 0.0, 0.0), (50.0, 1.25, 0.0), (60.0, 0.0, 0.0)],
    ),
    "hard_push": Scenario(60.0, [(0.0, 0.0, 0.0), (10.0, 0.75, 0.0), (40.0, 0.0, 0.0)]),
    "hard_payload": Scenario(60.0, [(0.0, 0.25, 0.0), (15.0, 0.25, 150.0), (40.0, 0.25, 0.0)]),
}

CONFORMAL = tn.ConformalCfg()
TUNER_SETS: dict[str, dict[str, object]] = {
    "ws2": {
        **{f"fixed{e:.2f}": e for e in (0.0, 0.25, 0.5, 0.75, 1.0)},
        "conformal": CONFORMAL,
        "conformal_fast": tn.ConformalCfg(eta=0.05),
        "conformal_force_only": tn.ConformalCfg(near_miss=-1.0),
        "conformal_slack": tn.ConformalCfg(force_slack=0.15),
        "binary": tn.BinaryCfg(),
        "bandit": tn.BanditCfg(),
        "oracle": tn.OracleCfg(),
    },
    "ws3": {
        "fixed1.00": 1.0,
        "conformal": CONFORMAL,
        "rare_full": tn.RareEventCfg(),
        "rare_no_floor": tn.RareEventCfg(floor=False),
        "rare_no_detector": tn.RareEventCfg(detector=False),
        "rare_persist": tn.RareEventCfg(severe_force_s=0.25),
        "binary": tn.BinaryCfg(),
        "oracle": tn.OracleCfg(),
    },
    "ws5": {
        **{f"fixed{e:.2f}": e for e in (0.0, 0.25, 0.5, 0.75, 1.0)},
        "conformal": CONFORMAL,
        "conformal_fast": tn.ConformalCfg(eta=0.05),
        "rare_full": tn.RareEventCfg(),
        "binary": tn.BinaryCfg(),
        "bandit": tn.BanditCfg(),
        "oracle": tn.OracleCfg(),
    },
    "ws6": {
        "fixed1.00": 1.0,
        "conformal": CONFORMAL,
        "binary": tn.BinaryCfg(),
        "probing": tn.ProbingCfg(),
        "hybrid": tn.HybridCfg(),
        "hybrid_persist": tn.HybridCfg(trigger=tn.TriggerCfg(persist_s=0.16)),
        "hybrid_probing_persist": tn.HybridProbingCfg(trigger=tn.TriggerCfg(persist_s=0.16)),
    },
    "ws4": {
        "conformal": CONFORMAL,
        "probing": tn.ProbingCfg(),
        "probing_deep": tn.ProbingCfg(probe_depth=0.4, accept=0.5),
        "oracle": tn.OracleCfg(),
    },
}
SET_SCENARIOS = {
    "ws2": ["calm", "push_train", "payload", "steps"],
    "ws2_lane": ["terrain", "terrain_push"],
    "ws3": ["rare_60", "rare_20", "rare_8", "false_alarm", "adversarial", "regime"],
    "ws4": ["relax"],
    "ws4_lane": ["relax_lane"],
    "ws5": ["hard_steps", "hard_push", "hard_payload"],
    "ws6": [
        "calm",
        "push_train",
        "payload",
        "steps",
        "relax",
        "rare_60",
        "rare_20",
        "rare_8",
        "adversarial",
        "false_alarm",
        "hard_steps",
        "hard_push",
        "hard_payload",
    ],  # fmt: skip
}


def make_tuner(spec: object, n: int, device: str) -> tn.Tuner:
    bounds = tn.Bounds()
    if isinstance(spec, float):
        return tn.Fixed(n, device, spec)
    if isinstance(spec, tn.HybridProbingCfg):
        return tn.HybridProbing(n, device, bounds, spec)
    if isinstance(spec, tn.HybridCfg):
        return tn.Hybrid(n, device, bounds, spec)
    if isinstance(spec, tn.RareEventCfg):
        return tn.RareEvent(n, device, bounds, spec)
    if isinstance(spec, tn.ProbingCfg):
        return tn.Probing(n, device, bounds, spec)
    if isinstance(spec, tn.ConformalCfg):
        return tn.Conformal(n, device, bounds, spec)
    if isinstance(spec, tn.BinaryCfg):
        return tn.Binary(n, device, bounds, spec)
    if isinstance(spec, tn.BanditCfg):
        return tn.Bandit(n, device, bounds, spec)
    if isinstance(spec, tn.OracleCfg):
        return tn.Oracle(n, device, bounds, spec)
    raise TypeError(spec)


def _commit() -> str:
    path = Path(__file__).resolve().parents[2] / "COMMIT"
    return path.read_text().strip() if path.exists() else "unknown"


@app.default
@torch.inference_mode()
def main(
    policy: Path,
    output: Path,
    *,
    set_: str = "ws2",
    scenarios: tuple[str, ...] = (),
    extra: tuple[str, ...] = (),
    family: tuple[str, ...] = (),
    replicas: int = 24,
    force_noise: float = 0.0,
    seed: int = 0,
    physics: str | None = None,
    device: str = "cuda:0",
) -> None:
    """Run every tuner of `set_` (and `extra` policies) on its scenarios.

    Args:
        policy: The eps-conditioned checkpoint the tuners drive.
        output: Directory for the CSVs.
        set_: Tuner set and its scenarios: ws2, ws2_lane (ws2's tuners), ws3, ws4, ws4_lane.
        scenarios: Instead of the set's scenarios.
        extra: `label=path@eps`: another policy reading a fixed eps, run on the same scenarios.
        family: `label=path@eps`, one per trained eps: then the tuners drive this family instead of `policy`, each
            step acting with the member of the smallest eps at or above the tuner's (the budget then applied).
        replicas: Robots per (scenario, tuner).
        force_noise: [N] std of Gaussian noise on the measured contact force, per axis and step.
        seed: Seed.
        physics: Backend preset.
        device: Simulation device.
    """
    tuner_specs = TUNER_SETS[set_.split("_")[0]]
    names = list(scenarios) or SET_SCENARIOS[set_]
    lane = SCENARIOS[names[0]].lane
    if any(SCENARIOS[s].lane != lane for s in names):
        raise ValueError("lane and flat scenarios need separate runs")
    # (scenario, tuner label, policy path, fixed eps of an extra policy or None)
    blocks: list[tuple[str, str, str, float | None]] = []
    for s in names:
        blocks += [(s, label, str(policy), None) for label in tuner_specs]
        for entry in extra:
            label, spec = entry.split("=", 1)
            path, _, e = spec.partition("@")
            blocks.append((s, label, path, float(e)))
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
        fixed_extra = torch.tensor(
            [math.nan if b[3] is None else b[3] for b in blocks], device=dev
        )[block_of]
        term.eps_fixed = torch.where(fixed_extra.isnan(), torch.ones_like(fixed_extra), fixed_extra)
        term.level_fixed = torch.zeros(n, device=dev)
        tuned = fixed_extra.isnan()  # envs whose eps a tuner sets
        members = sorted(
            (float(e.rpartition("@")[2]), e.split("=", 1)[1].rpartition("@")[0]) for e in family
        )
        fam_eps = torch.tensor([e for e, _ in members], device=dev)
        fam_policies = [load_policy(env, p, device) for _, p in members]
        fam_k = torch.full((n,), max(len(members) - 1, 0), dtype=torch.long, device=dev)
        paths = sorted({b[2] for b in blocks})
        loaded = {p: load_policy(env, p, device) for p in paths}
        policy_masks = [
            (p, torch.tensor([b[2] == p for b in blocks], device=dev)[block_of]) for p in paths
        ]
        tuners: list[tuple[tn.Tuner, torch.Tensor, str]] = []
        for label, spec in tuner_specs.items():
            idx = torch.tensor([i for i, b in enumerate(blocks) if b[1] == label], device=dev)
            env_idx = (idx.unsqueeze(1) * replicas + torch.arange(replicas, device=dev)).flatten()
            tuners.append((make_tuner(spec, env_idx.numel(), device), env_idx, label))
        # per-env scenario tables
        scen_of = [blocks[int(b)][0] for b in block_of.tolist()]
        duration = torch.tensor([SCENARIOS[s].duration for s in scen_of], device=dev)
        rare_rate = torch.tensor([SCENARIOS[s].rare_rate for s in scen_of], device=dev)
        rare_force = torch.tensor([SCENARIOS[s].rare_force for s in scen_of], device=dev)
        rare_s = torch.tensor([SCENARIOS[s].rare_s for s in scen_of], device=dev)
        false_rate = torch.tensor([SCENARIOS[s].false_rate for s in scen_of], device=dev)
        false_s = torch.tensor([SCENARIOS[s].false_s for s in scen_of], device=dev)
        adversarial = torch.tensor([SCENARIOS[s].adversarial for s in scen_of], device=dev)
        max_steps = max(len(SCENARIOS[s].schedule) for s in names)
        sched_t = torch.full((n, max_steps), math.inf, device=dev)
        sched_level = torch.zeros(n, max_steps, device=dev)
        sched_payload = torch.zeros(n, max_steps, device=dev)
        for i, s in enumerate(scen_of):
            for k, (t0, level, payload) in enumerate(SCENARIOS[s].schedule):
                sched_t[i, k], sched_level[i, k], sched_payload[i, k] = t0, level, payload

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
        for t_, idx, _ in tuners:
            eps[idx] = t_.eps
        term.set_eps(eps)
        # injected events
        rare_next = torch.empty(n, device=dev).exponential_(1.0) / rare_rate.clamp(min=1e-9)
        false_next = torch.empty(n, device=dev).exponential_(1.0) / false_rate.clamp(min=1e-9)
        inj_left = torch.zeros(n, device=dev)
        inj_force = torch.zeros(n, 3, device=dev)
        spike_left = torch.zeros(n, device=dev)
        low_s = torch.zeros(n, device=dev)
        adv_cool = torch.zeros(n, device=dev)
        # per-env accumulators
        z = lambda: torch.zeros(n, device=dev)  # noqa: E731
        acc = {
            k: z()
            for k in (
                "steps", "eps", "lin", "rew", "exceed", "obs_loss", "near", "backstop", "over_cons", "energy", "dist",
                "calm_s", "false_tight", "osc", "lvl", "exceed_big",
            )
        }  # fmt: skip
        alive = torch.ones(n, dtype=torch.bool, device=dev)
        fell = torch.zeros(n, dtype=torch.bool, device=dev)
        fall_t = torch.full((n,), math.nan, device=dev)
        calm_low = torch.ones(n, device=dev)
        armed = torch.ones(n, dtype=torch.bool, device=dev)
        last_ext = eps.clone()
        direction = -torch.ones(n, device=dev)  # eps starts at its top: it can only go down first
        need_prev = torch.zeros(n, device=dev)
        # the open step-up event per env: start, need, first time eps >= need - 0.05, peak eps
        ev_t0 = torch.full((n,), math.nan, device=dev)
        ev_need = z()
        ev_hit = torch.full((n,), math.nan, device=dev)
        ev_peak = z()
        ev_kind = torch.zeros(n, dtype=torch.long, device=dev)  # 0 schedule, 1 injected
        events: list[dict[str, object]] = []
        traces: list[dict[str, object]] = []
        trace_mask = (ar % replicas) < 2
        x0 = robot.data.root_pos_w.torch[:, 0].clone()
        x_last = torch.full((n,), START, device=dev)
        t_relax = torch.full((n,), math.nan, device=dev)
        since_need = torch.full(
            (n,), 1.0e9, device=dev
        )  # [s] since the requirement was last above 0  # first time eps <= need + 0.1

        def close_events(ids: torch.Tensor) -> None:
            for i in ids.tolist():
                if not math.isnan(ev_t0[i].item()):
                    events.append(
                        {
                            "scenario": scen_of[i], "tuner": blocks[int(block_of[i])][1], "env": i,
                            "kind": ["schedule", "injected"][int(ev_kind[i])], "t0": ev_t0[i].item(),
                            "need": ev_need[i].item(), "retighten_s": ev_hit[i].item() - ev_t0[i].item(),
                            "peak_eps": ev_peak[i].item(), "fell_after": bool(fell[i]),
                        }
                    )  # fmt: skip
            ev_t0[ids] = math.nan

        step = 0
        while alive.any():
            t = base.episode_length_buf.float() * dt
            k = (sched_t <= t.unsqueeze(1)).sum(1).clamp(min=1) - 1
            level = sched_level[ar, k]
            payload = sched_payload[ar, k]
            term.set_level(level)
            # injections
            rare_start = alive & (t >= rare_next) & (inj_left <= 0)
            adv_start = alive & adversarial & (low_s >= 2.0) & (adv_cool <= 0) & (inj_left <= 0)
            start = rare_start | adv_start
            if start.any():
                angle = 2 * math.pi * torch.rand(n, device=dev)
                direction3 = torch.stack([angle.cos(), angle.sin(), torch.zeros_like(angle)], 1)
                inj_force = torch.where(
                    start.unsqueeze(1), direction3 * (rare_force * f_max).unsqueeze(1), inj_force
                )
                inj_left = torch.where(start, rare_s, inj_left)
                rare_next = torch.where(
                    rare_start,
                    t + torch.empty(n, device=dev).exponential_(1.0) / rare_rate.clamp(min=1e-9),
                    rare_next,
                )
                adv_cool = torch.where(adv_start, torch.full_like(adv_cool, 10.0), adv_cool)
            spike_start = alive & (t >= false_next)
            spike_left = torch.where(spike_start, false_s, spike_left)
            false_next = torch.where(
                spike_start,
                t + torch.empty(n, device=dev).exponential_(1.0) / false_rate.clamp(min=1e-9),
                false_next,
            )
            injecting = inj_left > 0
            extra_f = torch.zeros(n, 3, device=dev)
            extra_f[:, 2] = -payload
            extra_f += inj_force * injecting.unsqueeze(1)
            term.extra_force_w[:] = extra_f
            # the requirement now: what the oracle plays, and a step-up opens an event
            need = torch.maximum(level, payload / f_max)
            need_now = torch.maximum(need, rare_force * injecting)
            opened = alive & (need_now > need_prev + 0.1)
            if opened.any():
                close_events(opened.nonzero().flatten())
                ev_t0 = torch.where(opened, t, ev_t0)
                ev_need = torch.where(opened, need_now, ev_need)
                ev_hit = torch.where(opened, torch.full_like(ev_hit, math.nan), ev_hit)
                ev_peak = torch.where(opened, term.eps, ev_peak)
                ev_kind = torch.where(opened, (injecting & (need_now > need + 0.1)).long(), ev_kind)
            need_prev = need_now
            for t_, idx, _ in tuners:
                if isinstance(t_, tn.Oracle):
                    t_.level = need[idx]
            # act
            actions = torch.zeros(n, base.action_manager.total_action_dim, device=dev)
            if members:
                # the family member at or above the tuner's eps, its eps the budget applied; up at once, down only
                # when the tuner's eps is 0.05 below the lower member, so a jittering eps does not chatter
                target = torch.searchsorted(fam_eps, term.eps - 1e-6).clamp(max=len(members) - 1)
                if step == 0:  # each robot starts on the member its first eps selects
                    fam_k = target
                lower = fam_eps[(fam_k - 1).clamp(min=0)]
                # member 0 (eps 0) is reachable once the tuner's eps reaches 0 (found by the independent review)
                down = (target < fam_k) & (term.eps <= (lower - 0.05).clamp(min=0.0))
                fam_k = torch.where((target > fam_k) | down, target, fam_k)
                k = fam_k
                term.eps[:] = torch.where(tuned, fam_eps[k], term.eps)
            obs["policy"][:, -1] = term.eps
            for p, mask in policy_masks:
                if members:
                    mask = mask & ~tuned
                if mask.any():
                    actions[mask] = loaded[p](obs[mask])
            for j, member in enumerate(fam_policies):
                mask = tuned & (k == j) if members else torch.zeros_like(tuned)
                if mask.any():
                    actions[mask] = member(obs[mask])
            true_f = term.applied_force_w.clone()
            cmd = cmd_term.command.clone()
            obs, rewards, dones, extras = env.step(actions)
            done_ids = dones.nonzero().flatten()
            signals.update(done_ids)
            data = robot.data
            going = alive & ~dones.bool()
            # falls end a robot's run; so does the end of its scenario
            new_fall = alive & dones.bool() & ~extras["time_outs"].bool()
            fell |= new_fall
            fall_t = torch.where(new_fall, t + dt, fall_t)
            force_obs = signals.force_hat.norm(dim=1) / f_max + (spike_left > 0) * 1.0
            sig = tn.Signals(
                force=force_obs, margin=signals.margin, reward=rewards, slip=signals.slip,
                speed_cmd=cmd[:, :2].norm(dim=1),
            )  # fmt: skip
            applied = term.eps.clone()
            new_eps = term.eps_fixed.clone()
            backstop = torch.zeros(n, dtype=torch.bool, device=dev)
            for t_, idx, _ in tuners:
                sub = tn.Signals(
                    *(
                        getattr(sig, f)[idx]
                        for f in ("force", "margin", "reward", "slip", "speed_cmd")
                    )
                )
                new_eps[idx] = t_.step(sub, dt)
                backstop[idx] = t_.backstop
            term.set_eps(new_eps)
            # metrics of the step just taken, judged against the eps applied during it
            # above the budget by more than the tuner's 2 N deadband, and by more than 20 N
            exceed = true_f.norm(dim=1) > (applied + 0.01) * f_max
            exceed_big = true_f.norm(dim=1) > (applied + 0.1) * f_max
            obs_loss = (force_obs > applied + 0.01) | (signals.margin < 0.5)
            # calm: no disturbance now nor in the last 3 s (a rise right after a real one is a reaction, not false)
            since_need = torch.where(need_now > 0, torch.zeros_like(since_need), since_need + dt)
            calm = (since_need >= 3.0) & (t > 5.0)
            g = going.float()
            acc["steps"] += g
            acc["eps"] += g * applied
            acc["lvl"] += g * need_now
            acc["lin"] += g * (cmd[:, :2] - data.root_lin_vel_b.torch[:, :2]).norm(dim=1)
            # mechanical joint power and the planar path, for the cost of transport
            acc["energy"] += (
                g * (data.applied_torque.torch * data.joint_vel.torch).abs().sum(1) * dt
            )
            acc["dist"] += g * data.root_lin_vel_w.torch[:, :2].norm(dim=1) * dt
            acc["rew"] += g * rewards
            acc["exceed"] += g * exceed
            acc["exceed_big"] += g * exceed_big
            relaxed = going & t_relax.isnan() & (applied <= need_now + 0.1)
            t_relax = torch.where(relaxed, t, t_relax)
            x_last = torch.where(going, data.root_pos_w.torch[:, 0] - x0 + START, x_last)
            acc["obs_loss"] += g * obs_loss
            acc["near"] += g * (signals.margin < 0.5)
            acc["backstop"] += g * backstop
            acc["over_cons"] += g * (applied > need_now + 0.2) * dt
            acc["calm_s"] += g * calm * dt
            # false tightening: in calm, eps rising 0.2 above its calm low (re-armed when back within 0.1)
            calm_low = torch.where(
                going & calm, torch.minimum(calm_low, new_eps), torch.ones_like(calm_low)
            )
            rise = going & calm & armed & (new_eps > calm_low + 0.2)
            acc["false_tight"] += rise
            armed = torch.where(rise, torch.zeros_like(armed), armed | (new_eps < calm_low + 0.1))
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
            hit = open_ & ev_hit.isnan() & (applied >= ev_need - 0.05)
            ev_hit = torch.where(hit, t, ev_hit)
            ev_peak = torch.where(
                open_ & (t - ev_t0 <= 5.0), torch.maximum(ev_peak, applied), ev_peak
            )
            if step % 5 == 0:
                rows = (trace_mask & going).nonzero().flatten().tolist()
                xs = (data.root_pos_w.torch[:, 0] - x0 + START).tolist() if rows else []
                for i in rows:
                    traces.append(
                        {
                            "scenario": scen_of[i], "tuner": blocks[int(block_of[i])][1], "env": i,
                            "t": round(t[i].item(), 3), "eps": applied[i].item(), "need": need_now[i].item(),
                            "force_true": true_f[i].norm().item() / f_max, "force_obs": force_obs[i].item(),
                            "margin": signals.margin[i].item(), "backstop": bool(backstop[i]),
                            "x": xs[i], "segment": segment_at(xs[i])[0] if lane else "flat",
                        }
                    )  # fmt: skip
            # timers
            inj_left = (inj_left - dt).clamp(min=0)
            spike_left = (spike_left - dt).clamp(min=0)
            adv_cool = (adv_cool - dt).clamp(min=0)
            low_s = torch.where(new_eps < 0.3, low_s + dt, torch.zeros_like(low_s))
            ended = alive & (new_fall | (t + dt >= duration) | (dones.bool() & ~new_fall))
            if ended.any():
                close_events(ended.nonzero().flatten())
            alive &= ~ended
            step += 1
        x_end = x_last
        robot_mass = robot.data.body_mass.torch.sum(1)
        env.close()

    output.mkdir(parents=True, exist_ok=True)
    header = f"# set={set_} physics={physics} seed={seed} noise={force_noise} commit={_commit()}\n"
    runs = []
    for i in range(n):
        scen, label, path, _ = blocks[int(block_of[i])]
        steps = max(acc["steps"][i].item(), 1.0)
        runs.append(
            {
                "scenario": scen, "tuner": label, "env": i, "fell": int(fell[i]), "fall_t": fall_t[i].item(),
                "steps": int(steps), "mean_eps": acc["eps"][i].item() / steps,
                "mean_need": acc["lvl"][i].item() / steps, "lin_err": acc["lin"][i].item() / steps,
                "reward_rate": acc["rew"][i].item() / (steps * dt), "exceed_rate": acc["exceed"][i].item() / steps,
                "exceed_big_rate": acc["exceed_big"][i].item() / steps,
                "t_relax": t_relax[i].item(),
                "obs_loss_rate": acc["obs_loss"][i].item() / steps, "near_miss_rate": acc["near"][i].item() / steps,
                "backstop_rate": acc["backstop"][i].item() / steps,
                "over_conservative_s": acc["over_cons"][i].item(), "calm_s": acc["calm_s"][i].item(),
                "false_tightenings": int(acc["false_tight"][i]), "oscillations": int(acc["osc"][i]),
                "energy_j": acc["energy"][i].item(), "distance_m": acc["dist"][i].item(),
                "mass_kg": robot_mass[i].item(),
                "x_end": x_end[i].item(), "segment_end": segment_at(x_end[i].item())[0] if lane else "flat",
            }
        )  # fmt: skip
    for name, rows in (("runs", runs), ("events", events), ("traces", traces)):
        if not rows:
            continue
        with (output / f"{name}.csv").open("w", newline="") as f:
            f.write(header)
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {len(runs)} runs, {len(events)} events, {len(traces)} trace rows to {output}")  # noqa: T201


if __name__ == "__main__":
    app()
