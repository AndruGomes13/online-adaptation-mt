"""Learning on the fly in the arena: walk, learn the ground's force on the feet, adapt the policy in Nabla, repeat.

The robot is one arena environment on Newton; its ground is only ever seen through the robot's log.
"""

import json
import time
from pathlib import Path
from typing import Literal

import cyclopts
import torch
import warp as wp

wp.config.enable_backward = False

from arena import collect, evaluate, load_log, make_env, task  # noqa: E402
from contact import Contact, batch, fit_contact, fit_friction, lowest_foot, replay, timed  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from sim import Sim  # noqa: E402
from train import Anchor, NablaEnv, evaluate as evaluate_in_nabla  # noqa: E402

from oamt.cli._rsl_rl import create_rsl_rl_runner  # noqa: E402
from oamt.cli.eval import load_policy, task_cfgs  # noqa: E402

Model = Literal["contact", "friction", "nominal"]


def main(
    ground: str,
    policy: Path,
    out: Path,
    *,
    model: Model = "contact",
    rounds: int = 3,
    data: float = 10.0,
    fit_steps: int = 400,
    updates: int = 60,
    worlds: int = 2048,
    anchor: float = 0.5,
    num_envs: int = 128,
    logs_from: Path | None = None,
    seed: int = 1,
) -> None:
    """Adapt a checkpoint to an arena's ground.

    Args:
        ground: The arena's ground, e.g. `ice` or `mud`.
        policy: The start policy's training checkpoint, with its run's `params/agent.yaml` beside it.
        out: Folder of the results, the logs and the adapted checkpoints.
        model: The simulator's ground: the learned foot force; a rigid floor alone, at the depth the feet sank to and
            of the friction that replays the logs best; or one of the start policy's training frictions, which takes
            nothing from the logs but start states.
        rounds: Of collecting, fitting and adapting.
        data: Robot time per round [s].
        fit_steps: Gradient steps of the foot force per round.
        updates: PPO iterations per round.
        worlds: Simulated robots.
        anchor: Weight of the pull toward the start policy's actions.
        num_envs: Arena environments that evaluate; the first one is the robot that collects.
        logs_from: Control: take the robot's logs from this folder, another ground's run.
        seed: Of everything but the evaluation's episodes.
    """
    device = "cuda:0"
    out.mkdir(parents=True, exist_ok=True)
    exported = (out / "scene.xml").resolve()
    override = f"env.sim.physics.solver_cfg.save_to_mjcf={exported}"
    env_cfg, agent_cfg = task_cfgs(task(ground), None, device, (override,))
    env_cfg.seed = seed
    rows: list[dict[str, object]] = []

    def record(**row: object) -> None:
        rows.append(dict(ground=ground, model=model) | row)
        print(json.dumps(rows[-1]), flush=True)  # noqa: T201
        (out / "results.json").write_text(json.dumps(rows, indent=1))

    with launch_simulation(env_cfg, {"device": device}):
        env = make_env(ground, env_cfg, num_envs)
        actor = load_policy(env, str(policy), device)
        record(round=0, **evaluate(env, actor))
        sim = Sim(exported, device)
        contact, logs, runner = Contact(sim), [], None
        for r in range(1, rounds + 1):
            if logs_from is None:
                log = collect(env, actor, data, seed=1000 * seed + r)
            else:
                log = load_log(logs_from / f"log{r}.pt", device)
            torch.save(log, out / f"log{r}.pt")
            # out of the rollout's inference mode, for autograd
            logs.append({k: x.clone() for k, x in log.items()})
            row: dict[str, object] = {"robot_falls": int(log["fresh"][1:].sum())}
            low, high = 0.3, 1.2
            if model != "nominal":
                sim.floor = min(lowest_foot(sim, log) for log in logs)
                row["floor"] = sim.floor
            if model == "contact":
                errors, row["fit_s"] = timed(fit_contact, contact, logs, fit_steps)
                row["fit_error"] = [errors[0], min(errors)]
                mu = contact.log_friction.exp().item()
            elif model == "friction":
                (mu, _), row["fit_s"] = timed(fit_friction, sim, logs)
            if model != "nominal":
                low, high, row["friction"] = 0.8 * mu, 1.2 * mu, mu
            with torch.no_grad():
                start, after = batch(logs[-1:], 5)
                mu_row = torch.full((len(after["act"]),), (low + high) / 2, device=device)
                row["replay_error"] = replay(sim, start, after, mu_row, clip=False).mean().item()
            starts = {
                k: torch.cat([log[k] for log in logs]) for k in ("q", "v", "warm", "h", "c", "last")
            }

            def friction(n: int, low: float = low, high: float = high) -> torch.Tensor:
                return low + (high - low) * torch.rand(n, device=device)

            torch.manual_seed(seed)
            contact.split(worlds)
            nabla = NablaEnv(sim, worlds, friction, starts)
            if runner is None:
                agent_cfg.algorithm.learning_rate = 2.0e-4  # where its adaptive schedule starts
                runner = create_rsl_rl_runner(nabla, agent_cfg)
                weights = torch.load(policy, map_location=device, weights_only=False)
                runner.alg.actor.load_state_dict(weights["actor_state_dict"])
                runner.alg.critic.load_state_dict(weights["critic_state_dict"])
                if anchor:
                    runner.alg.symmetry = Anchor(runner.alg.actor, anchor)
            runner.env = nabla
            begin = time.time()
            runner.learn(updates)
            torch.cuda.synchronize()
            row["adapt_s"] = time.time() - begin
            actor = runner.get_inference_policy(device)
            checkpoint = {"actor_state_dict": runner.alg.actor.state_dict()}
            torch.save(checkpoint, out / f"model_{r}.pt")
            contact.member = None
            predicted = evaluate_in_nabla(sim, friction, actor, 256)
            record(
                round=r,
                robot_s=r * data,
                predicted={k: round(v, 3) for k, v in predicted.items()},
                sim_falls=nabla.falls.item(),
                sim_reward=nabla.reward.item(),
                **row,
                **evaluate(env, actor),
            )
        env.close()


if __name__ == "__main__":
    cyclopts.run(main)
