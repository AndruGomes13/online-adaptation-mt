"""Learning on the fly in the arena: walk, learn the ground's resistance to the legs, adapt the policy in Nabla, repeat.

The robot is one arena environment on Newton; its ground is only ever seen through the robot's log.
"""

import copy
import json
import time
from pathlib import Path
from typing import Literal

import cyclopts
import torch
import warp as wp

wp.config.enable_backward = False

from arena import collect, evaluate, load_log, make_env, task  # noqa: E402
from contact import batch, fit_contact, fit_friction, lowest_foot, replay, timed  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from sim import Sim  # noqa: E402
from train import Anchor, NablaEnv  # noqa: E402
from train import evaluate as evaluate_in_nabla  # noqa: E402

from oamt.cli._rsl_rl import create_rsl_rl_runner  # noqa: E402, PLC2701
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
        model: The simulator's ground: the learned one (`contact`); a rigid floor alone, at the depth the feet sank to and
            of the friction that replays the logs best; or one of the start policy's training frictions, which takes
            nothing from the logs but start states.
        rounds: Of collecting, fitting and adapting.
        data: Robot time per round [s].
        fit_steps: Gradient steps of the learned ground per round and start.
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
        contact, logs, runner = None, [], None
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
            if model == "contact":
                (contact, row["fit_errors"]), row["fit_s"] = timed(
                    fit_contact, sim, logs, fit_steps, contact
                )
                mu, row["solref"] = contact.log_friction.exp().item(), sim.solref.tolist()
            elif model == "friction":
                sim.floor = min(lowest_foot(sim, log) for log in logs)
                (mu, _), row["fit_s"] = timed(fit_friction, sim, logs)
            if model != "nominal":
                low, high = 0.8 * mu, 1.2 * mu
                row |= {"friction": mu, "floor": float(sim.floor)}
            with torch.no_grad():
                start, steps = batch(logs[-1:], 5)
                mu_row = torch.full((len(steps["act"]),), (low + high) / 2, device=device)
                row["replay_error"] = replay(sim, start, steps, mu_row, clip=False).mean().item()
            starts = {
                k: torch.cat([log[k] for log in logs]) for k in ("q", "v", "warm", "h", "c", "last")
            }

            def friction(n: int, low: float = low, high: float = high) -> torch.Tensor:
                return low + (high - low) * torch.rand(n, device=device)

            torch.manual_seed(seed)
            begin = time.time()
            before = evaluate_in_nabla(sim, friction, actor)
            if contact is not None:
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
            deployed = copy.deepcopy(
                (runner.alg.actor.state_dict(), runner.alg.critic.state_dict())
            )
            runner.learn(updates)
            if contact is not None:
                contact.member = None
            actor = runner.get_inference_policy(device)
            after = evaluate_in_nabla(sim, friction, actor)
            torch.cuda.synchronize()
            row["adapt_s"] = time.time() - begin  # with both evaluations in the simulator
            # the robot gets the new policy only if the simulator, the judge it has, finds it better
            better = (
                after["targets"] > before["targets"] and after["falls"] < before["falls"] + 0.02
            )
            if not better:
                row["rejected"] = evaluate(env, actor)  # for the record
                runner.alg.actor.load_state_dict(deployed[0])
                runner.alg.critic.load_state_dict(deployed[1])
            torch.save({"actor_state_dict": runner.alg.actor.state_dict()}, out / f"model_{r}.pt")
            record(
                round=r,
                robot_s=r * data,
                accepted=better,
                predicted_before=before,
                predicted_after=after,
                **row,
                **evaluate(env, actor),
            )
        env.close()


if __name__ == "__main__":
    cyclopts.run(main)
