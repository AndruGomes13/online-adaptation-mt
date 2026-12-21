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
from contact import (  # noqa: E402
    FRICTION,
    batch,
    find_delay,
    fit_contact,
    fit_friction,
    lowest_foot,
    replay,
    timed,
)
from isaaclab.app import launch_simulation  # noqa: E402
from sensors import Sensors, restore  # noqa: E402
from sim import Sim  # noqa: E402
from train import Anchor, NablaEnv  # noqa: E402
from train import evaluate as evaluate_in_nabla  # noqa: E402

from oamt.cli._rsl_rl import create_rsl_rl_runner  # noqa: E402, PLC2701
from oamt.cli.eval import load_policy, task_cfgs  # noqa: E402

Model = Literal["contact", "floor", "friction", "nominal"]
Readings = Literal["exact", "raw", "shifted"]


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
    readings: Readings = "exact",
    delay: int = 1,
    train_delayed: bool = True,
    height: Literal["surface", "feet"] = "surface",
    fresh_critic: int = 0,
    seed: int = 1,
) -> None:
    """Adapt a checkpoint to an arena's ground.

    Args:
        ground: The arena's ground, e.g. `ice` or `mud`.
        policy: The start policy's training checkpoint, with its run's `params/agent.yaml` beside it.
        out: Folder of the results, the logs and the adapted checkpoints.
        model: The simulator's ground: the learned one (`contact`); its floor without the network (`floor`); a rigid floor alone, at the depth the feet sank to and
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
        readings: Of the robot's state. `exact`: the log holds the state itself. Else the log and the policy get noisy
            readings that arrive late (`sensors.py`). `raw` takes them as they are. `shifted` finds the delay from the
            log, undoes it there, and trains the policy with it and the noise.
        delay: Of those readings [control steps].
        train_delayed: With `shifted`, train the policy with the delay and the slow errors, not only check it.
        height: What the readings' height counts from: the ground's surface, or the feet that stand, however deep.
        fresh_critic: For a start policy whose critic the simulator cannot feed (a privileged one): leave the
            checkpoint's critic out and train a new one for this many PPO iterations, the actor held, before round 1.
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
        sim = Sim(exported, device)

        def sensors() -> Sensors | None:
            legs = sim if height == "feet" else None
            return None if readings == "exact" else Sensors(delay, slow=True, legs=legs)

        def simulated() -> Sensors:  # what the loop takes them for
            return Sensors(found, slow=True) if readings == "shifted" else Sensors()

        found, mu = 0, FRICTION
        record(round=0, **evaluate(env, sim, actor, sensors()))
        contact, logs, runner = None, [], None
        for r in range(1, rounds + 1):
            if logs_from is None:
                log = collect(env, sim, actor, data, 1000 * seed + r, sensors())
            else:
                log = load_log(logs_from / f"log{r}.pt", device)
            torch.save(log, out / f"log{r}.pt")
            # out of the rollout's inference mode, for autograd
            log = {k: x.clone() for k, x in log.items()}
            row: dict[str, object] = {"robot_falls": int(log["fell"].sum())}
            if readings == "shifted":
                found, row["delay_errors"] = find_delay(sim, log, mu)
                row["delay"] = found
            if readings != "exact":
                log = restore(sim, log, found)
            logs.append(log)
            low, high = 0.3, 1.2
            if model in {"contact", "floor"}:
                (contact, row["fit_errors"]), row["fit_s"] = timed(
                    fit_contact, sim, logs, fit_steps, contact, 3 if model == "contact" else 0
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
            before = evaluate_in_nabla(sim, friction, actor, simulated())
            if contact is not None:
                contact.split(worlds)
            sensed = simulated() if train_delayed else Sensors()
            nabla = NablaEnv(sim, worlds, friction, starts, sensors=sensed)
            if runner is None:
                agent_cfg.algorithm.learning_rate = 2.0e-4  # where its adaptive schedule starts
                runner = create_rsl_rl_runner(nabla, agent_cfg)
                weights = torch.load(policy, map_location=device, weights_only=False)
                runner.alg.actor.load_state_dict(weights["actor_state_dict"])
                if anchor:
                    runner.alg.symmetry = Anchor(runner.alg.actor, anchor)
                if fresh_critic:
                    held = copy.deepcopy(runner.alg.actor.state_dict())
                    runner.alg.actor.requires_grad_(False)
                    runner.learn(fresh_critic)
                    runner.alg.actor.requires_grad_(True)
                    assert all((held[k] == x).all() for k, x in runner.alg.actor.state_dict().items())
                    runner.alg.learning_rate = agent_cfg.algorithm.learning_rate
                    for group in runner.alg.optimizer.param_groups:
                        group["lr"] = runner.alg.learning_rate
                else:
                    runner.alg.critic.load_state_dict(weights["critic_state_dict"])
            runner.env = nabla
            alg = runner.alg
            parts = (alg.actor, alg.critic, alg.optimizer)
            deployed = copy.deepcopy([part.state_dict() for part in parts]), alg.learning_rate
            runner.learn(updates)
            if contact is not None:
                contact.member = None
            actor = runner.get_inference_policy(device)
            torch.manual_seed(seed)  # the same episodes as before the training
            after = evaluate_in_nabla(sim, friction, actor, simulated())
            torch.cuda.synchronize()
            row["adapt_s"] = time.time() - begin  # with both evaluations in the simulator
            # the robot gets the new policy only if the simulator, the judge it has, finds it better
            margin = 2 * (before["targets_se"] ** 2 + after["targets_se"] ** 2) ** 0.5
            better = (
                after["targets"] > before["targets"] + margin
                and after["falls"] < before["falls"] + 0.02
            )
            if not better:
                row["rejected"] = evaluate(env, sim, actor, sensors())  # for the record
                for part, state in zip(parts, deployed[0], strict=True):
                    part.load_state_dict(state)
                alg.learning_rate = deployed[1]
            torch.save({"actor_state_dict": runner.alg.actor.state_dict()}, out / f"model_{r}.pt")
            record(
                round=r,
                robot_s=r * data,
                accepted=better,
                predicted_before=before,
                predicted_after=after,
                **row,
                **evaluate(env, sim, actor, sensors()),
            )
        env.close()


if __name__ == "__main__":
    cyclopts.run(main)
