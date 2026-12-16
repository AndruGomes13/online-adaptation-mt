"""Learning on the fly: walk on an unknown ground, fit the simulator to it, adapt the policy in it, repeat."""

import argparse
import json
import time

import torch
from identify import identify, windows
from learn import Learner
from real import GROUNDS, collect, evaluate, pool
from residual import BARE, Contact, Velocity
from sim import NOMINAL, XML, Sim


MODELS = ("fit", "nominal", "velocity", "fit+velocity", "contact", "shuffled", "bare")


def model_ground(sim, kind, logs, old=None):
    """Fit a model of kind `kind` to the logs and put it in the simulator: the ground, its spread and the replay errors.

    The residual networks go on from `old`, the last round's.
    """
    sim.residual, zero, err = None, torch.zeros(5, device=sim.device), None
    ground, spread = (
        torch.tensor(BARE if kind in ("contact", "bare") else NOMINAL, device=sim.device),
        zero,
    )
    if kind.startswith("fit"):
        ground, spread, err = identify(sim, logs[-1])
    if kind.endswith("velocity") or kind in ("contact", "shuffled", "bare"):
        new = Contact(sim) if kind == "contact" else Velocity(sim, shuffle=kind == "shuffled")
        residual = old or new
        residual.fit(logs, ground)
        sim.residual = residual
        return ground, zero, err
    return ground, torch.maximum(spread, 0.1 * ground.abs()), err


def start_states(sim, logs):
    """The states the robot went through, to start simulated episodes from."""
    out = []
    for log in logs:
        start, *_ = windows(sim, log, 1)
        fresh = log["fresh"]
        i = [i for i in range(1, len(fresh) - 1) if not fresh[i : i + 2].any()]  # as `windows`
        for name, key in (("act", "last"), ("phase", "phase"), ("cmd", "cmd")):
            start[name] = torch.as_tensor(log[key][i], dtype=torch.float32, device=sim.device)
        start["t"] = torch.zeros(len(i), device=sim.device)
        out.append(start)
    return {k: torch.cat([s[k] for s in out]) for k in out[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("out")
    ap.add_argument("--grounds", nargs="+", default=list(GROUNDS))
    ap.add_argument("--how", default="first_order", choices=["first_order", "ppo"])
    ap.add_argument("--ground-model", default="fit", choices=MODELS)
    ap.add_argument(
        "--data-ground", help="control: the robot's data comes from this ground instead"
    )
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--data", type=float, default=5.0, help="robot time per round [s]")
    ap.add_argument(
        "--train", type=float, default=10.0, help="wall time of policy updates per round [s]"
    )
    ap.add_argument("--worlds", type=int, default=1024)
    a = ap.parse_args()

    sim, base, rows = Sim(), torch.load(a.policy), []
    with pool() as workers:
        for ground in a.grounds:

            def rec(ground=ground, **k):
                rows.append(dict(ground=ground, how=a.how, model=a.ground_model, **k))
                print(rows[-1], flush=True)

            rec(round=0, **evaluate(workers, base, str(XML), ground))
            ck, logs = base, []
            learner = None
            for r in range(1, a.rounds + 1):
                log, falls = collect(ck, str(XML), a.data_ground or ground, a.data, 1000 + r)
                t = time.time()
                logs.append(log)
                fit, spread, err = model_ground(
                    sim, a.ground_model, logs, sim.residual if r > 1 else None
                )
                torch.cuda.synchronize()
                t_fit = time.time() - t

                def sample(n, fit=fit, spread=spread):
                    g = fit + spread * torch.randn(n, 5, device="cuda")
                    return torch.maximum(g, g.new_tensor([0.02, 0.015, 0.1, -1e3, 0.0]))

                states = start_states(sim, logs)

                def starts(n, states=states):
                    i = torch.randint(len(states["t"]), (n,), device="cuda")
                    return {k: v[i] for k, v in states.items()}

                if learner is None:
                    learner = Learner(sim, sample, worlds=a.worlds, starts=starts, lr=5e-4)
                    learner.load(base)
                learner.ground_fn, learner.starts = sample, starts
                learner.restart()
                ck = learner.run(a.train, a.how, marks=(a.train,), log=1e9)[a.train]
                rec(
                    round=r,
                    robot_s=r * a.data,
                    train_s=r * a.train,
                    robot_falls=falls,
                    fit_s=round(t_fit, 2),
                    fit=[round(x, 4) for x in fit.tolist()],
                    replay_error=err,
                    **evaluate(workers, ck, str(XML), ground),
                )
            torch.save(ck, a.out.replace(".json", f"-{ground}.pt"))
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
