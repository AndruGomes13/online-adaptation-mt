"""The deployment loop without a simulator (macOS too): exported eps-conditioned actor, conformal tuner, timing.

    python experiments/safe_eps/deploy_check.py exported/model_1499.pt states.npz [--device mps]

Replays recorded policy observations (`sweep.py --record`) and observed forces of one env at a time through the
tuner, writes the tuner's eps into the observation's last entry, runs the actor, and reports the time per control
step (the robot runs at 50 Hz, so it must stay well below 20 ms) and how far the actions move between eps = 0 and 1.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch

from oamt.safe_eps import tuner as tn


def main(argv: list[str]) -> None:
    actor = torch.jit.load(argv[0], map_location="cpu").eval()
    data = np.load(argv[1])
    device = argv[argv.index("--device") + 1] if "--device" in argv else "cpu"
    actor = actor.to(device)
    obs = torch.tensor(data["obs"].astype(np.float32))
    force, env = torch.tensor(data["force"]), data["env"]
    picks = [e for e in np.unique(env)[:: max(1, len(np.unique(env)) // 8)]][:8]
    tuner = tn.Conformal(1, "cpu", tn.Bounds(), tn.ConformalCfg())
    times, spread = [], []
    with torch.inference_mode():
        for e in picks:
            idx = np.nonzero(env == e)[0]
            tuner.reset(torch.tensor([0]))
            for i in idx:
                t0 = time.perf_counter()
                s = tn.Signals(
                    force[i : i + 1],
                    torch.ones(1),
                    torch.zeros(1),
                    torch.zeros(1),
                    torch.full((1,), 0.7),
                )
                eps = tuner.step(s, 0.1)  # recorded every 5th step: 10 Hz
                o = obs[i : i + 1].clone()
                o[0, -1] = eps
                a = actor(o.to(device)).cpu()
                times.append(time.perf_counter() - t0)
            # how much eps matters: actions at eps 0 against 1 on this env's states
            o0, o1 = obs[idx].clone(), obs[idx].clone()
            o0[:, -1], o1[:, -1] = 0.0, 1.0
            spread.append((actor(o1.to(device)) - actor(o0.to(device))).abs().mean().item())
    t = np.array(times[10:]) * 1e3
    print(  # noqa: T201
        f"device {device}: {len(t)} control steps, {t.mean():.2f} ms mean, {np.percentile(t, 99):.2f} ms p99"
    )
    print(  # noqa: T201
        f"mean |a(eps=1) - a(eps=0)| over recorded states: {np.mean(spread):.3f} (action units), last a {a.shape}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
