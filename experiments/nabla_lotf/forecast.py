"""How well each model forecasts 0.2 s of the real robot: on its own data, on new data, and under a policy that copes.

The last one is what adaptation needs: the model has to be right where the policy is going, not where it was.
"""

import sys

import torch
from adapt import MODELS, model_ground
from identify import windows
from real import collect
from sim import XML, Sim

sim, flat = Sim(), torch.load(sys.argv[1])


@torch.no_grad()
def velocity_error(log, ground, k=10):
    """Median error of the base's velocity [m/s] after k steps."""
    s, act, _, qvel = windows(sim, log, k)
    for t in range(k):
        s = sim.physics(s, sim.q0 + 0.5 * act[:, t], ground.expand(len(act), 5).contiguous())
    return round((s["qvel"][:, :3] - qvel[:, -1, :3]).norm(dim=1).nan_to_num(99).median().item(), 3)


for ground in ("flat", "ice", "foam", "mud"):
    good = flat if ground == "flat" else torch.load(f"{sys.argv[2]}/ppo-{ground}.pt")
    log = lambda ck, sec, seed: collect(ck, str(XML), ground, sec, seed)[0]  # noqa: E731
    train, new, other = log(flat, 5, 1001), log(flat, 10, 2001), log(good, 10, 2002)
    for kind in MODELS:
        g, *_ = model_ground(sim, kind, [train])
        print(f"{ground:5s} {kind:13s} own data {velocity_error(train, g):6.3f}  same policy {velocity_error(new, g):6.3f}"
              f"  adapted policy {velocity_error(other, g):6.3f}", flush=True)  # fmt: skip
