"""Time and check the pieces: physics, physics + gradient, one update of each kind."""

import time

import torch
from learn import Learner
from nablaengine import torch_ffi
from pretrain import FLAT, sampler
from sim import Sim

t0 = time.time()
sim = Sim()
print("init", round(time.time() - t0, 1), "s")


def timed(f, n=20):
    f()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        f()
    torch.cuda.synchronize()
    return 1e3 * (time.time() - t) / n


for B in (256, 1024, 4096):
    s = sim.reset(B)
    g = sim.nominal.expand(B, 5).contiguous()
    act = torch.zeros(B, 12, device="cuda", requires_grad=True)

    def fwd():
        with torch.no_grad():
            sim.physics(s, sim.q0 + act, g)

    def both():
        sim.physics(s, sim.q0 + act, g)["qvel"].square().sum().backward()

    print(B, "worlds: step", round(timed(fwd), 2), "ms, step+gradient", round(timed(both), 2), "ms")
    for how in ("first_order", "ppo"):
        L = Learner(sim, sampler(sim, *FLAT), worlds=B)
        print("   update", how, round(timed(getattr(L, how), 10), 1), "ms")
print({k: v for k, v in torch_ffi.read_diagnostics().items() if v})
