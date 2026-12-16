"""Pretrain the flat policy (friction 0.6-1.0) or a randomized one (--randomize), for --seconds of wall time."""

import argparse

import torch
from learn import Learner
from sim import Sim


def sampler(sim, lo, hi):
    lo, hi = (torch.tensor(x, device=sim.device) for x in (lo, hi))
    return lambda n: lo + (hi - lo) * torch.rand(n, 5, device=sim.device)


FLAT = (0.6, 0.02, 1.0, 0.0, 0.0), (1.0, 0.02, 1.0, 0.0, 0.0)
WIDE = (0.05, 0.02, 0.3, 0.0, 0.0), (1.0, 0.12, 1.0, 60.0, 3000.0)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=240)
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--how", default="first_order")
    ap.add_argument("--worlds", type=int, default=2048)
    a = ap.parse_args()
    sim = Sim()
    learner = Learner(sim, sampler(sim, *(WIDE if a.randomize else FLAT)), worlds=a.worlds)
    learner.run(a.seconds, a.how)
    torch.save(learner.save(), a.out)
