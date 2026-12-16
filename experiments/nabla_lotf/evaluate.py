"""Evaluate saved policies on every ground of `real`."""

import sys

import torch
from real import GROUNDS, evaluate, pool
from sim import XML

with pool() as workers:
    for f in sys.argv[1:]:
        print(
            f,
            {g: evaluate(workers, torch.load(f, map_location="cpu"), str(XML), g) for g in GROUNDS},
            flush=True,
        )
