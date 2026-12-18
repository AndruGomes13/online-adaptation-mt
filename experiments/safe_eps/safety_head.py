"""Workstream 1, step 5: a safety head monotone in eps by construction against an unconstrained one.

    python experiments/safe_eps/safety_head.py out_dir states.npz sweep.csv [--policy cond]

Both predict P(fall within 1 s | policy observation without eps, observed force, eps) from `sweep.py --record`
samples, trained on 80% of the envs and tested on the rest. The monotone head is
logit = a(x) - sum_k softplus(b_k(x)) sigmoid((eps - c_k) / 0.1), non-increasing in eps for every x; the plain head is
an MLP of (x, eps). Reported: test AUC and Brier score; at each test state, the share of eps pairs (on the sweep's
grid) where the predicted risk rises with eps (0 for the monotone head by construction; for the plain head an
extrapolation, since each state was recorded under one eps); per (eps, level) cell the mean predicted risk against
the measured rate (calibration); and how each head ranks the
cells (eps, level) by fall rate: Spearman correlation of its mean predicted risk with the empirical rate of falling
within 1 s, per level.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

CENTERS = torch.linspace(0.0, 1.0, 9)


class Plain(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x, eps.unsqueeze(1)], 1)).squeeze(1)


class Monotone(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.body = nn.Sequential(nn.Linear(dim, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU())
        self.a = nn.Linear(64, 1)
        self.b = nn.Linear(64, len(CENTERS))

    def forward(self, x: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        basis = torch.sigmoid((eps.unsqueeze(1) - CENTERS.to(eps.device)) / 0.1)
        return self.a(h).squeeze(1) - (nn.functional.softplus(self.b(h)) * basis).sum(1)


def auc(score: np.ndarray, label: np.ndarray) -> float:
    order = np.argsort(score)
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    pos = label.astype(bool)
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1]) if len(a) > 2 else float("nan")


def main(argv: list[str]) -> None:
    out, states, sweep = Path(argv[0]), np.load(argv[1]), Path(argv[2])
    policy = argv[3].split("=", 1)[1] if len(argv) > 3 else "cond"
    out.mkdir(parents=True, exist_ok=True)
    episodes = {}
    rows = [line for line in sweep.read_text().splitlines() if not line.startswith("#")]
    envs_of_policy = set()
    for r in csv.DictReader(rows):
        episodes[(int(r["env"]), int(r["episode"]))] = (int(r["fell"]), float(r["length_s"]))
        if r["policy"] == policy:
            envs_of_policy.add(int(r["env"]))
    env, episode, t = states["env"], states["episode"], states["t"]
    keep = np.array([e in envs_of_policy for e in env])
    fell_len = np.array(
        [episodes.get((int(e), int(k)), (0, np.inf)) for e, k in zip(env, episode, strict=True)]
    )
    label = ((fell_len[:, 0] == 1) & (t >= fell_len[:, 1] - 1.0)).astype(np.float32)
    x = np.concatenate([states["obs"][:, :-1].astype(np.float32), states["force"][:, None]], 1)[
        keep
    ]
    eps, level, label, env = states["eps"][keep], states["level"][keep], label[keep], env[keep]
    rng = np.random.default_rng(0)
    test_envs = set(
        rng.choice(
            sorted(set(env.tolist())), size=max(1, len(set(env.tolist())) // 5), replace=False
        ).tolist()
    )
    test = np.array([e in test_envs for e in env])
    mean, std = x[~test].mean(0), x[~test].std(0) + 1e-6
    xt = torch.tensor((x - mean) / std)
    et, yt = torch.tensor(eps), torch.tensor(label)
    results = {
        "samples": int(len(label)),
        "positives": float(label.mean()),
        "test_envs": len(test_envs),
    }
    grid = torch.tensor(sorted(set(np.round(eps, 3).tolist())), dtype=torch.float32)
    for name, model in (("plain", Plain(x.shape[1])), ("monotone", Monotone(x.shape[1]))):
        torch.manual_seed(0)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        train = torch.tensor(~test)
        idx = train.nonzero().flatten()
        pos_weight = torch.tensor((1 - label[~test].mean()) / max(label[~test].mean(), 1e-6))
        for _ in range(6):
            perm = idx[torch.randperm(len(idx))]
            for b in perm.split(4096):
                loss = nn.functional.binary_cross_entropy_with_logits(
                    model(xt[b], et[b]), yt[b], pos_weight=pos_weight.sqrt()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        with torch.no_grad():
            te = torch.tensor(test)
            p = torch.sigmoid(model(xt[te], et[te])).numpy()
            # monotonicity at fixed states: risk on the whole eps grid
            sub = xt[te][:: max(1, int(te.sum()) // 5000)]
            risk = torch.stack(
                [torch.sigmoid(model(sub, torch.full((len(sub),), float(g)))) for g in grid], 1
            )
            rises = (risk[:, 1:] > risk[:, :-1] + 1e-3).float().mean().item()
            # per (level, eps) cell: mean predicted risk vs the empirical rate of falling within 1 s
            cells, calibration = {}, []
            for lv in sorted(set(level[test].tolist())):
                pred, emp = [], []
                for g in sorted(set(eps[test].tolist())):
                    m = (level[test] == lv) & (eps[test] == g)
                    if m.sum() > 50:
                        pred.append(p[m].mean())
                        emp.append(label[test][m].mean())
                        calibration.append(
                            {
                                "level": lv,
                                "eps": g,
                                "predicted": float(pred[-1]),
                                "measured": float(emp[-1]),
                            }
                        )
                cells[f"{lv:g}"] = spearman(np.array(pred), np.array(emp))
        results[name] = {
            "auc": auc(p, label[test]),
            "brier": float(np.mean((p - label[test]) ** 2)),
            # off the data: each state was recorded under one eps, so this is extrapolation, not a robot finding
            "eps_pairs_rising_extrapolated": rises,
            "cell_rank_spearman_by_level": cells,
            "cell_calibration_abs_err": float(
                np.mean([abs(c["predicted"] - c["measured"]) for c in calibration])
            ),
            "cell_calibration": calibration,
        }
    (out / "safety_head.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))  # noqa: T201


if __name__ == "__main__":
    main(sys.argv[1:])
