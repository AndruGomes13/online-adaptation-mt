"""Low-friction detector from proprioception: 0.5 s of the policy observation -> P(friction under the robot < 0.5).

Trained on a lane recording (peer-check patch 8), split by robot; evaluated per step on held-out robots and on another
recording (other segment order, other seed). Saves a TorchScript module taking (envs, W, F) windows.
"""

import sys

import numpy as np
import torch
from torch import nn

W = 25  # steps (0.5 s at 50 Hz)
KEEP = [i for i in range(48) if i not in (9, 10, 11)]  # drop the velocity command


def windows(d, robots, stride=2):
    obs = d["obs"][:, :, KEEP].astype(np.float32)
    alive = d["alive"]
    lab = (d["mu"].astype(np.float32) < 0.5).astype(np.float32)
    idx = []
    for r in robots:
        ok = alive[:, r]
        # a window counts if the robot was alive over all of it
        run = np.convolve(ok.astype(int), np.ones(W, int), "valid") == W
        ts = np.nonzero(run)[0][::stride] + W - 1
        idx += [(t, r) for t in ts]
    idx = np.array(idx)
    return obs, lab, idx


def batch(obs, lab, idx, sel):
    t, r = idx[sel, 0], idx[sel, 1]
    x = np.stack([obs[t - W + 1 + k, r] for k in range(W)], 1)  # (b, W, F)
    return torch.from_numpy(x), torch.from_numpy(lab[t, r])


class Det(nn.Module):
    def __init__(self, f, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean))
        self.register_buffer("std", torch.as_tensor(std))
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(W * f, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 1))

    def forward(self, x):
        return torch.sigmoid(self.net((x - self.mean) / self.std)).squeeze(-1)


def evaluate(model, obs, lab, idx, name):
    ps, ys = [], []
    with torch.no_grad():
        for s in np.array_split(np.arange(len(idx)), max(1, len(idx) // 8192)):
            x, y = batch(obs, lab, idx, s)
            ps.append(model(x).numpy())
            ys.append(y.numpy())
    p, y = np.concatenate(ps), np.concatenate(ys)
    pred = p > 0.5
    tpr = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
    fpr = (pred & (y == 0)).sum() / max((y == 0).sum(), 1)
    print(f"{name}: n {len(y)}  low-friction share {y.mean():.3f}  acc {(pred == y).mean():.3f}  TPR {tpr:.3f}  FPR {fpr:.3f}")


def main(train_path, test_path=None, out="detector.pt"):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    d = np.load(train_path)
    robots = np.arange(d["obs"].shape[1])
    rng.shuffle(robots)
    val_r, tr_r = robots[: len(robots) // 5], robots[len(robots) // 5 :]
    obs, lab, tr = windows(d, tr_r)
    _, _, va = windows(d, val_r)
    f = len(KEEP)
    mean = obs[:, tr_r].reshape(-1, f).mean(0)
    std = obs[:, tr_r].reshape(-1, f).std(0) + 1e-3
    model = Det(f, mean, std)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    pos = lab[tr[:, 0], tr[:, 1]].mean()
    w = torch.tensor([(1 - pos) / pos])  # balance the rare low-friction steps
    for it in range(4000):
        sel = rng.integers(0, len(tr), 1024)
        x, y = batch(obs, lab, tr, sel)
        logit = model.net((x - model.mean) / model.std).squeeze(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(logit, y, pos_weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % 1000 == 0:
            print(it, round(loss.item(), 4), flush=True)
    model.eval()
    evaluate(model, obs, lab, va, "held-out robots (same recording)")
    if test_path:
        dt = np.load(test_path)
        o2, l2, i2 = windows(dt, np.arange(dt["obs"].shape[1]))
        evaluate(model, o2, l2, i2, "other recording (other order and seed)")
    torch.save({"state": model.state_dict(), "W": W, "keep": KEEP}, out)
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
