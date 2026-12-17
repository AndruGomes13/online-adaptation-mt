"""Does Nabla's ANYmal-D move as the arena's? Replays a robot's log on the ice's own rigid floor (friction 0.1)."""

from pathlib import Path

import cyclopts
import torch
from arena import load_log, windows
from sim import ACTION_SCALE, Sim


@torch.no_grad()
def main(run: Path, friction: float = 0.1, steps: int = 10) -> None:
    sim = Sim((run / "scene.xml").resolve())
    start, after = windows(load_log(run / "log1.pt", sim.device), steps)
    s = start
    mu = torch.full((len(after["act"]),), friction, device=sim.device)
    foot = sim.feet(start["q"], start["v"])[0][..., 2]
    print(  # noqa: T201
        "lowest foot point [mm], quantiles",
        foot.flatten().quantile(foot.new_tensor([0, 0.01, 0.5])) * 1e3,
    )
    moved = start
    for t in range(steps):
        s = sim.step(s, sim.q0 + ACTION_SCALE * after["act"][:, t], mu)
        truth = dict(q=after["q"][:, t], v=after["v"][:, t])
        line = [f"{t + 1:3d}"]
        for name, part in (("v", slice(0, 3)), ("w", slice(3, 6)), ("qd", slice(6, 18))):
            error = (s["v"][:, part] - truth["v"][:, part]).norm(dim=1).median()
            change = (moved["v"][:, part] - truth["v"][:, part]).norm(dim=1).median()
            line.append(f"{name} {error:.4f} (no motion {change:.4f})")
        line.append(f"z {(s['q'][:, 2] - truth['q'][:, 2]).abs().median() * 1e3:.2f} mm")
        print("  ".join(line))  # noqa: T201


if __name__ == "__main__":
    cyclopts.run(main)
