"""What a real robot knows of its state: noisy readings that arrive late; and the log with that delay undone."""

import torch
from sim import ACTION_SCALE, DT, MOTOR_STEPS, Sim, State, by_leg, product, rotate, rotate_inv

# at most, of each reading: the noise the start policy was trained with (Isaac Lab's velocity task)
WHITE = [0.1] * 3 + [0.2] * 3 + [0.05] * 2 + [0.005] + [0.01] * 12 + [1.5] * 12
LEGS_TIME = 0.5  # [s] over which the standing feet correct the height
# the state estimate's slow errors: standard deviations of the velocity [m/s], tilt [rad] and height [m]
SLOW, SLOW_TIME = [0.05] * 3 + [0.01] * 2 + [0.01], 2.0  # [s] they last


class Sensors:
    """The robots' readings of `q` and `v`: noisy, with slow errors too if `slow`, `delay` control steps old.

    With `legs`, the height is what legs and inertial sensors tell: over the feet that stand, not over the ground's
    surface, so a robot that sinks does not know.
    """

    def __init__(self, delay: int = 0, slow: bool = False, legs: Sim | None = None) -> None:
        self.delay, self.slow, self.legs = delay, float(slow), legs
        self.sunk: torch.Tensor | None = None
        self.drift: torch.Tensor | None = None
        self.past: list[State] = []

    def read(self, s: State, fresh: torch.Tensor) -> State:
        """Call once per control step; `fresh`: the robots that were reset into this state."""
        q, v, n = s["q"], s["v"], len(s["q"])
        keep, new = torch.exp(torch.tensor(-DT / SLOW_TIME)), torch.randn(n, 6, device=q.device)
        old = new if self.drift is None else keep * self.drift + (1 - keep**2).sqrt() * new
        self.drift = torch.where(fresh[:, None], new, old)
        error = q.new_tensor(WHITE) * (2 * torch.rand(n, len(WHITE), device=q.device) - 1)
        vel, spin, tilt, height, pos, speed = error.split([3, 3, 2, 1, 12, 12], 1)
        slow = self.slow * self.drift * q.new_tensor(SLOW)
        vel, tilt, height = vel + slow[:, :3], tilt + slow[:, 3:5], height + slow[:, 5:]
        if self.legs is not None:
            depth = self.legs.feet(q, v)[0][..., 2:].amin(1).clamp(max=0)
            before = torch.zeros_like(depth) if self.sunk is None else self.sunk * ~fresh[:, None]
            self.sunk = before + (depth - before) * DT / LEGS_TIME
            height = height - self.sunk
        turn = torch.cat([torch.ones_like(height), tilt / 2, torch.zeros_like(height)], 1)
        quat = torch.nn.functional.normalize(product(q[:, 3:7], turn), dim=1)
        world = rotate(quat, rotate_inv(q[:, 3:7], v[:, :3]) + vel)
        now = dict(
            q=torch.cat([q[:, :2], q[:, 2:3] + height, quat, q[:, 7:] + pos], 1),
            v=torch.cat([world, v[:, 3:6] + spin, v[:, 6:] + speed], 1),
        )
        past = self.past[-self.delay :] if self.delay and self.past else [now] * self.delay
        past = [{k: torch.where(fresh[:, None], now[k], x[k]) for k in now} for x in past]
        self.past = [*past, now]
        return self.past[0]


@torch.no_grad()
def motor_memory(sim: Sim, q: torch.Tensor, v: torch.Tensor, act: torch.Tensor) -> State:
    """The motor network's memory along a walk, which no sensor reads: run on the joints' readings."""
    s = sim.rest(1)
    h, c = [s["h"]], [s["c"]]
    target = sim.q0 + ACTION_SCALE * by_leg(act)
    for t in range(len(q) - 1):
        for i in range(MOTOR_STEPS):
            between = {k: torch.lerp(x[t], x[t + 1], i / MOTOR_STEPS)[None] for k, x in (("q", q), ("v", v))}  # fmt: skip
            _, s["h"], s["c"] = sim.torque(s | between, target[t : t + 1])
        h.append(s["h"])
        c.append(s["c"])
    return dict(h=torch.cat(h), c=torch.cat(c))


def restore(sim: Sim, log: State, delay: int) -> State:
    """The log with each action beside the state it was taken in, if readings are `delay` steps old."""
    n, walks = len(log["fresh"]), []
    begins = [i for i in range(n) if i == 0 or log["fresh"][i]]
    for a, b in zip(begins, [*begins[1:], n], strict=True):
        if b - a < delay + 10:
            continue
        q, v = log["q"][a + delay : b], log["v"][a + delay : b]
        walk = {k: log[k][a : b - delay] for k in ("act", "last", "fresh", "warm")}
        walks.append(walk | dict(q=q, v=v) | motor_memory(sim, q, v, walk["act"]))
    if not walks:
        raise ValueError("the robot was reset too often to learn from this log")
    return {k: torch.cat([w[k] for w in walks]) for k in walks[0]}
