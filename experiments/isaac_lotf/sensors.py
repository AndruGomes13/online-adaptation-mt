"""What a real robot knows of its state: noisy readings that arrive late; and the log cleaned up after the walk."""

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


def smooth(
    pos: torch.Tensor, vel: torch.Tensor, pos_std: torch.Tensor, vel_std: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Kalman smoother of (time, channel) positions and velocities under random accelerations.

    How large those are is chosen per channel, as what makes the readings likeliest.
    """
    sizes = torch.logspace(-0.5, 3, 15, dtype=torch.double)
    n, c = pos.shape
    z = torch.stack([pos, vel], -1).double().cpu()[:, :, None]  # time, channel, size, 2
    noise = torch.diag_embed(torch.stack([pos_std, vel_std], -1).double().cpu() ** 2)[:, None]
    f = torch.tensor([[1.0, DT], [0.0, 1.0]], dtype=torch.double)
    kick = torch.tensor([DT**2 / 2, DT], dtype=torch.double)
    q = sizes[:, None, None] ** 2 * torch.outer(kick, kick)
    x, p = z[0].expand(c, len(sizes), 2), noise.expand(c, len(sizes), 2, 2)
    likelihood, before, after = torch.zeros(c, len(sizes), dtype=torch.double), [(x, p)], [(x, p)]
    for t in range(1, n):
        x, p = x @ f.T, f @ p @ f.T + q
        before.append((x, p))
        total, miss = p + noise, z[t] - x
        gain = p @ torch.linalg.inv(total)
        surprise = (miss[..., None, :] @ torch.linalg.inv(total) @ miss[..., None])[..., 0, 0]
        likelihood -= (surprise + torch.logdet(total)) / 2
        x, p = x + (gain @ miss[..., None])[..., 0], p - gain @ p
        after.append((x, p))
    out = [x]
    for t in range(n - 2, -1, -1):
        (x, p), (x1, p1) = after[t], before[t + 1]
        back = p @ f.T @ torch.linalg.inv(p1)
        out.append(x + (back @ (out[-1] - x1)[..., None])[..., 0])
    best = torch.stack(out[::-1])[:, torch.arange(c), likelihood.argmax(1)]
    return best[..., 0].to(pos), best[..., 1].to(pos)


def smooth_walk(q: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One walk's readings, without the noise: each position with its own speed."""
    w, x, y, z = q[:, 3:7].unbind(1)
    roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    jump = torch.round((yaw[1:] - yaw[:-1]) / (2 * torch.pi)).cumsum(0)
    yaw = yaw - 2 * torch.pi * torch.cat([jump.new_zeros(1), jump])
    wx, wy, wz = v[:, 3:6].unbind(1)
    yaw_rate = (roll.sin() * wy + roll.cos() * wz) / pitch.cos()
    rates = [wx + pitch.sin() * yaw_rate, roll.cos() * wy - roll.sin() * wz, yaw_rate]
    std = q.new_tensor(WHITE) / 3**0.5
    blind = q.new_tensor([1e3] * 2)  # where it is [m] comes from its velocity
    pos = torch.cat([q[:, :3], torch.stack([roll, pitch, yaw], 1), q[:, 7:]], 1)
    vel = torch.cat([v[:, :3], torch.stack(rates, 1), v[:, 6:]], 1)
    pos_std = torch.cat([blind, std[8:9], std[6:8], std[6:7], std[9:21]])
    pos, vel = smooth(pos, vel, pos_std, torch.cat([std[:6], std[21:]]))
    half = pos[:, 3:6, None] / 2
    turns = torch.cat([half.cos(), half.sin() * torch.eye(3, device=q.device)], -1)
    quat = product(product(turns[:, 2], turns[:, 1]), turns[:, 0])
    roll, pitch = pos[:, 3], pos[:, 4]
    dr, dp, dy = vel[:, 3:6].unbind(1)
    spin = [
        dr - pitch.sin() * dy,
        roll.cos() * dp + roll.sin() * pitch.cos() * dy,
        -roll.sin() * dp + roll.cos() * pitch.cos() * dy,
    ]
    q = torch.cat([q[:, :2], pos[:, 2:3], quat, pos[:, 6:]], 1)
    return q, torch.cat([vel[:, :3], torch.stack(spin, 1), vel[:, 6:]], 1)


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


def restore(sim: Sim, log: State, delay: int, smoothed: bool) -> State:
    """The log with each action beside the state it was taken in, if readings are `delay` steps old."""
    n, walks = len(log["fresh"]), []
    begins = [i for i in range(n) if i == 0 or log["fresh"][i]]
    for a, b in zip(begins, [*begins[1:], n], strict=True):
        if b - a < delay + 10:
            continue
        q, v = log["q"][a + delay : b], log["v"][a + delay : b]
        if smoothed:
            q, v = smooth_walk(q, v)
        walk = {k: log[k][a : b - delay] for k in ("act", "last", "fresh", "warm")}
        walks.append(walk | dict(q=q, v=v) | motor_memory(sim, q, v, walk["act"]))
    if not walks:
        raise ValueError("the robot was reset too often to learn from this log")
    return {k: torch.cat([w[k] for w in walks]) for k in walks[0]}
