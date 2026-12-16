"""What the simulator misses, learned from a log by small networks, frozen while the policy adapts.

`Velocity` is Learning on the Fly's residual for a legged robot: a correction of every velocity after each control
step, from the state and the action. `Contact` replaces the simulated friction: a force on each foot, from that leg's
state; its simulator keeps the ground's normal force but almost no friction. It is fitted through the engine.
"""

import time

import torch
from identify import windows
from learn import Clip, mlp
from sim import DT, Sim, product, rotate, rotate_inv

BARE = (0.02, 0.02, 1.0, 0.0, 0.0)  # the ground under `Contact`: no friction, nothing else fitted
FORCE = 100.0  # [N]


def up_vector(qpos):
    return rotate_inv(
        qpos[:, 3:7], torch.zeros_like(qpos[:, :3]) + qpos.new_tensor([0.0, 0.0, 1.0])
    )


def body_velocity(qpos, qvel):
    return torch.cat([rotate_inv(qpos[:, 3:7], qvel[:, :3]), qvel[:, 3:]], 1)


class Ensemble(torch.nn.Module):
    def __init__(self, inputs, outputs, members=3):
        super().__init__()
        self.nets = torch.nn.ModuleList(mlp([inputs, 128, 128, outputs]) for _ in range(members))
        for net in self.nets:
            net[-1].weight.data *= 0.01
            net[-1].bias.data.zero_()

    def forward(self, x):
        return torch.stack([net(x) for net in self.nets])


class Velocity:
    """The velocity change [body frame] the simulator misses in one control step."""

    def __init__(self, sim: Sim, shuffle=False):
        """With `shuffle`, the control: corrections of the same size, unrelated to the state they are given for."""
        self.sim, self.net, self.shuffle = sim, Ensemble(65, 18).to(sim.device), shuffle
        self.scale = torch.ones(18, device=sim.device)

    def features(self, s, target):
        q, n = s["qpos"], len(target)
        quat = q[:, None, 3:7].expand(n, 4, 4)
        foot_vel = rotate_inv(quat.flatten(0, 1), s["foot_vel"].flatten(0, 1)).view(n, 12)
        height = 20 * (s["foot_pos"][..., 2] - 0.03)
        return torch.cat([
            10 * (q[:, 2:3] - 0.5), up_vector(q), body_velocity(q, s["qvel"])[:, :6], 2 * (q[:, 7:] - self.sim.q0),
            0.1 * s["qvel"][:, 6:], 2 * (target - q[:, 7:]), height.clamp(-3, 3), foot_vel,
            *([height.clamp(-1, 0).abs()[:, :3]]),
        ], 1)  # fmt: skip

    def foot_force(self, s, target):  # noqa: ARG002
        return 0.0

    def correct(self, s, target, n):
        with torch.no_grad():
            x = {k: v.detach() for k, v in s.items()}
            d = self.net(self.features(x, target.detach())).mean(0).clamp(-3, 3) * self.scale
            lin = rotate(n["qpos"][:, 3:7], d[:, :3])
            dv = torch.cat([lin, d[:, 3:]], 1)
            turn = torch.cat([torch.ones_like(d[:, :1]), DT / 4 * d[:, 3:6]], 1)
            quat = torch.nn.functional.normalize(product(n["qpos"][:, 3:7], turn), dim=1)
            dq = torch.cat([DT / 2 * lin, quat - n["qpos"][:, 3:7], DT / 2 * d[:, 6:]], 1)
        return n["qpos"] + dq, n["qvel"] + dv

    def fit(self, logs, ground, steps=100, decay=1e-2):
        data = [windows(self.sim, log, 1) for log in logs]
        s = {k: torch.cat([d[0][k] for d in data]) for k in data[0][0]}
        act, qvel = torch.cat([d[1][:, 0] for d in data]), torch.cat([d[3][:, 0] for d in data])
        qpos = torch.cat([d[2][:, 0] for d in data])
        target = self.sim.q0 + 0.5 * act
        with torch.no_grad():
            self.sim.residual = None
            n = self.sim.physics(s, target, ground.expand(len(act), 5).contiguous())
            y = body_velocity(qpos, qvel) - body_velocity(n["qpos"], n["qvel"])
            self.scale = y.abs().quantile(0.8, 0).clamp(min=1e-3)
            x, y = self.features(s, target), (y / self.scale).clamp(-3, 3)
        if self.shuffle:
            y = y[torch.randperm(len(y), device=y.device)]
        opt = torch.optim.AdamW(self.net.parameters(), 1e-3, weight_decay=decay)
        for _ in range(steps):
            i = torch.randint(len(x), (256,), device=x.device)
            loss = (self.net(x[i]) - y[i]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


class Contact:
    """The force of the ground on each foot [body frame] beyond a frictionless rigid floor; one network for all legs."""

    def __init__(self, sim: Sim):
        self.sim, self.net = sim, Ensemble(24, 3).to(sim.device)

    def foot_force(self, s, target):
        q, v, n = s["qpos"], s["qvel"], len(target)
        quat = q[:, None, 3:7].expand(n, 4, 4)
        vel = rotate_inv(quat.flatten(0, 1), s["foot_vel"].flatten(0, 1)).view(n, 4, 3)
        height = 20 * (s["foot_pos"][..., 2:3] - 0.03)
        leg = torch.eye(4, device=q.device).expand(n, 4, 4)
        x = torch.cat([
            height.clamp(-3, 3), 2 * vel.clamp(-3, 3), up_vector(q)[:, None].expand(n, 4, 3),
            body_velocity(q, v)[:, None, :3].expand(n, 4, 3), 2 * (q[:, 7:] - self.sim.q0).view(n, 4, 3),
            0.1 * v[:, 6:].view(n, 4, 3), 4 * (target - q[:, 7:]).view(n, 4, 3), leg, height.clamp(-0.1, 0),
        ], -1)  # fmt: skip
        near = torch.sigmoid(10 * (0.5 - height))  # no force on a foot more than ~2.5 cm up
        f = FORCE * near * self.net(x).mean(0).clamp(-4, 4)
        return rotate(quat, f)

    def correct(self, s, target, n):  # noqa: ARG002
        return n["qpos"], n["qvel"]

    def fit(self, logs, ground, seconds=8.0, k=5):
        data = [windows(self.sim, log, k) for log in logs]
        s0 = {n: torch.cat([d[0][n] for d in data]) for n in data[0][0]}
        act, qpos, qvel = (torch.cat([d[i] for d in data]) for i in (1, 2, 3))
        scale = torch.tensor([0.1] * 3 + [0.3] * 3 + [1.0] * 12, device=act.device)
        opt, t0, self.sim.residual = (
            torch.optim.Adam(self.net.parameters(), 2e-3),
            time.time(),
            self,
        )
        while time.time() - t0 < seconds:
            i = torch.randint(len(act), (256,), device=act.device)
            s, loss, g = {n: v[i] for n, v in s0.items()}, 0.0, ground.expand(256, 5).contiguous()
            for t in range(k):
                s = self.sim.physics(s, self.sim.q0 + 0.5 * act[i, t], g)
                s["qpos"], s["qvel"] = Clip.apply(3.0, s["qpos"], s["qvel"])
                e = ((s["qvel"] - qvel[i, t]) / scale).square().mean(1)
                e = e + ((s["qpos"][:, 7:] - qpos[i, t, 7:]) / 0.03).square().mean(1)
                loss = loss + torch.log1p(e).mean()
            opt.zero_grad()
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            if torch.isfinite(norm):
                opt.step()
