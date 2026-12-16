"""ANYmal C walking in NablaEngine: the differentiable simulator that adaptation trains in.

A ground is a row of GROUND parameters per world; the model is feet-only contact on a plane.
"""

import os
from pathlib import Path

import mujoco
import numpy as np
import torch
from nablaengine import torch_ffi
from nablaengine.params import PhysicsParams

ROOT = Path(os.environ.get("NABLA_ROOT", Path(torch_ffi.__file__).parents[2]))
XML = ROOT / "fixtures/robots/anymal_c/anymal_c_flat.xml"
LEGS = ("LF", "RF", "LH", "RH")
SHANKS = [f"{leg}_SHANK" for leg in LEGS]
Q0 = np.array([0, 0.4, -0.8, 0, 0.4, -0.8, 0, -0.4, 0.8, 0, -0.4, 0.8], np.float32)
HEIGHT, FOOT_RADIUS = 0.55, 0.03
KP, KV, ACTION_SCALE = 80.0, 2.0, 0.5
DT, SUBSTEPS = 0.02, 4
GAIT_HZ, CLEARANCE = 1.5, 0.08
GAIT_OFFSET = (0.0, 0.5, 0.5, 0.0)  # trot, in LEGS order

# friction, contact time constant [s], contact damping ratio, constant force on the base [N, down],
# drag on a foot below the surface [N s/m^2]
GROUND = ("mu", "timeconst", "dampratio", "load", "drag")
NOMINAL = (0.8, 0.02, 1.0, 0.0, 0.0)


def robot_model() -> mujoco.MjModel:
    m = mujoco.MjModel.from_xml_path(str(XML))
    m.opt.timestep = DT / SUBSTEPS
    m.opt.impratio = 10
    m.actuator_gainprm[:, 0] = KP
    m.actuator_biasprm[:, 1], m.actuator_biasprm[:, 2] = -KP, -KV
    m.dof_damping[:] = 0
    m.dof_frictionloss[:] = 0
    m.pair_solref[:] = (0.02, 1.0)
    m.pair_solimp[:] = (0.9, 0.95, 0.001, 0.5, 2)
    m.pair_dim[:] = 3
    return m


def rotate_inv(quat, v):
    """World vector to the body frame; quat is w x y z."""
    w, u = quat[:, :1], -quat[:, 1:]
    t = 2 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def rotate(quat, v):
    w, u = quat[..., :1], quat[..., 1:]
    t = 2 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def product(a, b):
    """Quaternion product, w x y z."""
    w, x, y, z = a.unbind(-1)
    r, i, j, k = b.unbind(-1)
    return torch.stack(
        [
            w * r - x * i - y * j - z * k,
            w * i + x * r + y * k - z * j,
            w * j - x * k + y * r + z * i,
            w * k + x * j - y * i + z * r,
        ],
        -1,
    )


class Sim:
    """Physics, observation and reward; a state is a dict of tensors with the worlds first."""

    def __init__(self, device="cuda"):
        self.m, self.device = robot_model(), device
        self.params = PhysicsParams(("foot_solref", "xfrc"), xfrc_bodies=("base", *SHANKS))
        torch_ffi.init(model=self.m, foot_pairs=[0, 1, 2, 3], com_body="base", params=self.params)
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
        self.q0 = t(Q0)
        links = [[self.m.body(f"{leg}_{b}").id for leg in LEGS] for b in ("HIP", "THIGH", "SHANK")]
        self.link_pos, self.link_quat = t(self.m.body_pos[links]), t(self.m.body_quat[links])
        self.link_axis = t(self.m.jnt_axis[self.m.body_jntadr[links]])
        self.foot_offset = t([self.m.geom(f"{s}_foot").pos for s in SHANKS])
        self.base_com = t(self.m.body("base").ipos)
        self.gait_offset = t(GAIT_OFFSET)
        self.nominal = t(NOMINAL)
        self.residual = None  # what the physics misses (`residual`)

    def feet(self, qpos):
        """Foot centres, world frame. (The engine's own kinematics output has non-finite gradients on this robot.)"""
        n = len(qpos)
        quat = qpos[:, None, 3:7].expand(n, 4, 4)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        pos = qpos[:, None, :3].expand(n, 4, 3)
        for j in range(3):
            pos = pos + rotate(quat, self.link_pos[j].expand(n, 4, 3))
            a = qpos[:, 7 + j :: 3, None] / 2
            turn = torch.cat([torch.cos(a), torch.sin(a) * self.link_axis[j]], -1)
            quat = product(product(quat, self.link_quat[j].expand(n, 4, 4)), turn)
        return pos + rotate(quat, self.foot_offset.expand(n, 4, 3))

    def com(self, ground, foot_pos, foot_vel, foot_force=0.0):
        """The engine's per-world parameter row: COM offset, foot_solref, and the external forces."""
        n = len(ground)
        x = torch.zeros(n, 5, 9, device=self.device)
        x[:, 0, 6:] = self.base_com
        x[:, 1:, 6:] = self.foot_offset
        depth = (FOOT_RADIUS - foot_pos[..., 2]).clamp(min=0)
        f = -ground[:, None, 4:5] * depth[..., None] * foot_vel
        x[:, 1:, :3] = f + foot_force
        x[:, 0, 2] = -ground[:, 3]
        return torch.cat([torch.zeros(n, 3, device=self.device), ground[:, 1:3], x.flatten(1)], 1)

    def physics(self, s, target, ground):
        """One control step towards the joint targets."""
        force = self.residual.foot_force(s, target) if self.residual else 0.0
        com = self.com(ground, s["foot_pos"].detach(), s["foot_vel"].detach(), force)
        q, v, w = torch_ffi.step(
            s["qpos"],
            s["qvel"],
            s["warm"],
            target,
            ground[:, 0].contiguous(),
            com,
            iterations=10,
            substeps=SUBSTEPS,
        )
        if self.residual:
            q, v = self.residual.correct(s, target, dict(qpos=q, qvel=v))
        pos = self.feet(q)
        vel = (pos.detach() - s["foot_pos"].detach()) / DT
        return dict(qpos=q, qvel=v, warm=w, foot_pos=pos, foot_vel=vel)

    def with_feet(self, qpos, qvel):
        pos = self.feet(qpos)
        return dict(
            qpos=qpos, qvel=qvel, warm=torch.zeros_like(qvel), foot_pos=pos, foot_vel=0 * pos
        )

    def reset(self, n, noise=1.0):
        d = self.device
        u = lambda *s: 2 * torch.rand(*s, device=d) - 1  # noqa: E731
        yaw = np.pi * u(n)
        qpos = torch.zeros(n, 19, device=d)
        qpos[:, 2] = HEIGHT
        qpos[:, 3], qpos[:, 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
        qpos[:, 7:] = self.q0 + 0.1 * noise * u(n, 12)
        qvel = torch.zeros(n, 18, device=d)
        qvel[:, :6] = 0.3 * noise * u(n, 6)
        s = self.with_feet(qpos, qvel)
        s["act"] = torch.zeros(n, 12, device=d)
        s["phase"] = torch.rand(n, device=d)
        s["cmd"] = u(n, 3) * torch.tensor([1.0, 0.5, 1.0], device=d)
        s["t"] = torch.zeros(n, device=d)
        return s

    def obs(self, s):
        quat = s["qpos"][:, 3:7]
        quat = quat / quat.norm(dim=1, keepdim=True)
        up = torch.zeros_like(s["qpos"][:, :3]) + torch.tensor([0.0, 0.0, 1.0], device=self.device)
        a = 2 * np.pi * s["phase"][:, None]
        return torch.cat(
            [
                2 * rotate_inv(quat, s["qvel"][:, :3]),
                0.25 * s["qvel"][:, 3:6],
                rotate_inv(quat, up),
                s["cmd"],
                s["qpos"][:, 7:] - self.q0,
                0.05 * s["qvel"][:, 6:],
                s["act"],
                torch.sin(a),
                torch.cos(a),
            ],
            1,
        )

    def step(self, s, act, ground):
        n = self.physics(s, self.q0 + ACTION_SCALE * act, ground)
        n["act"], n["cmd"], n["t"] = act, s["cmd"], s["t"] + DT
        n["phase"] = (s["phase"] + GAIT_HZ * DT) % 1
        quat = n["qpos"][:, 3:7]
        v, w = rotate_inv(quat, n["qvel"][:, :3]), n["qvel"][:, 3:6]
        g = rotate_inv(
            quat, torch.zeros_like(v) + torch.tensor([0.0, 0.0, 1.0], device=self.device)
        )
        ev = (v[:, :2] - s["cmd"][:, :2]).square().sum(1)
        ew = (w[:, 2] - s["cmd"][:, 2]).square()
        swing = torch.sin(2 * np.pi * (n["phase"][:, None] + self.gait_offset)).clamp(min=0)
        foot = (n["foot_pos"][..., 2] - FOOT_RADIUS - CLEARANCE * swing).square().sum(1)
        reward = (
            1.0
            + torch.exp(-ev / 0.25)
            + 0.5 * torch.exp(-ew / 0.25)
            - 0.3 * ev
            - 0.1 * ew
            - 1.0 * v[:, 2].square()
            - 0.05 * w[:, :2].square().sum(1)
            - 3.0 * g[:, :2].square().sum(1)
            - 20.0 * (n["qpos"][:, 2] - HEIGHT + 0.03).square()
            - 30.0 * foot
            - 0.02 * (act - s["act"]).square().sum(1)
            - 0.02 * (n["qpos"][:, 7:] - self.q0).square().sum(1)
        )
        with torch.no_grad():
            bad = ~(torch.isfinite(n["qpos"]).all(1) & torch.isfinite(n["qvel"]).all(1))
            fell = (n["qpos"][:, 2] < 0.3) | (g[:, 2] < 0.5) | bad | (n["qvel"].abs().amax(1) > 60)
        return n, torch.where(bad, 0.0, reward), fell
