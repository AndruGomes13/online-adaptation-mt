"""The repo's ANYmal-D in NablaEngine: Isaac Lab's robot, motor network and solver step, on a flat floor.

The model is the one Newton exports (`arena.make_env`), with only the feet colliding. Joints are in its order (by
leg) in a state, in `JOINT_NAMES` order (by joint) in actions and observations.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import torch
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_assets.robots.anymal import ANYDRIVE_3_LSTM_ACTUATOR_CFG as MOTOR
from nablaengine import torch_ffi
from nablaengine.params import PhysicsParams

LEGS = ("LF", "LH", "RF", "RH")
Q0 = (0, 0.4, -0.8, 0, -0.4, 0.8, 0, 0.4, -0.8, 0, -0.4, 0.8)
ACTION_SCALE = 0.5
DT, MOTOR_STEPS, SUBSTEPS = 0.02, 4, 2  # control step [s], motor steps in it, solver steps in those

RIGID = (0.005, 1.375)  # time constant [s] and damping ratio of the arena's rigid contacts

State = dict[str, torch.Tensor]


# [m] the arena's contact margin: robot and ground collide as if each were this much thicker. Here the feet are, and
# heights count from the thickened ground (`arena.robot_state`).
MARGIN = 0.01


def robot_model(exported: Path) -> mujoco.MjModel:
    """The robot of an exported scene on a plane; its feet, fused into the shanks, are the only colliders."""
    scene = ET.parse(exported).getroot()
    base = next(b for b in scene.iter("body") if b.get("name", "").endswith("_Robot_base"))
    prefix = base.get("name", "").removesuffix("base")
    base.set("pos", "0 0 0")
    for body in base.iter("body"):
        name = body.get("name", "").removeprefix(prefix)
        body.set("name", name)
        for joint in body.findall("joint"):
            joint.set("name", joint.get("name", "")[-6:] if name != "base" else "free")
        for geom in body.findall("geom"):
            if name.endswith("FOOT"):
                geom.set("name", name)
                geom.set("size", str(float(geom.get("size", "")) + MARGIN))
                geom.set("contype", "0")
                geom.set("conaffinity", "0")
            else:
                body.remove(geom)
    root = ET.Element("mujoco")
    ET.SubElement(root, "compiler", angle="radian", fusestatic="true")
    step = str(DT / MOTOR_STEPS / SUBSTEPS)
    ET.SubElement(
        root, "option", timestep=step, cone="pyramidal", integrator="implicitfast", tolerance="1e-6"
    )
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="50 50 1", contype="0")
    world.append(base)
    contact, actuator = ET.SubElement(root, "contact"), ET.SubElement(root, "actuator")
    for leg in LEGS:
        ET.SubElement(
            contact, "pair", geom1="floor", geom2=f"{leg}_FOOT", condim="3", solref="0.005 1.375"
        )
        for joint in ("HAA", "HFE", "KFE"):
            ET.SubElement(actuator, "motor", name=f"{leg}_{joint}", joint=f"{leg}_{joint}")
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def by_leg(x: torch.Tensor) -> torch.Tensor:
    """(.., 12) in `JOINT_NAMES` order to the model's."""
    return x.unflatten(-1, (3, 4)).transpose(-1, -2).flatten(-2)


def by_joint(x: torch.Tensor) -> torch.Tensor:
    return x.unflatten(-1, (4, 3)).transpose(-1, -2).flatten(-2)


def rotate(quat: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Body to world; quaternions are w x y z."""
    w, u = quat[..., :1], quat[..., 1:]
    t = 2 * torch.linalg.cross(u, v)
    return v + w * t + torch.linalg.cross(u, t)


def rotate_inv(quat: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return rotate(torch.cat([quat[..., :1], -quat[..., 1:]], -1), v)


def product(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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
    """Physics; a state holds the worlds' `q`, `v`, solver warm start `warm` and motor memory `h`, `c`."""

    def __init__(self, exported: Path, device: str = "cuda:0") -> None:
        self.device, self.m = device, robot_model(exported)
        m, shanks = self.m, [f"{leg}_SHANK" for leg in LEGS]
        params = PhysicsParams(("foot_solref", "xfrc"), xfrc_bodies=tuple(shanks))
        torch_ffi.init(device, model=m, foot_pairs=[0, 1, 2, 3], com_body="base", params=params)

        def t(x: object) -> torch.Tensor:
            return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)

        self.q0 = t(Q0)
        links = [[m.body(f"{leg}_{b}").id for leg in LEGS] for b in ("HIP", "THIGH", "SHANK")]
        self.link_pos, self.link_quat = t(m.body_pos[links]), t(m.body_quat[links])
        self.link_axis = t(m.jnt_axis[m.body_jntadr[links]])
        self.foot_offset = t([m.geom(f"{leg}_FOOT").pos for leg in LEGS])
        self.radius = float(m.geom("LF_FOOT").size[0])
        self.base_com = t(m.body("base").ipos)
        self.motor = torch.jit.load(retrieve_file_path(MOTOR.network_file), map_location=device)
        self.motor.train()  # cuDNN has no backward in eval mode
        for weight in self.motor.parameters():
            weight.requires_grad_(False)
        # the ground: a floor at height `floor`, rigid or with another MuJoCo `solref`, and the learned resistance on each leg (`contact.Contact`)
        self.floor, self.contact = 0.0, None
        self.solref = t(RIGID)

    def rest(self, n: int) -> State:
        d = self.device
        q = torch.zeros(n, 19, device=d)
        q[:, 3], q[:, 7:] = 1.0, self.q0
        memory = torch.zeros(n, 12, 2, 8, device=d)
        v = torch.zeros(n, 18, device=d)
        return dict(q=q, v=v, warm=v.clone(), h=memory, c=memory.clone())

    def observe(self, s: State, command: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        """The policy's observation of a state, or of a reading of it, without noise."""
        joints = [by_joint(s["q"][:, 7:] - self.q0), by_joint(s["v"][:, 6:])]
        return torch.cat([*self.body(s), command, *joints, last], 1)

    def body(self, s: State) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The base's velocity (of its centre of mass, as Isaac Lab's), turn rate and gravity, in its own frame."""
        q, v = s["q"], s["v"]
        w, down = v[:, 3:6], q.new_tensor([0.0, 0.0, -1.0]).expand(len(q), 3)
        vel = rotate_inv(q[:, 3:7], v[:, :3]) + torch.linalg.cross(w, self.base_com.expand_as(w))
        return vel, w, rotate_inv(q[:, 3:7], down)

    def feet(self, q: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """The lowest point of each foot and its velocity (world), the knees' heights and the shanks' turn rates."""
        n = len(q)
        quat = torch.nn.functional.normalize(q[:, None, 3:7], dim=-1).expand(n, 4, 4)
        pos, vel = q[:, None, :3].expand(n, 4, 3), v[:, None, :3].expand(n, 4, 3)
        spin = rotate(quat, v[:, None, 3:6].expand(n, 4, 3))
        knee = pos[..., 2]
        for j in range(3):
            arm = rotate(quat, self.link_pos[j].expand(n, 4, 3))
            pos, vel = pos + arm, vel + torch.linalg.cross(spin, arm)
            quat = product(quat, self.link_quat[j].expand(n, 4, 4))
            axis = rotate(quat, self.link_axis[j].expand(n, 4, 3))
            spin = spin + axis * v[:, 6 + j :: 3, None]
            half = q[:, 7 + j :: 3, None] / 2
            quat = product(quat, torch.cat([half.cos(), half.sin() * self.link_axis[j]], -1))
            knee = pos[..., 2]
        arm = rotate(quat, self.foot_offset.expand(n, 4, 3)) - q.new_tensor([0, 0, self.radius])
        return pos + arm, vel + torch.linalg.cross(spin, arm), knee, spin

    def torque(self, s: State, target: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Isaac Lab's `ActuatorNetLSTM`: the motors' torques and their new memory."""
        n, vel = len(target), s["v"][:, 6:]
        x = torch.stack([target - s["q"][:, 7:], vel], -1).view(-1, 1, 2)
        memory = [s[k].flatten(0, 1).transpose(0, 1).contiguous() for k in ("h", "c")]
        tau, memory = self.motor(x, tuple(memory))
        h, c = (m.transpose(0, 1).reshape(n, 12, 2, 8) for m in memory)
        stall, effort, speed = (
            MOTOR.saturation_effort,
            MOTOR.actuator_effort_limit,
            MOTOR.actuator_velocity_limit,
        )
        v = vel.clamp(-speed * (1 + effort / stall), speed * (1 + effort / stall)) / speed
        high, low = (stall * (1 - v)).clamp(max=effort), (stall * (-1 - v)).clamp(min=-effort)
        return torch.minimum(torch.maximum(tau.view(n, 12), low), high), h, c

    def step(self, s: State, target: torch.Tensor, mu: torch.Tensor) -> State:
        """One control step toward the joint targets on a floor of friction `mu`; adds the last `tau` and `acc`."""
        n, q, v, warm, h, c = len(target), *(s[k] for k in ("q", "v", "warm", "h", "c"))
        drop = torch.zeros(19, device=self.device)
        drop[2] = self.floor
        solref = self.solref.expand(n, 2)
        tau = acc = torch.zeros_like(target)
        before = self.feet(q, v) if self.contact is not None else None
        for _ in range(MOTOR_STEPS):
            tau, h, c = self.torque(dict(q=q, v=v, h=h, c=c), target)
            point = self.foot_offset.expand(n, 4, 3)  # of each shank, where the wrench acts
            wrench = torch.zeros(n, 4, 6, device=self.device)
            if self.contact is not None:
                wrench = self.contact(q, v, tau, before)
            push = torch.cat([wrench, point], -1)
            com = torch.cat([torch.zeros(n, 3, device=self.device), solref, push.flatten(1)], 1)
            q1, v1, warm = torch_ffi.step(
                q - drop, v, warm, tau, mu, com, iterations=10, substeps=SUBSTEPS
            )
            acc = (v1[:, 6:] - v[:, 6:]) / (DT / MOTOR_STEPS)
            q, v = q1 + drop, v1
        return dict(q=q, v=v, warm=warm, h=h, c=c, tau=tau, acc=acc)
