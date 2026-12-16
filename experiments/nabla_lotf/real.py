"""The stand-in for the real robot: MuJoCo C, deliberately unlike `sim.Sim`.

Elliptic cones, a 1 ms step, weaker servos, joint friction and 3 kg the simulator does not know of. Foam and mud are
springs and dampers on each foot, written here, not MuJoCo contacts.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import mujoco
import numpy as np

Q0 = np.array([0, 0.4, -0.8, 0, 0.4, -0.8, 0, -0.4, 0.8, 0, -0.4, 0.8])
FEET = [f"{leg}_SHANK_foot" for leg in ("LF", "RF", "LH", "RH")]
DT, STEPS = 0.02, 20
COMMANDS = np.array(
    [
        [0.5, 0, 0],
        [1.0, 0, 0],
        [-0.5, 0, 0],
        [0, 0.3, 0],
        [0, 0, 0.8],
        [0.5, 0, 0.5],
        [0.3, -0.3, 0],
        [0.7, 0.2, -0.4],
    ]
)
# friction; stiffness [N/m] and damping [N s/m] of a soft ground; drag on a sunk foot [N s/m^2]
GROUNDS = {
    "flat": (0.8, None, None, 0),
    "ice": (0.1, None, None, 0),
    "foam": (0.9, 3000, 100, 0),
    "mud": (0.5, 4000, 300, 2000),
}


class Robot:
    def __init__(self, xml, ground, seed):
        m = mujoco.MjModel.from_xml_path(xml)
        self.mu, self.k, self.c, self.drag = GROUNDS[ground]
        m.opt.timestep, m.opt.cone, m.opt.impratio = DT / STEPS, mujoco.mjtCone.mjCONE_ELLIPTIC, 100
        m.actuator_gainprm[:, 0], m.actuator_biasprm[:, 1], m.actuator_biasprm[:, 2] = 72, -72, -2.4
        m.dof_damping[6:], m.dof_frictionloss[6:] = 0.2, 0.5
        m.body("base").mass += 3.0
        m.pair_solref[:], m.pair_solimp[:] = (0.01, 1.0), (0.9, 0.95, 0.001, 0.5, 2)
        m.pair_dim[:], m.pair_friction[:, :2] = 3, self.mu
        if self.k:
            m.pair_margin[:] = -10  # no MuJoCo contact
        self.m, self.d, self.rng = m, mujoco.MjData(m), np.random.default_rng(seed)
        self.feet = [m.geom(f).id for f in FEET]
        self.reset()

    def reset(self):
        u = lambda *s: self.rng.uniform(-1, 1, s)  # noqa: E731
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[2], self.d.qpos[3:7] = 0.55, (1, 0, 0, 0)
        self.d.qpos[7:] = Q0 + 0.05 * u(12)
        self.act, self.phase = np.zeros(12), self.rng.uniform()
        mujoco.mj_forward(self.m, self.d)

    def soft_ground(self):
        self.d.qfrc_applied[:] = 0
        jac = np.zeros((3, self.m.nv))
        for g in self.feet:
            p = self.d.geom_xpos[g]
            depth = 0.03 - p[2]
            if depth <= 0:
                continue
            mujoco.mj_jac(self.m, self.d, jac, None, p, self.m.geom_bodyid[g])
            v = jac @ self.d.qvel
            f = np.array([0, 0, max(0.0, self.k * depth - self.c * v[2])])
            slip = np.linalg.norm(v[:2])
            f[:2] = -min(self.mu * f[2] / max(slip, 1e-6), 300.0) * v[:2]
            self.d.qfrc_applied += jac.T @ (f - self.drag * depth * v)

    def obs(self, cmd):
        r = np.zeros(9)
        mujoco.mju_quat2Mat(r, self.d.qpos[3:7])
        r, a = r.reshape(3, 3), 2 * np.pi * self.phase
        q, v = self.d.qpos, self.d.qvel
        self.vel = np.array([*(r.T @ v[:3])[:2], v[5]])
        return np.concatenate(
            [
                2 * r.T @ v[:3],
                0.25 * v[3:6],
                r[2],
                cmd,
                q[7:] - Q0,
                0.05 * v[6:],
                self.act,
                [np.sin(a), np.cos(a)],
            ]
        )

    def step(self, act):
        self.act, self.phase = act, (self.phase + 1.5 * DT) % 1
        self.d.ctrl[:] = Q0 + 0.5 * act
        for _ in range(STEPS):
            if self.k:
                self.soft_ground()
            mujoco.mj_step(self.m, self.d)
        x, y = self.d.qpos[4:6]
        return (
            self.d.qpos[2] < 0.3
            or 1 - 2 * (x * x + y * y) < 0.5
            or not np.isfinite(self.d.qvel).all()
        )


def policy(weights, x):
    for i, (w, b) in enumerate(weights):
        x = w @ x + b
        if i < len(weights) - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))  # ELU
    return x


def weights(ck):
    a = {k: v.cpu().double().numpy() for k, v in ck["actor"].items()}
    return [(a[k], a[k.replace("weight", "bias")]) for k in a if k.endswith("weight")]


def episode(w, xml, ground, seconds, i):
    """(fell, tracking score, velocity error) of one 10 s walk; a fallen robot scores 0 for the rest of it."""
    robot, cmd, score, err = Robot(xml, ground, i), COMMANDS[i % len(COMMANDS)], 0.0, []
    n = round(seconds / DT)
    for t in range(n):
        fell = robot.step(policy(w, robot.obs(cmd)))
        if fell:
            return True, score / n, np.mean(err) if err else np.nan
        robot.obs(cmd)
        e = robot.vel - cmd
        score += np.exp(-(e @ e) / 0.25)
        if t * DT >= 1:
            err.append(np.linalg.norm(e[:2]))
    return False, score / n, np.mean(err)


def evaluate(pool, ck, xml, ground, episodes=64, seconds=10.0):
    r = np.array(
        list(pool.map(partial(episode, weights(ck), xml, ground, seconds), range(episodes))), float
    )
    return dict(
        falls=round(float(r[:, 0].mean()), 3),
        score=round(float(r[:, 1].mean()), 3),
        err=round(float(np.nanmean(r[:, 2])), 3),
    )


def collect(ck, xml, ground, seconds, seed):
    """One robot walking, a new command every second, stood up again after a fall: its log and the falls."""
    robot, w, rng, log, falls = (
        Robot(xml, ground, seed),
        weights(ck),
        np.random.default_rng(seed),
        [],
        0,
    )
    fresh = True
    for t in range(round(seconds / DT)):
        if t % 50 == 0:
            cmd = rng.uniform(-1, 1, 3) * (1.0, 0.5, 1.0)
        o, q, v, last, phase = (
            robot.obs(cmd),
            robot.d.qpos.copy(),
            robot.d.qvel.copy(),
            robot.act,
            robot.phase,
        )
        act = policy(w, o)
        log.append(dict(qpos=q, qvel=v, last=last, phase=phase, cmd=cmd, act=act, fresh=fresh))
        fresh = False
        if robot.step(act):
            falls, fresh = falls + 1, True
            robot.reset()
    return {k: np.array([x[k] for x in log]) for k in log[0]}, falls


def pool():
    return ProcessPoolExecutor(16)
