"""Sim test of the 3D-RFT sand term: bodies released on sand sink as the model predicts.

A box and a sphere are released at rest on the sand surface of every env (env 0: hard ground only). Over the last
second, each body's mean sinkage must match a 1-D replica of the same model, its vertical jitter must stay below
1 cm and, unless it reaches the hard ground, its mean sand force must carry its weight. A box with its centre of
mass moved along +x must tilt towards that end, which checks that the wrench is taken about the CoM.

Opt-in: RUN_SIM_TESTS=1 uv run pytest tests/test_rft_sand_sim.py
"""

import os

import pytest

if os.environ.get("RUN_SIM_TESTS") != "1":
    pytest.skip("sim test; set RUN_SIM_TESTS=1 to run", allow_module_level=True)

import isaaclab.sim as sim_utils
import torch
from isaaclab.app import launch_simulation
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg, mdp
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import euler_xyz_from_quat
from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg

from oamt.sand import rft3d
from oamt.sand.rft_action import (
    BoxColliderCfg,
    RFTBodyCfg,
    RFTSandActionCfg,
    SphereColliderCfg,
    sand_term,
)

DURATION = 3.0  # settling time [s]
BOX_HALF = (0.1, 0.04, 0.03)
BOX_MASS, SPHERE_RADIUS, SPHERE_MASS = 12.0, 0.03, 13.0
COM_SHIFT = 0.05  # [m] along x, for "box_com"
# per env: (sand depth [m], rho_c [kg/m^3], mu_int, mu_surf)
CASES = [
    (0.0, 1150.0, 0.6, 0.4),
    (0.2, 1150.0, 0.6, 0.4),
    (0.2, 1150.0, 0.48, 0.4),
    (0.3, 640.0, 0.364, 0.4),
    (0.2, 1600.0, 0.75, 0.4),
]
BOX_COLLIDER = BoxColliderCfg(box_min=(-BOX_HALF[0], -BOX_HALF[1], -BOX_HALF[2]), box_max=BOX_HALF)
SPHERE_COLLIDER = SphereColliderCfg(radius=SPHERE_RADIUS)


def _rigid(prim: str, spawn: sim_utils.SpawnerCfg, x: float, y: float = 0.0) -> RigidObjectCfg:
    return RigidObjectCfg(
        prim_path=f"{{ENV_REGEX_NS}}/{prim}",
        spawn=spawn,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, 0.5)),
    )


BOX_SPAWN = sim_utils.CuboidCfg(
    size=(2 * BOX_HALF[0], 2 * BOX_HALF[1], 2 * BOX_HALF[2]),
    rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
    mass_props=sim_utils.MassCfg(mass=BOX_MASS),
    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
)


@configclass
class SceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="plane", visual_material=None
    )
    box = _rigid("Box", BOX_SPAWN, -0.4)
    box_com = _rigid("BoxCom", BOX_SPAWN, 0.0, 0.5)
    sphere = _rigid(
        "Sphere",
        sim_utils.SphereCfg(
            radius=SPHERE_RADIUS,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=SPHERE_MASS),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
        ),
        0.4,
    )


def _sand(asset: str, collider: BoxColliderCfg | SphereColliderCfg) -> RFTSandActionCfg:
    return RFTSandActionCfg(
        asset_name=asset, bodies=[RFTBodyCfg(body_names=".*", collider=collider)]
    )


@configclass
class ActionsCfg:
    sand_box = _sand("box", BOX_COLLIDER)
    sand_box_com = _sand("box_com", BOX_COLLIDER)
    sand_sphere = _sand("sphere", SPHERE_COLLIDER)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        box_z = ObsTerm(func=mdp.root_pos_w, params={"asset_cfg": SceneEntityCfg("box")})

    policy: PolicyCfg = PolicyCfg()


@configclass
class EnvCfg(ManagerBasedEnvCfg):
    scene = SceneCfg(num_envs=len(CASES), env_spacing=2.0)
    actions = ActionsCfg()
    observations = ObservationsCfg()

    def __post_init__(self) -> None:
        self.decimation = 4
        self.sim.dt = 0.005
        self.sim.physics = RoughPhysicsCfg().ovphysx


def replica_sinkage(
    collider: BoxColliderCfg | SphereColliderCfg,
    bottom: float,
    mass: float,
    xi: float,
    mu: float,
    bed_depth: float,
    dt: float,
    steps: int,
    last: int,
) -> tuple[float, float]:
    """Mean and peak-to-peak sinkage over the last `last` steps of a 1-D replica.

    The same elements and model, integrated vertically with semi-implicit Euler at `dt` from rest on the
    surface, hard ground `bed_depth` below.
    """
    grid = collider.surface_grid()
    sink, speed, history = 0.0, 0.0, []
    for _ in range(steps):
        depth = (sink - (grid.points[:, 2] - bottom)).clamp(min=0.0)
        vel = torch.zeros_like(grid.points)
        vel[:, 2] = -speed
        lift = float((rft3d.rft_alpha(grid.normals, vel, xi, mu)[:, 2] * depth * grid.areas).sum())
        speed += (9.81 - lift / mass) * dt
        sink += speed * dt
        if sink >= bed_depth:
            sink, speed = bed_depth, 0.0
        history.append(sink)
    tail = torch.tensor(history[-last:])
    return float(tail.mean()), float(tail.max() - tail.min())


def test_bodies_settle_like_replica() -> None:
    cfg = EnvCfg()
    with launch_simulation(cfg, {}):
        env = ManagerBasedEnv(cfg)
        ids = torch.arange(env.num_envs, device=env.device)
        box_com = env.scene["box_com"]
        com = box_com.data.body_com_pose_b.torch.clone()
        com[:, 0, 0] += COM_SHIFT
        box_com.set_coms_index(coms=com, body_ids=[0], env_ids=ids)
        depth = torch.tensor([c[0] for c in CASES], device=env.device)
        rho_c, mu_int, mu_surf = (
            torch.tensor([c[k] for c in CASES], device=env.device) for k in (1, 2, 3)
        )
        bottom = {"box": -BOX_HALF[2], "box_com": -BOX_HALF[2], "sphere": -SPHERE_RADIUS}
        for name, z_bottom in bottom.items():
            bed = sand_term(env, f"sand_{name}").bed
            bed.depth[:] = depth
            bed.surface_z[:] = env.scene.env_origins[:, 2] + depth
            bed.xi[:] = rft3d.xi_coefficient(rho_c, mu_int)
            bed.mu_surf[:] = mu_surf
            asset = env.scene[name]
            pose = asset.data.default_root_pose.torch.clone()
            pose[:, :3] += env.scene.env_origins
            pose[:, 2] = bed.surface_z - z_bottom
            asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            asset.write_root_velocity_to_sim_index(
                root_velocity=torch.zeros(env.num_envs, 6, device=env.device), env_ids=ids
            )

        actions = torch.zeros(env.num_envs, 0, device=env.device)
        num_steps = round(DURATION / env.step_dt)
        history: dict[str, list[torch.Tensor]] = {name: [] for name in ("box", "sphere")}
        lift: dict[str, list[torch.Tensor]] = {name: [] for name in history}
        for step in range(num_steps):
            env.step(actions)
            if step >= num_steps - round(1.0 / env.step_dt):
                for name, rows in history.items():
                    rows.append(env.scene[name].data.root_pos_w.torch.clone())
                    lift[name].append(sand_term(env, f"sand_{name}").body_force[:, 0, 2].clone())

        failures = []
        dt, steps = cfg.sim.dt, num_steps * cfg.decimation
        for name, collider, mass in (
            ("box", BOX_COLLIDER, BOX_MASS),
            ("sphere", SPHERE_COLLIDER, SPHERE_MASS),
        ):
            heights = torch.stack(history[name])[..., 2]  # [T, N]
            sim_sink = depth - (heights.mean(0) + bottom[name])
            sim_swing = heights.amax(0) - heights.amin(0)
            sim_lift = torch.stack(lift[name]).mean(0) / (mass * 9.81)
            for i, (d, rho, mu_i, mu_s) in enumerate(CASES):
                ref = 0.0
                if d > 0.0:
                    xi = float(rft3d.xi_coefficient(rho, mu_i))
                    ref, _ = replica_sinkage(
                        collider, bottom[name], mass, xi, mu_s, d, dt, steps, round(1.0 / dt)
                    )
                sim, swing = float(sim_sink[i]), float(sim_swing[i])
                # the plastic rest depth is an overshoot, sensitive to PhysX's substep velocity: 8 % margin
                if abs(sim - ref) > max(0.08 * ref, 0.001) or swing >= 0.01:
                    failures.append(
                        f"{name} env {i}: sinkage {sim:.4f} vs replica {ref:.4f} m, swing {swing:.4f} m"
                    )
                on_floor = d > 0.0 and ref > d - 0.01
                if not on_floor and abs(float(sim_lift[i]) - (d > 0.0)) > 0.1:
                    failures.append(
                        f"{name} env {i}: mean sand lift {float(sim_lift[i]):.2f} x weight"
                    )
        _, pitch, _ = euler_xyz_from_quat(box_com.data.root_quat_w.torch)
        for i in range(1, len(CASES)):
            if float(pitch[i]) < 0.03:
                failures.append(
                    f"box_com env {i}: pitch {float(pitch[i]):.3f} rad, expected a tilt towards +x"
                )
        env.close()
    assert not failures, "\n".join(failures)
