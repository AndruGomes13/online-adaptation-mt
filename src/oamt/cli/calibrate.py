"""Calibrate the 3D-RFT sand of the PhysX tasks against Newton MPM sand.

`record` runs foot-box experiments in Newton MPM sand (the ground truth); `fit` replays them with 3D-RFT and fits
(xi, mu_surf, v_eps), printing the parameters, the Newton-vs-RFT table and a `SandBedCfg` preset.
"""

import math
from pathlib import Path

import cyclopts
import numpy as np
import torch
import warp as wp

wp.config.enable_backward = False

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.assets import RigidObjectCfg  # noqa: E402
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg  # noqa: E402
from isaaclab_newton.sim.schemas import NewtonCollisionCfg  # noqa: E402
from isaaclab_tasks.core.velocity.velocity_env_cfg import RoughPhysicsCfg  # noqa: E402

from oamt.sand import calibration as cal  # noqa: E402
from oamt.sand.mpm import SandCfg, add_sand, kinematic_box_cfg, sand_diverged  # noqa: E402

app = cyclopts.App(help=__doc__)

DT = 0.005
DURATION = 1.5
G = 9.81
FOOT_SIZE = (0.205, 0.074, 0.055)  # G1 foot collider bounds; just a box here
BED = (0.6, 0.4, 0.20)  # x, y, depth [m]
WALL = 0.05
SLIDE_X = -0.15
V_STRIKE = 0.4
PUSH_START = 0.5
SLIDE_MASS = 30.0
EXPERIMENTS = (  # name, supported mass [kg], initial downward speed [m/s], push [x weight], start x [m]
    [(f"static_{m}kg", m, 0.0, 0.0, 0.0) for m in (15, 30, 45, 60)]
    + [(f"strike_{m}kg", m, V_STRIKE, 0.0, 0.0) for m in (30, 60)]
    + [(f"slide_{k}", SLIDE_MASS, 0.0, k, SLIDE_X) for k in (0.1, 0.2, 0.3, 0.4)]
)


def _scene_cfg(sand: SandCfg) -> InteractiveSceneCfg:
    cfg = InteractiveSceneCfg(num_envs=len(EXPERIMENTS), env_spacing=2.0)
    hx, hy, d, w = BED[0] / 2, BED[1] / 2, BED[2], WALL
    z = (d + w) / 2
    boxes = {
        "floor": ((2 * (hx + w), 2 * (hy + w), w), (0.0, 0.0, -w / 2)),
        "wall_x0": ((w, 2 * (hy + w), d + w), (-hx - w / 2, 0.0, z)),
        "wall_x1": ((w, 2 * (hy + w), d + w), (hx + w / 2, 0.0, z)),
        "wall_y0": ((2 * hx, w, d + w), (0.0, -hy - w / 2, z)),
        "wall_y1": ((2 * hx, w, d + w), (0.0, hy + w / 2, z)),
    }
    assets: dict[str, RigidObjectCfg] = {
        name: kinematic_box_cfg(f"{{ENV_REGEX_NS}}/Bed_{name}", size, center, sand)
        for name, (size, center) in boxes.items()
    }
    assets["foot"] = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Foot",
        spawn=sim_utils.CuboidCfg(
            size=FOOT_SIZE,
            rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
            mass_props=sim_utils.MassCfg(mass=1.0),  # set per experiment
            collision_props=[
                sim_utils.UsdPhysicsCollisionCfg(),
                NewtonCollisionCfg(contact_margin=sand.particle_spacing, contact_gap=0.0),
            ],
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, BED[2] + FOOT_SIZE[2] / 2)),
    )
    for name, asset in assets.items():
        setattr(cfg, name, asset)
    return cfg


@app.command
def record(
    out: Path,
    *,
    friction: float = 0.6,
    density: float = 1600.0,
    voxel_size: float = 0.02,
    device: str = "cuda:0",
) -> None:
    """Run the experiments in Newton MPM sand and save them as calibration JSON."""
    hx, hy, depth = BED[0] / 2, BED[1] / 2, BED[2]
    sand = SandCfg(
        lower=(-hx, -hy, 0.0),
        upper=(hx, hy, depth),
        voxel_size=voxel_size,
        friction=friction,
        density=density,
    )
    sim_cfg = sim_utils.SimulationCfg(dt=DT, device=device, physics=RoughPhysicsCfg().newton_mjwarp)
    scene_cfg = _scene_cfg(sand)
    add_sand(scene_cfg, sim_cfg, sand, coupled_bodies=[r"/World/envs/env_.*/(Foot|Bed_.*)"])
    num = len(EXPERIMENTS)
    mass = torch.tensor([e[1] for e in EXPERIMENTS], device=device)
    push = torch.tensor([e[3] for e in EXPERIMENTS], device=device) * mass * G
    v0 = torch.tensor([e[2] for e in EXPERIMENTS], device=device)
    start_x = torch.tensor([e[4] for e in EXPERIMENTS], device=device)

    with launch_simulation(sim_cfg, {"device": device}):
        sim = sim_utils.SimulationContext(sim_cfg)
        scene = InteractiveScene(scene_cfg)
        sim.reset()
        foot = scene["foot"]
        particles = scene["sand"].data
        ids = torch.arange(num, device=device)
        surface = (
            torch.quantile(particles.particle_pos_w.torch[..., 2], 0.97, dim=1)
            + sand.particle_spacing / 2
        )
        a, b, c = FOOT_SIZE
        inertia = torch.zeros(num, 1, 9, device=device)
        inertia[:, 0, [0, 4, 8]] = (
            mass[:, None]
            * torch.tensor([b**2 + c**2, a**2 + c**2, a**2 + b**2], device=device)
            / 12
        )
        foot.set_masses_index(masses=mass[:, None], env_ids=ids)
        foot.set_inertias_index(inertias=inertia, env_ids=ids)
        pose = foot.data.root_link_pose_w.torch.clone()
        pose[:, 0] += start_x
        foot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        vel = torch.zeros(num, 6, device=device)
        vel[:, 2] = -v0
        foot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
        x0 = pose[:, 0].clone()
        diverged = torch.zeros(num, dtype=torch.bool, device=device)
        rows = []
        for step in range(round(DURATION / DT)):
            if step == round(PUSH_START / DT):
                force = torch.zeros(num, 1, 3, device=device)
                force[:, 0, 0] = push
                foot.permanent_wrench_composer.add_forces_and_torques_index(
                    forces=force, body_ids=[0], env_ids=ids, is_global=True
                )
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(DT)
            pose, v = foot.data.root_link_pose_w.torch, foot.data.root_com_vel_w.torch
            qy, qw = (
                pose[:, 4] * pose[:, 6].sign(),
                pose[:, 6].abs(),
            )  # (x, y, z, w); q and -q are the same
            rows.append(
                torch.stack(
                    (
                        pose[:, 0] - x0,
                        pose[:, 2] - FOOT_SIZE[2] / 2 - surface,
                        2 * torch.atan2(qy, qw),
                        v[:, 0],
                    ),
                    dim=1,
                )
            )
            diverged |= sand_diverged(
                particles.particle_pos_w.torch, particles.particle_vel_w.torch
            )

    traj = torch.stack(rows, dim=2).cpu()  # [E, 4, T]
    x_abs = start_x.cpu()[:, None] + traj[:, 0]
    valid = (
        ~diverged.cpu()
        & (traj[:, 1].amin(1) > -(depth - voxel_size))
        & (x_abs.amax(1) < hx - FOOT_SIZE[0] / 2 - voxel_size)
    )
    t = [DT * (i + 1) for i in range(traj.shape[2])]
    experiments = []
    lines = [f"friction {friction:g}, density {density:g}, voxel {voxel_size:g} m"]
    tail = round(0.5 / DT)
    for i, (name, m, speed, k, _) in enumerate(EXPERIMENTS):
        series = {f: traj[i, j].tolist() for j, f in enumerate(("x", "z", "pitch", "vx"))}
        experiments.append(
            cal.Experiment(
                name=name,
                mass=m,
                push=k * m * G,
                push_start=PUSH_START,
                v0=speed,
                valid=bool(valid[i]),
                **series,
            )
        )
        lines.append(
            f"  {name:<12} sinkage {-100 * traj[i, 1, -1]:6.2f} cm  slide speed"
            f" {100 * traj[i, 3, -tail:].mean():6.2f} cm/s  pitch {math.degrees(traj[i, 2, -1]):5.1f} deg"
            f"  {'ok' if valid[i] else 'INVALID'}"
        )
    mpm = cal.MPMSand(
        friction=friction, density=density, voxel_size=voxel_size, bed_depth=depth, dt=DT
    )
    cal.CalibrationData(mpm=mpm, foot_size=FOOT_SIZE, t=t, experiments=experiments).save(out)
    print("\n".join([*lines, f"saved {out}"]))  # noqa: T201  # CLI report


@app.command
def fit(data: Path) -> None:
    """Fit the 3D-RFT parameters to the recorded experiments and print the comparison and a preset."""
    calib = cal.CalibrationData.load(data)
    best = cal.fit(calib)
    params = {k: best[k] for k in cal.BOUNDS}
    sim = cal.replay(calib, **params)
    mpm = calib.mpm
    xi, mu, v_eps, rho_c = best["xi"], best["mu_surf"], best["v_eps"], best["rho_c"]
    lines = [
        f"Newton MPM sand: friction {mpm.friction:g}, density {mpm.density:g} kg/m^3, voxel {mpm.voxel_size:g} m",
        f"fit: xi {xi:.4g} N/m^3 (rho_c {rho_c:.0f} at mu_int {cal.MU_INT}), mu_surf {mu:.3f}, v_eps {v_eps:.4f} m/s",
        f"loss {best['loss']:.3f} (RMS sinkage error / cm + RMS slide-speed error / cm/s)",
    ]
    for k, (lo, hi) in cal.BOUNDS.items():
        if not lo * 1.05 < best[k] < hi / 1.05:
            lines.append(f"WARNING: {k} = {best[k]:.4g} is at its bound [{lo:g}, {hi:g}]")
        rise = [
            cal.loss(calib, **{**params, k: params[k] * f}) / best["loss"] - 1 for f in (0.5, 2.0)
        ]
        flag = "  NOT DETERMINED" if max(rise) < 0.05 else ""
        lines.append(
            f"  {k:<8} loss +{100 * rise[0]:.0f} % at x0.5, +{100 * rise[1]:.0f} % at x2{flag}"
        )
    tail = round(0.5 / mpm.dt)
    head = (
        f"{'sinkage [cm] Newton':>20}{'RFT':>7}{'slide [cm/s] Newton':>21}{'RFT':>7}"
        f"{'pitch [deg] Newton':>20}{'RFT':>7}"
    )
    lines.append(f"\n{'experiment':<13}{head}")
    for i, e in enumerate(calib.experiments):
        newton = (-100 * e.z[-1], 100 * float(np.mean(e.vx[-tail:])), math.degrees(e.pitch[-1]))
        rft = (
            -100 * float(sim["z"][i, -1]),
            100 * float(sim["vx"][i, -tail:].mean()),
            math.degrees(float(sim["pitch"][i, -1])),
        )
        cols = "".join(
            f"{n:>{w}.2f}{r:>7.2f}" for n, r, w in zip(newton, rft, (20, 21, 20), strict=True)
        )
        lines.append(f"{e.name:<13}{cols}{'' if e.valid else '  (invalid, not fitted)'}")
    lines.append(
        f"\nbed=SandBedCfg(rho_c_range=({rho_c:.0f}, {rho_c:.0f}), mu_int_range=({cal.MU_INT}, {cal.MU_INT}),"
    )
    lines.append(f"               mu_surf_range=({mu:.3f}, {mu:.3f})), v_eps={v_eps:.4f}")
    print("\n".join(lines))  # noqa: T201  # CLI report


if __name__ == "__main__":
    app()
