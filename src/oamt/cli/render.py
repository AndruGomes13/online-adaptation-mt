"""Render a policy in a task as a path-traced mp4 (Newton OVRTX), the camera following one robot.

The renderer draws only the scene's USD, so each frame adds the current surface of the soil height fields and of the
MPM sand as a mesh, each water pool gets a translucent box, and gravel stones get their own material. A perceptive
policy's height map (its `perception` observation, noise and clipping included) shows as small cubes at the heights
the followed robot reads, red where a value is clipped, and as a top-down inset in the corner of the frame. In the
arena, the followed robot's goals show too: its path, corners and the point it steers at; its random target; or where
its command profile would take it, tracked exactly.
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cyclopts
import imageio.v2 as imageio
import numpy as np
import torch
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab.managers import ObservationTermCfg  # noqa: E402
from isaaclab.utils.math import quat_apply_yaw  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_visualizers.newton import NewtonRTXVisualizerCfg  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.arena.env import Arena, ArenaVelocityCommand  # noqa: E402
from oamt.arena.path_task import ArenaPathCommand  # noqa: E402
from oamt.arena.paths import SPACING, aim  # noqa: E402
from oamt.arena.profile_task import ArenaProfileCommand  # noqa: E402
from oamt.arena.profiles import PROFILES, exact_track  # noqa: E402
from oamt.cli.eval import ExportedPolicy, load_policy, task_cfgs  # noqa: E402
from oamt.course.env import CourseEnvCfg  # noqa: E402
from oamt.grounds.base import started_grounds  # noqa: E402
from oamt.grounds.gravel import GravelCfg  # noqa: E402
from oamt.grounds.soil import SoilField  # noqa: E402
from oamt.grounds.water import WaterCfg  # noqa: E402
from oamt.sand.mpm import SAND_NAME  # noqa: E402
from oamt.strip.env import Strip  # noqa: E402
from oamt.strip.scene import GROUNDS  # noqa: E402
from oamt.tasks.perception import HEIGHT_OFFSET, height_map, perception_term  # noqa: E402

if TYPE_CHECKING:
    from isaaclab_newton.assets.mpm_object.mpm_object_data import MPMObjectData
    from isaaclab_visualizers.newton import NewtonRTXVisualizer

app = cyclopts.App(help=__doc__)
EVERY = 2  # env steps per frame: 25 fps at the 50 Hz policy step
CUBE = 0.03  # [m] edge of a perceived point's cube
SEEN, CLIPPED = (0.1, 0.95, 0.35), (0.95, 0.2, 0.1)
INSET_CELL = 14  # [px] per point of the inset map
INSET_RANGE = 0.2  # [m] the inset's colors span the median height +- this
TRAIL, GOAL, AIM = (0.15, 0.45, 0.95), (1.0, 0.55, 0.1), (0.95, 0.1, 0.1)
SAND_CELL, SAND_AT_REST = 0.02, 0.5  # [m] of the drawn surface, [m/s]
SAND_COLOR = (0.76, 0.6, 0.4)
TRAIL_EVERY = 0.1  # [m] between a trail's cubes
FOLLOW_EYE, OVERVIEW_EYE = (-1.8, -2.4, 1.2), (-4.5, -4.5, 5.0)  # [m] the camera's default offsets


def grid_mesh(
    z: torch.Tensor, x0: float, y0: float, dx: float, dy: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A height grid `z` (rows along y, columns along x) as vertices, unit normals and triangles."""
    nrow, ncol = z.shape
    ys = y0 + dy * torch.arange(nrow, device=z.device)
    xs = x0 + dx * torch.arange(ncol, device=z.device)
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    gy, gx = torch.gradient(z, spacing=(dy, dx))
    normals = torch.stack([-gx, -gy, torch.ones_like(z)], dim=-1)
    normals = normals / normals.norm(dim=-1, keepdim=True)
    v = (
        torch.arange(nrow - 1, device=z.device)[:, None] * ncol
        + torch.arange(ncol - 1, device=z.device)
    ).flatten()
    triangles = torch.stack([v, v + 1, v + ncol, v + 1, v + ncol + 1, v + ncol], dim=1).reshape(
        -1, 3
    )
    return torch.stack([x, y, z], dim=-1).reshape(-1, 3), normals.reshape(-1, 3), triangles.int()


def top_surface(points: torch.Tensor, nx: int, ny: int, empty: float) -> torch.Tensor:
    """Heights (ny, nx) of the highest of `points` (n, 3) in each cell, x and y in cells; `empty` where there is none.

    Averaged over the 3 x 3 cells around, which hides the single grains.
    """
    ix, iy = points[:, 0].floor().long(), points[:, 1].floor().long()
    inside = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    z = torch.full((ny * nx,), empty, device=points.device)
    z.scatter_reduce_(0, (iy * nx + ix)[inside], points[inside, 2], "amax")
    padded = torch.nn.functional.pad(z.view(1, 1, ny, nx), (1, 1, 1, 1), mode="replicate")
    return torch.nn.functional.avg_pool2d(padded, 3, stride=1)[0, 0]


def cubes(centers: torch.Tensor, edge: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Axis-aligned cubes of `edge` at `centers` (n, 3) as vertices (8n, 3) and triangles (12n, 3)."""
    corners = torch.tensor(
        [[x, y, z] for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)],
        device=centers.device,
    )
    faces = torch.tensor(
        [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
         [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]],
        device=centers.device,
    )  # fmt: skip
    points = (centers[:, None] + edge * corners).reshape(-1, 3)
    offsets = 8 * torch.arange(len(centers), device=centers.device)[:, None, None]
    return points, (faces[None] + offsets).reshape(-1, 3).int()


def perceived_points(
    term: height_map, values: torch.Tensor, follow: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """World points the robot `follow` reads `values` (its height map observation) at, and which are clipped."""
    pos = term.robot.data.body_pos_w.torch[follow, term.body]
    quat = term.robot.data.body_quat_w.torch[follow, term.body]
    n = term.points.shape[0]
    xyz = pos + quat_apply_yaw(quat.expand(n, -1), term.points)
    xyz[:, 2] = pos[2] - HEIGHT_OFFSET - values  # the observation is body z - ground z - offset
    lo, hi = cast(tuple[float, float], cast(ObservationTermCfg, term.cfg).clip)
    return xyz, (values <= lo + 1.0e-6) | (values >= hi - 1.0e-6)


def _log_perception(
    visualizer: "NewtonRTXVisualizer", xyz: torch.Tensor, clipped: torch.Tensor
) -> None:
    """Stage the perceived points as two meshes of cubes: read in range, and clipped."""
    for name, mask, color in (("seen", ~clipped, SEEN), ("clipped", clipped, CLIPPED)):
        # an empty group keeps one hidden cube: the viewer wants a mesh to update
        centers = xyz[mask] if mask.any() else xyz[:1]
        _log_cubes(visualizer, f"perception_{name}", centers, CUBE, color, hidden=not mask.any())


def _log_cubes(
    visualizer: "NewtonRTXVisualizer",
    name: str,
    centers: torch.Tensor,
    edge: float,
    color: tuple[float, float, float],
    hidden: bool = False,
) -> None:
    points, triangles = cubes(centers, edge)
    visualizer.log_mesh(
        name,
        wp.from_torch(points.contiguous(), dtype=wp.vec3),
        wp.from_torch(triangles.flatten()),
        color=color,
        roughness=0.6,
        hidden=hidden,
    )


def arena_goals(
    env: ManagerBasedRLEnv, follow: int
) -> Callable[["NewtonRTXVisualizer"], None] | None:
    """A function staging robot `follow`'s goals in the arena for the next frame, or None outside the arena.

    Built at the episode's start: a profile's exact track starts from where the robot stands then.
    """
    command = env.command_manager.get_term("base_velocity")
    origin = env.scene.env_origins[follow]

    def world(xy: torch.Tensor, z: float) -> torch.Tensor:
        return torch.cat([xy, torch.full_like(xy[:, :1], z)], dim=1) + origin

    if isinstance(command, ArenaPathCommand):
        paths, path = command.paths, command.path[follow : follow + 1]
        points = paths.points[path[0], : int(paths.last[path[0]]) + 1]
        trail = world(points[:: round(TRAIL_EVERY / SPACING)], 0.02)
        goals = world(paths.points[path[0], paths.stop[path[0]].unique()], 0.05)

        def log_path(visualizer: "NewtonRTXVisualizer") -> None:
            _log_cubes(visualizer, "goal_trail", trail, 0.03, TRAIL)
            _log_cubes(visualizer, "goal_corners", goals, 0.1, GOAL)
            ahead = aim(paths, path, command.index[follow : follow + 1], command.cfg.lookahead)
            _log_cubes(visualizer, "goal_aim", world(paths.points[path, ahead], 0.25), 0.12, AIM)

        return log_path
    if isinstance(command, ArenaVelocityCommand):

        def log_target(visualizer: "NewtonRTXVisualizer") -> None:
            target = world(command.target[follow : follow + 1], 0.1)
            _log_cubes(visualizer, "goal_target", target, 0.15, GOAL)

        return log_target
    if isinstance(command, ArenaProfileCommand):
        profile = PROFILES[command.cfg.profiles[int(command.profile[follow])]]
        robot = env.scene["robot"].data
        x, y = (robot.root_pos_w.torch[follow, :2] - origin[:2]).tolist()
        heading = float(robot.heading_w.torch[follow])
        track = torch.tensor(exact_track(profile, x, y, heading, TRAIL_EVERY), device=origin.device)
        trail = world(track, 0.02)

        def log_track(visualizer: "NewtonRTXVisualizer") -> None:
            _log_cubes(visualizer, "goal_trail", trail, 0.03, TRAIL)

        return log_track
    return None


# viridis at 0, 1/4, 1/2, 3/4, 1
_VIRIDIS = np.array(
    [
        [0.267, 0.005, 0.329],
        [0.229, 0.322, 0.546],
        [0.128, 0.567, 0.551],
        [0.369, 0.789, 0.383],
        [0.993, 0.906, 0.144],
    ]
)


def viridis(t: np.ndarray) -> np.ndarray:
    """RGB in [0, 1] of `t` in [0, 1], interpolated between five viridis colors."""
    knots = np.linspace(0.0, 1.0, len(_VIRIDIS))
    return np.stack([np.interp(t, knots, _VIRIDIS[:, c]) for c in range(3)], axis=-1)


def inset(
    frame: np.ndarray, term: height_map, values: torch.Tensor, clipped: torch.Tensor
) -> np.ndarray:
    """`frame` with the height map drawn top-down in its top-right corner: forward up, the robot's left on the left.

    Brighter is higher ground (lower values), over the median +- `INSET_RANGE`; clipped points are red.
    """
    xs, ys = term.points[:, 0].unique(), term.points[:, 1].unique()

    def top_down(t: torch.Tensor) -> np.ndarray:
        """Rows: x, front first; columns: y, left (+y) first (`grid_points` has rows along y, x fastest)."""
        return t.reshape(len(ys), len(xs)).T.flip(0, 1).cpu().numpy()

    ground = -top_down(values)
    scaled = (ground - np.median(ground) + INSET_RANGE) / (2 * INSET_RANGE)
    rgb = viridis(np.clip(scaled, 0.0, 1.0))
    rgb[top_down(clipped)] = CLIPPED
    image = (np.kron(rgb, np.ones((INSET_CELL, INSET_CELL, 1))) * 255).astype(np.uint8)
    h, w = image.shape[:2]
    out = frame.copy()
    margin, border = 16, 3
    y0, x0 = margin, out.shape[1] - margin - w
    out[y0 - border : y0 + h + border, x0 - border : x0 + w + border] = 255
    out[y0 : y0 + h, x0 : x0 + w, : image.shape[2]] = image
    return out


def _add_water(env_cfg: ManagerBasedRLEnvCfg) -> None:
    """A translucent box filling each water pool of a strip, course or arena."""
    if isinstance(env_cfg, Strip):
        pairs = [(env_cfg.strip.ground, env_cfg.strip.layout().pit)]
    elif isinstance(env_cfg, CourseEnvCfg):
        pairs = [(g, env_cfg.course.patch(i)) for i, g in enumerate(env_cfg.course.grounds)]
    elif isinstance(env_cfg, Arena):
        pairs = [(env_cfg.arena.ground, env_cfg.arena.patch)]
    else:
        return
    for name, patch in pairs:
        water = GROUNDS[name]
        if not isinstance(water, WaterCfg):
            continue
        (x0, y0, z0), (x1, y1, z1) = patch.bounds
        z1 += water.level
        spawn = sim_utils.CuboidCfg(
            size=(x1 - x0, y1 - y0, z1 - z0),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(0.2, 0.45, 0.85), opacity=0.4
            ),
        )
        center = ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)
        box = AssetBaseCfg(
            prim_path=f"{{ENV_REGEX_NS}}/Render_{patch.name}",
            spawn=spawn,
            init_state=AssetBaseCfg.InitialStateCfg(pos=center),
        )
        setattr(env_cfg.scene, f"render_{patch.name}", box)


def _log_soils(
    visualizer: "NewtonRTXVisualizer", fields: list[SoilField], env: ManagerBasedRLEnv
) -> None:
    """Stage every soil field's current surface, one mesh per env, for the next frame `visualizer` renders."""
    for field in fields:
        x0, y0, dx, dy, _, _ = field.grid
        for e, z in enumerate(field.surface()):
            points, normals, triangles = grid_mesh(z, x0, y0, dx, dy)
            visualizer.log_mesh(
                f"soil_{field.patch.name}_{e}",
                wp.from_torch(points + env.scene.env_origins[e], dtype=wp.vec3),
                wp.from_torch(triangles.flatten()),
                normals=wp.from_torch(normals, dtype=wp.vec3),
                color=field.cfg.color,
                roughness=1.0,
                backface_culling=False,
            )


def _log_sand(visualizer: "NewtonRTXVisualizer", env: ManagerBasedRLEnv) -> None:
    """Stage the surface of every env's MPM sand, as `_log_soils`; nothing in a scene without sand.

    Grains in flight are left out: the highest of them would be a spike in the surface.
    """
    sand = env.scene.deformable_objects.get(SAND_NAME)
    if sand is None:
        return
    pit = cast(Strip, env.cfg).strip.layout().pit
    (x0, y0, z0), (x1, y1, _) = pit.bounds
    nx, ny = round((x1 - x0) / SAND_CELL), round((y1 - y0) / SAND_CELL)
    data = cast("MPMObjectData", sand.data)
    for e, origin in enumerate(env.scene.env_origins):
        resting = data.particle_vel_w.torch[e].norm(dim=1) < SAND_AT_REST
        grains = data.particle_pos_w.torch[e][resting] - origin
        cells = (grains[:, :2] - grains.new_tensor([x0, y0])) / SAND_CELL
        z = top_surface(torch.cat([cells, grains[:, 2:]], dim=1), nx, ny, empty=z0 - 0.02)
        half = SAND_CELL / 2
        points, normals, triangles = grid_mesh(z, x0 + half, y0 + half, SAND_CELL, SAND_CELL)
        visualizer.log_mesh(
            f"sand_{e}",
            wp.from_torch(points + origin, dtype=wp.vec3),
            wp.from_torch(triangles.flatten()),
            normals=wp.from_torch(normals, dtype=wp.vec3),
            color=SAND_COLOR,
            roughness=1.0,
            backface_culling=False,
        )


@app.default
def main(
    task: str,
    policy: str,
    output: Path,
    *,
    num_envs: int = 2,
    follow: int = 0,
    eye: tuple[float, float, float] | None = None,
    max_time: float = 60.0,
    physics: str | None = None,
    device: str = "cuda:0",
    overrides: tuple[str, ...] = (),
    perception: bool = True,
    perception_noise: bool = True,
    overview: bool = False,
) -> None:
    """Render robot `follow`'s first episode, at most `max_time` seconds.

    Args:
        task: Gym task id.
        policy: A training checkpoint, whose actor is built as its run's `params/agent.yaml` says, or a TorchScript
            export (`oamt-eval export`).
        output: The mp4 file.
        num_envs: Parallel environments; the Mixed tiles task wants a multiple of 800.
        follow: The robot the camera follows.
        eye: Camera offset [m] from that robot's base, (-1.8, -2.4, 1.2) by default; with `overview`, from its env's
            origin, (-4.5, -4.5, 5.0) by default.
        max_time: [s] The longest clip.
        physics: Backend preset name; the task's own by default.
        device: Simulation and policy device.
        overrides: Extra `key=value` config overrides; repeat the flag.
        perception: Draw the height map (`perception` group) the policy reads, if it reads one.
        perception_noise: Keep the group's observation noise; off, the policy also reads the heights without it.
        overview: A still camera looking at the env's origin (the arena's centre) instead of following the robot.
    """
    # OVRTX can't resolve the stones' shared material; the strip and course read GROUNDS in gym.make
    GROUNDS["gravel"] = replace(cast(GravelCfg, GROUNDS["gravel"]), material_path="material")
    env_cfg, agent_cfg = task_cfgs(task, physics, device, overrides)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = 42  # as oamt-eval
    env_cfg.sim.visualizer_cfgs = NewtonRTXVisualizerCfg(
        headless=True, window_width=1280, window_height=720, focal_length=18.0
    )
    _add_water(env_cfg)
    group = getattr(env_cfg.observations, "perception", None)
    if group is not None and not perception_noise:
        group.enable_corruption = False
    with launch_simulation(env_cfg, {"device": device, "visualizer": "newton_rtx"}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        base = cast(ManagerBasedRLEnv, env.unwrapped)
        pi = load_policy(env, policy, device)
        visualizer = cast("NewtonRTXVisualizer", base.sim.visualizers[0])
        # started by the wrapper's reset
        fields = [r for r in started_grounds(base) if isinstance(r, SoilField)]
        # only for a policy that reads it: the strip and course build the group for any policy
        reads = pi.groups if isinstance(pi, ExportedPolicy) else pi.obs_groups
        perceived = perception_term(base) if perception and "perception" in reads else None
        robot = base.scene["robot"]
        eye = eye or (OVERVIEW_EYE if overview else FOLLOW_EYE)
        offset = torch.tensor(eye, device=device)
        look = torch.tensor([0.6, 0.0, -0.2], device=device)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(output, fps=1.0 / (base.step_dt * EVERY), quality=8)
        obs = env.get_observations()
        goals = arena_goals(base, follow)
        if overview:
            origin = base.scene.env_origins[follow]
            base.sim.set_camera_view(tuple((origin + offset).tolist()), tuple(origin.tolist()))
        ended = ""
        with torch.inference_mode():
            for step in range(int(max_time / base.step_dt)):
                if step % EVERY == 0:
                    if not overview:
                        pos = robot.data.root_pos_w.torch[follow]
                        base.sim.set_camera_view(
                            tuple((pos + offset).tolist()), tuple((pos + look).tolist())
                        )
                    _log_soils(visualizer, fields, base)
                    _log_sand(visualizer, base)
                    if goals is not None:
                        goals(visualizer)
                    seen = None
                    if perceived is not None:
                        values = obs["perception"][follow]
                        xyz, clipped = perceived_points(perceived, values, follow)
                        _log_perception(visualizer, xyz, clipped)
                        seen = (perceived, values, clipped)
                    frame = visualizer.render_rgb_array()
                    assert frame is not None
                    if seen is not None:
                        frame = inset(frame, *seen)
                    writer.append_data(frame)
                obs, _, dones, extras = env.step(pi(obs))
                pi.reset(dones)
                if dones[follow]:
                    # a strip reports how the crossing ended
                    episodes = extras.get("episodes", [])
                    records = [r for r in episodes if r["env"] == follow and "outcome" in r]
                    ended = "".join(
                        f" {r['outcome']} after {r['outcome_time_s']:.1f} s" for r in records
                    )
                    break
        writer.close()
        env.close()
    print(f"{output}{ended}")  # noqa: T201  # CLI report


if __name__ == "__main__":
    app()
