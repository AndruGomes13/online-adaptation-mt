"""Render a policy in a task as a path-traced mp4 (Newton OVRTX), the camera following one robot.

The renderer draws only the scene's USD, so each frame adds the soil height fields' current surface and the sand pits'
surfaces as meshes, each water pool gets a translucent box, and gravel stones get their own material.
"""

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import cyclopts
import imageio.v2 as imageio
import torch
import warp as wp

wp.config.enable_backward = False

import gymnasium as gym  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402
from isaaclab.assets import AssetBaseCfg  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_visualizers.newton import NewtonRTXVisualizerCfg  # noqa: E402

import oamt.tasks  # noqa: E402, F401
from oamt.cli.eval import load_policy, task_cfgs  # noqa: E402
from oamt.course.env import CourseEnvCfg  # noqa: E402
from oamt.grounds.base import GroundsTerm  # noqa: E402
from oamt.grounds.gravel import GravelCfg  # noqa: E402
from oamt.grounds.soil import SoilField  # noqa: E402
from oamt.grounds.water import WaterCfg  # noqa: E402
from oamt.strip.env import Strip  # noqa: E402
from oamt.strip.scene import GROUNDS  # noqa: E402
from oamt.terrain.tiles import SAND_COLOR  # noqa: E402

if TYPE_CHECKING:
    from isaaclab_visualizers.newton import NewtonRTXVisualizer

app = cyclopts.App(help=__doc__)
EVERY = 2  # env steps per frame: 25 fps at the 50 Hz policy step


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


def _add_water(env_cfg: ManagerBasedRLEnvCfg) -> None:
    """A translucent box filling each water pool of a strip or course."""
    if isinstance(env_cfg, Strip):
        pairs = [(env_cfg.strip.ground, env_cfg.strip.layout().pit)]
    elif isinstance(env_cfg, CourseEnvCfg):
        pairs = [(g, env_cfg.course.patch(i)) for i, g in enumerate(env_cfg.course.grounds)]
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
    """Stage each sand pit's surface inside its rim, whose USD colour the renderer drops, for the next frame."""
    tiles = getattr(env.scene.terrain, "sand_tiles", None)
    if tiles is None:
        return
    (sx, sy), rim = tiles.tile_size, tiles.rim
    flat = torch.full((2, 2), 0.002, device=tiles.depth.device)  # just above the USD surface
    for i, j in torch.nonzero(tiles.depth).tolist():
        x0, y0 = tiles.x_min + i * sx + rim, tiles.y_min + j * sy + rim
        points, normals, triangles = grid_mesh(flat, x0, y0, sx - 2 * rim, sy - 2 * rim)
        visualizer.log_mesh(
            f"sand_{i}_{j}",
            wp.from_torch(points, dtype=wp.vec3),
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
    eye: tuple[float, float, float] = (-1.8, -2.4, 1.2),
    max_time: float = 60.0,
    physics: str | None = None,
    device: str = "cuda:0",
    overrides: tuple[str, ...] = (),
) -> None:
    """Render robot `follow`'s first episode, at most `max_time` seconds.

    Args:
        task: Gym task id.
        policy: A training checkpoint, whose actor is built as its run's `params/agent.yaml` says, or a TorchScript
            export (`oamt-eval export`).
        output: The mp4 file.
        num_envs: Parallel environments; the Mixed tiles task wants a multiple of 800.
        follow: The robot the camera follows.
        eye: Camera offset [m] from that robot's base.
        max_time: [s] The longest clip.
        physics: Backend preset name; the task's own by default.
        device: Simulation and policy device.
        overrides: Extra `key=value` config overrides; repeat the flag.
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
    with launch_simulation(env_cfg, {"device": device, "visualizer": "newton_rtx"}):
        env = RslRlVecEnvWrapper(
            cast(ManagerBasedRLEnv, gym.make(task, cfg=env_cfg)),
            clip_actions=agent_cfg.clip_actions,
        )
        base = cast(ManagerBasedRLEnv, env.unwrapped)
        pi = load_policy(env, policy, device)
        visualizer = cast("NewtonRTXVisualizer", base.sim.visualizers[0])
        events, fields = base.event_manager, []
        if any(
            "grounds" in terms for terms in events.active_terms.values()
        ):  # the Mixed tiles have none
            term = cast(GroundsTerm, events.get_term_cfg("grounds").func)
            fields = [r for r in term.runtimes if isinstance(r, SoilField)]
        robot = base.scene["robot"]
        offset = torch.tensor(eye, device=device)
        look = torch.tensor([0.6, 0.0, -0.2], device=device)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(output, fps=1.0 / (base.step_dt * EVERY), quality=8)
        obs = env.get_observations()
        with torch.inference_mode():
            for step in range(int(max_time / base.step_dt)):
                if step % EVERY == 0:
                    pos = robot.data.root_pos_w.torch[follow]
                    base.sim.set_camera_view(
                        tuple((pos + offset).tolist()), tuple((pos + look).tolist())
                    )
                    _log_soils(visualizer, fields, base)
                    _log_sand(visualizer, base)
                    frame = visualizer.render_rgb_array()
                    assert frame is not None
                    writer.append_data(frame)
                obs, _, dones, _ = env.step(pi(obs))
                pi.reset(dones)
                if dones[follow]:
                    break
        writer.close()
        env.close()
    print(output)  # noqa: T201  # CLI report


if __name__ == "__main__":
    app()
