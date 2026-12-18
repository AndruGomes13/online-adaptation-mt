"""The privileged observations of any robot's benchmark task, and RMA's history and two runners' models."""

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCasterCfg, patterns
from isaaclab.utils import configclass, replace
from isaaclab_rl.rsl_rl import RslRlDistillationRunnerCfg, RslRlMLPModelCfg
from isaaclab_tasks.core.velocity import mdp
from isaaclab_tasks.core.velocity.velocity_env_cfg import (
    LocomotionVelocityRoughEnvCfg,
    ObservationsCfg,
)

from oamt.rma.cfg import RslRlRmaActorCfg, RslRlRmaAdaptationAlgorithmCfg, RslRlRmaStudentCfg
from oamt.tasks import mdp as oamt_mdp

HISTORY_LENGTH = 50  # steps, as in the paper; 1 s at the 50 Hz control rate here


def height_scan_term(sensor: str) -> ObsTerm:
    return ObsTerm(
        func=mdp.height_scan, params={"sensor_cfg": SceneEntityCfg(sensor)}, clip=(-1.0, 1.0)
    )


@configclass
class HeightScanCfg(ObsGroup):
    height_scan = height_scan_term("height_scanner")


@configclass
class EnvFactorsCfg(ObsGroup):
    env_factors = ObsTerm(func=oamt_mdp.body_factors)
    height_patch = height_scan_term("height_patch")
    friction: ObsTerm | None = ObsTerm(func=oamt_mdp.friction_factor)


def add_history(observations: ObservationsCfg) -> None:
    """`history`: the last policy observations without the command, oldest first."""
    history = replace(observations.policy)
    history.velocity_commands = None
    history.history_length = HISTORY_LENGTH
    history.flatten_history_dim = False  # (num_envs, time, features) for the 1-D CNN
    observations.history = history  # ty: ignore[missing-attribute]  # not every observations cfg declares it


def _ground_scanner(body: str, size: list[float], resolution: float) -> RayCasterCfg:
    """Yaw-aligned grid of rays onto the terrain under `body`."""
    return RayCasterCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/{body}",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=resolution, size=size),
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,  # Newton: the terrain is the one mesh all envs share
    )


def add_ground_scans(cfg: LocomotionVelocityRoughEnvCfg, body: str) -> None:
    """The critic's 187-point `height_scanner` and the env factors' 15-point `height_patch`, under `body`."""
    scan, patch = _ground_scanner(body, [1.6, 1.0], 0.1), _ground_scanner(body, [0.8, 0.4], 0.2)
    scan.update_period = patch.update_period = cfg.decimation * cfg.sim.dt
    cfg.scene.height_scanner = scan
    cfg.scene.height_patch = patch  # ty: ignore[missing-attribute]  # the scene takes any sensor field


def add_privileged(cfg: LocomotionVelocityRoughEnvCfg, body: str) -> None:
    """The critic's and RMA encoder's `env_factors` (`body`'s mass and CoM, height patch, random friction) and scan."""
    factors = EnvFactorsCfg()
    factors.env_factors.params = {"base_body_name": body}
    if cfg.events.physics_material.func is not oamt_mdp.robot_friction:
        factors.friction = None
    cfg.observations.env_factors = factors  # ty: ignore[missing-attribute]
    cfg.observations.height_scan = HeightScanCfg()  # ty: ignore[missing-attribute]
    add_ground_scans(cfg, body)


PRIVILEGED_OBS_GROUPS = {
    "actor": ["policy"],
    "critic": ["policy", "env_factors", "height_scan"],
}
RMA_OBS_GROUPS = {**PRIVILEGED_OBS_GROUPS, "env_factors": ["env_factors"]}
RMA_ACTOR = RslRlRmaActorCfg(
    hidden_dims=[512, 256, 128],
    activation="elu",
    obs_normalization=False,
    distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
)


@configclass
class RmaAdaptRunnerCfg(RslRlDistillationRunnerCfg):
    """Phase 2 on a frozen phase-1 actor (`--checkpoint <phase-1 model.pt>`); paper: lr 5e-4, 4 mini-batches.

    Keep the default `--resume_optimizer_state`: with it off, rsl_rl expects a phase-2 checkpoint.
    """

    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 50
    obs_groups = {
        **RMA_OBS_GROUPS,
        "student": ["policy"],
        "teacher": ["policy"],
        "history": ["history"],
    }
    student = RslRlRmaStudentCfg()
    teacher = RMA_ACTOR
    algorithm = RslRlRmaAdaptationAlgorithmCfg()
