"""Newton's MuJoCo solver set up to treat the compliant tiles like PhysX's compliant contact."""

from __future__ import annotations

import numpy as np

# newton#5766 (MuJoCo force-space damping ratio); flip by hand when the pin carries the fix
NEWTON_5766_FIXED = False


def soft_tiles_like_physx(terrain_prim: str) -> None:
    """Call once the env exists.

    PhysX compliant contact is a spring of the tile material's stiffness [N/m] and damping [N s/m]. MuJoCo's
    force-space mode scales the gains by the bodies' inverse weight, which gets the resting sinkage right; it only
    applies between two force-space shapes and mixes their gains, so the robots switch too and the tiles get geom
    priority. MuJoCo's constraint impedance d (solimp[1]) then makes the contact move as if the foot were 1/(1-d)
    heavier, dropping the damping ratio by sqrt(1-d), so the tiles' damping is scaled up by 1/sqrt(1-d).
    """
    # importing the solver manager loads USD, which must wait for Kit on Isaac Sim
    from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415
    from newton import ModelFlags  # noqa: PLC0415
    from newton._src.solvers.mujoco.constants import SOLREF_MODE_FORCE_SPACE  # noqa: PLC0415, PLC2701

    model, solver = NewtonManager.get_model(), NewtonManager._solver  # noqa: SLF001
    labels = list(model.shape_label)
    soft = [i for i, label in enumerate(labels) if label.startswith(f"{terrain_prim}/soft_")]
    robots = [i for i, label in enumerate(labels) if "/Robot/" in label]
    if not robots or solver is None:
        raise RuntimeError(f"Found {len(robots)} robot shapes and solver {solver}.")
    if not soft:  # a rigid-only ground
        return
    mode = model.mujoco.solref_mode.numpy()
    mode[soft + robots] = SOLREF_MODE_FORCE_SPACE
    model.mujoco.solref_mode.assign(mode)
    if not NEWTON_5766_FIXED:
        kd = model.shape_material_kd.numpy()
        kd[soft] /= np.sqrt(1.0 - model.mujoco.geom_solimp.numpy()[soft, 1])
        model.shape_material_kd.assign(kd)
    priority = solver.mjw_model.geom_priority.numpy()
    geom_to_shape = solver.mjc_geom_to_newton_shape.numpy()  # (world, geom) -> shape
    geom_is_soft = np.isin(geom_to_shape, soft).any(axis=0)
    priority[geom_is_soft] = 1
    solver.mjw_model.geom_priority.assign(priority)
    solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)
