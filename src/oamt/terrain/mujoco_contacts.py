"""Newton's MuJoCo solver set up to treat grounds like PhysX: compliant contact, and a floor that decides the friction.

Soft grounds get MuJoCo's force-space contact; grounds that decide the friction (the ice, the tiles) get geom priority,
and the slippery ones a small friction gain.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np

from oamt.newton_sim import newton_backend

if TYPE_CHECKING:
    from newton import Model

# newton#5766 (MuJoCo force-space damping ratio); flip by hand when the pin carries the fix
NEWTON_5766_FIXED = False
# [N s/m] Newton's default is 1000; with 30 a foot sliding on the ice stays down at 1 m/s and is off it for a tenth
# of the steps at 3 m/s; a smaller gain lets a loaded foot creep
SLIPPERY_FRICTION_GAIN = 30.0
# the friction below which a ground gets that gain: on grippier ones the loaded feet creep with it and the robots fall
SLIPPERY = 0.5


def slippery_shapes_like_physx(pattern: str) -> None:
    """Call once the env exists; the shapes whose label matches `pattern` are a low-friction ground.

    They get geom priority, so their friction decides the contact as PhysX's "min" does while the robot's is higher,
    and, below a friction of `SLIPPERY`, a small friction gain. MuJoCo's convex contact pushes a sliding contact apart
    at about mu times its slip speed, scaled by the damping of the friction rows, which the elliptic cone sets from the
    gain: with Newton's default a foot sliding on ice is lifted off it, where PhysX keeps it down.
    """
    prioritize_shapes(pattern)
    model = newton_backend().model
    assert model is not None
    friction, gains = model.shape_material_mu.numpy(), model.shape_material_kf.numpy()
    slippery = [i for i in _matching(model, pattern) if friction[i] < SLIPPERY]
    gains[slippery] = SLIPPERY_FRICTION_GAIN
    model.shape_material_kf.assign(gains)


def soft_shapes_like_physx(pattern: str, required: bool = False) -> None:
    """Call once the env exists; the shapes whose label matches `pattern` (`re.search`) are the soft ones.

    With no match it does nothing (a rigid-only ground), or raises if the soft shapes are `required`.

    PhysX compliant contact is a spring of the tile material's stiffness [N/m] and damping [N s/m]. MuJoCo's
    force-space mode scales the gains by the bodies' inverse weight, which gets the resting sinkage right on the
    elliptic cone; it only applies between two force-space shapes and mixes their gains, so the robots switch too and
    the tiles get geom priority. MuJoCo's constraint impedance d (solimp) makes the contact move as if the foot were
    1/(1-d) heavier, so the tiles take d = 0.5: at the default 0.95 soft ground answers a step several times too late.
    The damping ratio drops by sqrt(1-d), so the tiles' damping is scaled up by 1/sqrt(1-d).
    """
    from newton._src.solvers.mujoco.constants import SOLREF_MODE_FORCE_SPACE  # noqa: PLC0415, PLC2701

    backend = newton_backend()
    model = backend.model
    assert model is not None
    soft, robots = _matching(model, pattern), _matching(model, "/Robot/")
    if not robots:
        raise RuntimeError("Found no robot shapes.")
    if not soft:
        if required:
            raise RuntimeError(f"Found no shapes matching {pattern!r}.")
        return  # a rigid-only ground
    if backend.solver is None:  # before the model is changed: a retry would rescale kd twice
        raise RuntimeError("The Newton solver does not exist yet.")
    mode = model.mujoco.solref_mode.numpy()
    mode[soft + robots] = SOLREF_MODE_FORCE_SPACE
    model.mujoco.solref_mode.assign(mode)
    solimp = model.mujoco.geom_solimp.numpy()
    solimp[soft, :2] = 0.5
    model.mujoco.geom_solimp.assign(solimp)
    if not NEWTON_5766_FIXED:
        kd = model.shape_material_kd.numpy()
        kd[soft] /= np.sqrt(1.0 - solimp[soft, 1])
        model.shape_material_kd.assign(kd)
    prioritize_shapes(pattern)


def prioritize_shapes(pattern: str) -> None:
    """Give the shapes whose label matches `pattern` geom priority, so their friction and contact parameters win.

    Without it MuJoCo takes the larger friction of the two shapes, so a low-friction ground has none of its own.
    With no match it raises.
    """
    from newton import ModelFlags  # noqa: PLC0415

    backend = newton_backend()
    model, solver = backend.model, backend.solver
    assert model is not None
    if solver is None:
        raise RuntimeError("The Newton solver does not exist yet.")
    shapes = _matching(model, pattern)
    if not shapes:
        raise RuntimeError(f"Found no shapes matching {pattern!r}.")
    priority = solver.mjw_model.geom_priority.numpy()
    geom_to_shape = solver.mjc_geom_to_newton_shape.numpy()  # (world, geom) -> shape
    priority[np.isin(geom_to_shape, shapes).any(axis=0)] = 1
    solver.mjw_model.geom_priority.assign(priority)
    solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)


def _matching(model: Model, pattern: str) -> list[int]:
    return [i for i, label in enumerate(model.shape_label) if re.search(pattern, label)]
