"""Newton's MuJoCo solver set up to treat grounds like PhysX: compliant contact, and a floor that decides the friction.

Soft grounds get MuJoCo's force-space contact; grounds that decide the friction (the ice, the tiles) get geom priority,
and the ice a small friction gain.
"""

from __future__ import annotations

import re

import numpy as np

# newton#5766 (MuJoCo force-space damping ratio); flip by hand when the pin carries the fix
NEWTON_5766_FIXED = False
# [N s/m] friction gain (Newton's kf) of the low-friction grounds (`slippery_shapes_like_physx`); Newton's default
# is 1000
SLIPPERY_FRICTION_GAIN = 30.0


def slippery_shapes_like_physx(pattern: str) -> None:
    """Call once the env exists; the shapes whose label matches `pattern` are a low-friction ground.

    They get geom priority (`prioritize_shapes`): their friction then decides the contact, where PhysX's "min" takes
    the lower of the ground's and the robot's, the same while the robot's is the higher one.

    They also get a small friction gain. MuJoCo's convex contact pushes a sliding contact apart at about mu times its
    slip speed, scaled by the damping of the contact's friction rows (with the elliptic cone, set from the shapes'
    friction gain): with Newton's default gain a foot sliding on 0.3 ice at 1 m/s is off it for a third of the
    steps, and a PhysX-trained gait, which slides its feet there, walks at half speed; PhysX keeps the foot down.
    With this gain the foot stays down at 1 m/s and is off for a tenth of the steps at 3 m/s. A smaller one lets a
    loaded foot creep, and the policies walk faster than commanded. The solver's higher impratio
    (`oamt.tasks.bench.blind_on_physx`) holds a foot pushed below the friction limit.
    """
    prioritize_shapes(pattern)
    from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415

    model = NewtonManager.get_model()
    shapes = [i for i, label in enumerate(model.shape_label) if re.search(pattern, label)]
    gains = model.shape_material_kf.numpy()
    gains[shapes] = SLIPPERY_FRICTION_GAIN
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
    # importing the solver manager loads USD, which must wait for Kit on Isaac Sim
    from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415
    from newton._src.solvers.mujoco.constants import SOLREF_MODE_FORCE_SPACE  # noqa: PLC0415, PLC2701

    model = NewtonManager.get_model()
    labels = list(model.shape_label)
    soft = [i for i, label in enumerate(labels) if re.search(pattern, label)]
    robots = [i for i, label in enumerate(labels) if "/Robot/" in label]
    if not robots:
        raise RuntimeError("Found no robot shapes.")
    if not soft:
        if required:
            raise RuntimeError(f"Found no shapes matching {pattern!r}.")
        return  # a rigid-only ground
    if NewtonManager._solver is None:  # noqa: SLF001  # before the model is changed: a retry would rescale kd twice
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
    from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415
    from newton import ModelFlags  # noqa: PLC0415

    model, solver = NewtonManager.get_model(), NewtonManager._solver  # noqa: SLF001
    if solver is None:
        raise RuntimeError("The Newton solver does not exist yet.")
    shapes = [i for i, label in enumerate(model.shape_label) if re.search(pattern, label)]
    if not shapes:
        raise RuntimeError(f"Found no shapes matching {pattern!r}.")
    priority = solver.mjw_model.geom_priority.numpy()
    geom_to_shape = solver.mjc_geom_to_newton_shape.numpy()  # (world, geom) -> shape
    priority[np.isin(geom_to_shape, shapes).any(axis=0)] = 1
    solver.mjw_model.geom_priority.assign(priority)
    solver.notify_model_changed(ModelFlags.SHAPE_PROPERTIES)
