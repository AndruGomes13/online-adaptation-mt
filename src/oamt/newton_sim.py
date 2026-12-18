"""The running Newton simulation."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab_newton.physics import NewtonManager
    from isaaclab_newton.physics.newton_backend import NewtonBackend


def newton_manager() -> NewtonManager:
    from isaaclab.sim import SimulationContext  # noqa: PLC0415
    from isaaclab_newton.physics import NewtonManager  # noqa: PLC0415

    sim = SimulationContext.instance()
    manager = sim.backend_manager if sim is not None else None
    if not isinstance(manager, NewtonManager):
        raise RuntimeError("No Newton simulation is running.")
    return manager


def newton_backend() -> NewtonBackend:
    """The running simulation's Newton backend: its `model` and `solver`."""
    backend = newton_manager().backend
    if backend is None:
        raise RuntimeError("The Newton simulation has no backend yet.")
    return backend
