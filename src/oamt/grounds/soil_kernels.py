"""The soil's Warp kernels: Bekker sinkage, carving the prints, rising back."""

import warp as wp


@wp.func
def bekker_sinkage(load: float, k: float, n: float, r: float, max_sink: float) -> float:
    """Sinkage [m] of a sphere of radius `r` carrying `load` [N] at p = k z^n, capped at `max_sink`.

    The pressure acts on the projected area of the sunk part, pi (2 r z - z^2) up to z = r and pi r^2 beyond, so
    the carried load grows monotonically with z and bisection finds where it equals `load`.
    """
    lo, hi = float(0.0), max_sink  # noqa: UP018  # a Warp variable, not a constant
    for _ in range(20):  # max_sink / 2^20: well below a micron
        z = 0.5 * (lo + hi)
        s = wp.min(z, r)
        if k * wp.pow(z, n) * wp.pi * (2.0 * r * s - s * s) < load:
            lo = z
        else:
            hi = z
    return hi


@wp.kernel
def carve(
    elevations: wp.array[float],
    offsets: wp.array[wp.int32],  # of each env's field in `elevations`
    feet: wp.array2d[wp.vec3],  # env frame
    load: wp.array2d[float],
    surface: wp.array2d[float],  # undisturbed, under each foot, over the base
    x0: float,
    y0: float,
    dx: float,
    dy: float,
    nrow: int,
    ncol: int,
    depth: float,
    k: float,
    n: float,
    r: float,
    max_sink: float,
) -> None:
    """Sink each loaded foot's print at once to where the soil carries its load; prints never rise here."""
    env, foot = wp.tid()
    if load[env, foot] <= 0.0:
        return
    sink = bekker_sinkage(load[env, foot], k, n, r, max_sink)
    s = wp.min(sink, r)
    # the sunk cap's radius up to the foot's, plus a cell: the surface is interpolated between nodes
    radius = wp.sqrt(2.0 * r * s - s * s) + wp.max(dx, dy)
    # not below the base
    target = wp.max(surface[env, foot] - sink, 0.0) / depth
    p = feet[env, foot]
    # the cells of the print's bounding box
    c0 = wp.max(int(wp.ceil((p[0] - radius - x0) / dx)), 0)
    c1 = wp.min(int((p[0] + radius - x0) / dx), ncol - 1)
    r0 = wp.max(int(wp.ceil((p[1] - radius - y0) / dy)), 0)
    r1 = wp.min(int((p[1] + radius - y0) / dy), nrow - 1)
    for i in range(r0, r1 + 1):
        y = y0 + float(i) * dy - p[1]
        for j in range(c0, c1 + 1):
            x = x0 + float(j) * dx - p[0]
            if x * x + y * y < radius * radius:
                wp.atomic_min(elevations, offsets[env] + i * ncol + j, target)


@wp.kernel
def rise(
    elevations: wp.array[float],
    offsets: wp.array[wp.int32],
    rest: wp.array[float],
    step: float,
) -> None:
    """Raise every cell toward `rest` by at most `step`; an infinite step resets the field."""
    env, cell = wp.tid()
    i = offsets[env] + cell
    elevations[i] = wp.min(rest[cell], elevations[i] + step)
