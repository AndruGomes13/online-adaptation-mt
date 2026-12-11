"""The soil's Warp kernels: Bekker sinkage, carving the prints, rising back."""

import warp as wp


@wp.func
def sunk_radius(z: float, r: float) -> float:
    """Radius of the sunk part of a sphere of radius `r` at depth `z`; `r` once past its equator."""
    s = wp.min(z, r)
    return wp.sqrt(2.0 * r * s - s * s)


@wp.func
def bekker_sinkage(
    load: float, k: float, n: float, a: float, b: float, r: float, max_sink: float
) -> float:
    """Sinkage [m] of a foot carrying `load` [N] at p = k z^n, capped at `max_sink`.

    The foot is a 2a x 2b sole rounded by a sphere of radius `r`: a = b = 0 is a sphere, r = 0 a flat sole. The
    pressure acts on the projected area of the sunk part, 4ab + 4(a + b) c + pi c^2 with c the sunk radius, so the
    carried load grows monotonically with z and bisection finds where it equals `load`.
    """
    lo, hi = float(0.0), max_sink  # noqa: UP018  # a Warp variable, not a constant
    for _ in range(20):  # max_sink / 2^20: well below a micron
        z = 0.5 * (lo + hi)
        c = sunk_radius(z, r)
        if k * wp.pow(z, n) * (4.0 * a * b + 4.0 * (a + b) * c + wp.pi * c * c) < load:
            lo = z
        else:
            hi = z
    return hi


@wp.kernel
def carve(
    elevations: wp.array[float],
    offsets: wp.array[wp.int32],  # of each env's field in `elevations`
    feet: wp.array2d[wp.vec3],  # the rounding sphere's centre (a flat sole's bottom), env frame
    yaw: wp.array2d[float],  # of each sole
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
    a: float,
    b: float,
    r: float,
    max_sink: float,
) -> None:
    """Sink each loaded foot's print at once to where the soil carries its load; prints never rise here."""
    env, foot = wp.tid()
    if load[env, foot] <= 0.0:
        return
    sink = bekker_sinkage(load[env, foot], k, n, a, b, r, max_sink)
    # the sunk part's reach past the sole, plus a cell: the surface is interpolated between nodes
    reach = sunk_radius(sink, r) + wp.max(dx, dy)
    # not below the base
    target = wp.max(surface[env, foot] - sink, 0.0) / depth
    p = feet[env, foot]
    cos, sin = wp.cos(yaw[env, foot]), wp.sin(yaw[env, foot])
    # the cells of the print's bounding box
    extent = wp.sqrt(a * a + b * b) + reach
    c0 = wp.max(int(wp.ceil((p[0] - extent - x0) / dx)), 0)
    c1 = wp.min(int((p[0] + extent - x0) / dx), ncol - 1)
    r0 = wp.max(int(wp.ceil((p[1] - extent - y0) / dy)), 0)
    r1 = wp.min(int((p[1] + extent - y0) / dy), nrow - 1)
    for i in range(r0, r1 + 1):
        y = y0 + float(i) * dy - p[1]
        for j in range(c0, c1 + 1):
            x = x0 + float(j) * dx - p[0]
            # how far the cell lies outside the sole, in the sole's frame
            u = wp.max(wp.abs(cos * x + sin * y) - a, 0.0)
            v = wp.max(wp.abs(cos * y - sin * x) - b, 0.0)
            if u * u + v * v < reach * reach:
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
