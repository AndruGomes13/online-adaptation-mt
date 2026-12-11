"""The height map's Warp kernel: rays cast straight down onto a mesh."""

import warp as wp


@wp.kernel
def cast_down(
    mesh: wp.uint64,
    x0: float,
    y0: float,
    res: float,
    top: float,
    miss: float,
    heights: wp.array2d[float],
) -> None:
    """The mesh's top at each grid node (x0 + j res, y0 + i res), cast from `top`; `miss` where no face lies below."""
    i, j = wp.tid()
    start = wp.vec3(x0 + float(j) * res, y0 + float(i) * res, top)
    query = wp.mesh_query_ray(mesh, start, wp.vec3(0.0, 0.0, -1.0), 1.0e6)
    heights[i, j] = wp.where(query.result, top - query.t, miss)
