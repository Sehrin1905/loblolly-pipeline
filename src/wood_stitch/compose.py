"""Compose a mosaic from solved tile positions: each pixel comes from the nearest tile center."""

import numpy as np


def compose(load, positions, tile_shape, canvas_factory=None, background=255):
    """positions: {(x, y): (pos_x, pos_y)} in pixels (x right, y down), tiles of tile_shape (h, w).

    load((x, y)) returns an (h, w, 3) uint8 array. Returns (canvas, origin) where origin is the
    (x, y) of the canvas corner in position coordinates.
    """
    h, w = tile_shape
    tiles = sorted(positions)
    px = {t: int(round(positions[t][0])) for t in tiles}
    py = {t: int(round(positions[t][1])) for t in tiles}
    ox, oy = min(px.values()), min(py.values())
    width = max(px.values()) - ox + w
    height = max(py.values()) - oy + h
    shape = (height, width, 3)
    canvas = canvas_factory(shape) if canvas_factory else np.empty(shape, np.uint8)
    canvas[...] = background
    centers = {t: (px[t] - ox + w / 2.0, py[t] - oy + h / 2.0) for t in tiles}
    for t in tiles:
        x0, y0 = px[t] - ox, py[t] - oy
        cx, cy = centers[t]
        xs = np.arange(x0, x0 + w, dtype=np.float64)
        ys = np.arange(y0, y0 + h, dtype=np.float64)
        mask = np.ones((h, w), bool)
        for n in tiles:
            if n == t:
                continue
            nx, ny = px[n] - ox, py[n] - oy
            if nx >= x0 + w or nx + w <= x0 or ny >= y0 + h or ny + h <= y0:
                continue
            mx, my = centers[n]
            # closer to t than to n:  2(n-t).p < |n|^2 - |t|^2
            lhs = 2 * (mx - cx) * xs[None, :] + 2 * (my - cy) * ys[:, None]
            rhs = (mx**2 + my**2) - (cx**2 + cy**2)
            closer = (lhs < rhs) | ((lhs == rhs) & (t < n))
            inside = ((xs >= nx) & (xs < nx + w))[None, :] & ((ys >= ny) & (ys < ny + h))[:, None]
            mask &= closer | ~inside  # a neighbor only wins pixels it actually covers
        img = load(t)
        region = canvas[y0 : y0 + h, x0 : x0 + w]
        region[mask] = img[mask]
    return canvas, (ox, oy)
