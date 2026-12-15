"""Strict calibrated stitching: every declared tile must be used."""

import re
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from .artifacts import write_json
from .image_io import tiff_info, read_image, write_image
from .storage import is_sidecar


def read_pixel_size(path):
    info = tiff_info(path)
    if not np.isclose(info["pixel_size_x_um"], info["pixel_size_y_um"]):
        raise ValueError("Scalar calibration requested for anisotropic pixels")
    return info["pixel_size_x_um"]


def tile_paths(directory):
    return sorted(
        p
        for p in Path(directory).rglob("*")
        if p.is_file() and p.suffix.lower() in (".tif", ".tiff") and not is_sidecar(p.as_posix())
    )


def to_uint8(img):
    """uint8 passes through; 12-bit data in a uint16 container is shifted down by 4 bits."""
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        if img.max() > 4095:
            raise ValueError("uint16 tile exceeds the 12-bit range; scaling is unverified")
        return (img >> 4).astype(np.uint8)
    raise ValueError(f"Unsupported tile dtype: {img.dtype}")


def stitch(
    tile_dir,
    out_path="mosaic.ome.tif",
    *,
    paths=None,
    max_input_gb=2.0,
    provenance=None,
    method="opencv",
    grid_prior_tiles=(),
):
    paths = list(paths) if paths is not None else tile_paths(tile_dir)
    if not paths:
        raise ValueError("No TIFF tiles supplied")
    if method == "registered":
        return stitch_registered(paths, out_path, grid_prior_tiles=grid_prior_tiles, provenance=provenance)
    if method != "opencv":
        raise ValueError(f"Unknown stitch_method: {method!r}")
    infos = [tiff_info(p) for p in paths]
    scales = [(i["pixel_size_x_um"], i["pixel_size_y_um"]) for i in infos]
    if any(not np.allclose(s, scales[0], rtol=1e-6, atol=0) for s in scales):
        raise ValueError("Tiles have inconsistent physical calibration")
    if not np.isclose(*scales[0], rtol=1e-6, atol=0):
        raise ValueError("Stitching anisotropic pixels needs a calibrated resampling step")
    if any(i["dtype"] not in ("uint8", "uint16") or len(i["shape"]) != 3 for i in infos):
        raise ValueError("Stitching requires single-plane uint8 or 12-bit uint16 RGB TIFFs")
    decoded_bytes = sum(int(np.prod(i["shape"])) for i in infos)
    if decoded_bytes > max_input_gb * 1e9:
        raise MemoryError(
            f"Tiles alone need {decoded_bytes / 1e9:.2f} GB; input limit is {max_input_gb} GB. "
            "Choose a smaller pilot or explicitly raise the limit on a profiled machine."
        )
    images = [to_uint8(read_image(p)[0]) for p in paths]
    coverage = {
        "expected": [p.name for p in paths],
        "input_files": [str(p) for p in paths],
        "used": [],
        "excluded": [],
        "complete": False,
        "transforms": [],
    }
    if len(images) == 1:
        mosaic = images[0]
        used = [0]
    else:
        st = cv2.Stitcher.create(cv2.Stitcher_SCANS)
        st.setCompositingResol(-1)  # do not silently downsample at rendering time
        status, mosaic = st.stitch(images)
        used = list(map(int, st.component())) if status == cv2.Stitcher_OK else []
        for cam in st.cameras() if status == cv2.Stitcher_OK else []:
            matrix = np.asarray(cam.R)
            coverage["transforms"].append({"R": matrix.tolist(), "K": cam.K().tolist()})
            singular = np.linalg.svd(matrix[:2, :2], compute_uv=False)
            coverage["transforms"][-1]["singular_values"] = singular.tolist()
        bad = [
            i
            for i, t in enumerate(coverage["transforms"])
            if not np.allclose(t["singular_values"], 1.0, atol=0.01, rtol=0)
        ]
        if bad:
            coverage["scale_check_failed_cameras"] = bad
            coverage["used"] = [paths[i].name for i in used]
            coverage["excluded"] = [paths[i].name for i in range(len(paths)) if i not in used]
            write_json(Path(out_path).with_name("coverage.json"), coverage)
            raise ValueError(
                f"Registration changes physical scale by more than 1% for {len(bad)} cameras; "
                "review tile transforms"
            )
        if status != cv2.Stitcher_OK:
            write_json(Path(out_path).with_name("coverage.json"), coverage)
            raise RuntimeError(f"Stitching failed with status code {status}")
    coverage["used"] = [paths[i].name for i in used]
    coverage["excluded"] = [paths[i].name for i in range(len(paths)) if i not in used]
    coverage["complete"] = len(used) == len(paths)
    write_json(Path(out_path).with_name("coverage.json"), coverage)
    if not coverage["complete"]:
        raise ValueError(f"Incomplete mosaic: excluded tiles {coverage['excluded']}")
    write_image(out_path, mosaic, scales[0], provenance)
    return coverage


_GRID = re.compile(r"_X(\d+)_Y(\d+)_\d+\.tiff?$", re.IGNORECASE)


def parse_grid(paths):
    """Map (x, y) grid position -> path from tile filenames; duplicates are an error."""
    tiles = {}
    for p in paths:
        m = _GRID.search(Path(p).name)
        if not m:
            raise ValueError(f"Tile name has no _X<n>_Y<n>_ grid position: {Path(p).name}")
        key = (int(m[1]), int(m[2]))
        if key in tiles:
            raise ValueError(
                f"Two tiles claim grid position X{key[0]}_Y{key[1]} "
                f"({tiles[key].name}, {Path(p).name}); choose one with skip_tiles"
            )
        tiles[key] = Path(p)
    return tiles


def parse_tile_names(names):
    out = set()
    for n in names:
        m = re.fullmatch(r"X(\d+)_Y(\d+)", n)
        if not m:
            raise ValueError(f"grid_prior_tiles entries look like 'X18_Y1', got {n!r}")
        out.add((int(m[1]), int(m[2])))
    return out


def _name(t):
    return f"X{t[0]}_Y{t[1]}"


def stitch_registered(paths, out_path, *, grid_prior_tiles=(), provenance=None):
    """Translation-only registration (register.py) + nearest-center composition (compose.py).

    Fails unless every tile is placed by measurement or explicitly listed in grid_prior_tiles.
    """
    from .compose import compose
    from .register import measure_sample, solve_positions

    by_grid = parse_grid(paths)
    allowed = parse_tile_names(grid_prior_tiles)
    unknown = allowed - set(by_grid)
    if unknown:
        raise ValueError(f"grid_prior_tiles names tiles not in this sample: {sorted(unknown)}")
    infos = {t: tiff_info(p) for t, p in by_grid.items()}
    scales = [(i["pixel_size_x_um"], i["pixel_size_y_um"]) for i in infos.values()]
    if any(not np.allclose(sc, scales[0], rtol=1e-6, atol=0) for sc in scales):
        raise ValueError("Tiles have inconsistent physical calibration")
    if not np.isclose(*scales[0], rtol=1e-6, atol=0):
        raise ValueError("Stitching anisotropic pixels needs a calibrated resampling step")
    shapes = {tuple(i["shape"]) for i in infos.values()}
    if len(shapes) != 1 or any(
        i["dtype"] not in ("uint8", "uint16") or len(i["shape"]) != 3 for i in infos.values()
    ):
        raise ValueError("Registered stitching needs same-size uint8 or 12-bit uint16 RGB tiles")
    height, width = next(iter(shapes))[:2]

    def color(t):
        return to_uint8(read_image(by_grid[t])[0])

    @lru_cache(maxsize=40)
    def gray(t):
        return cv2.cvtColor(color(t), cv2.COLOR_BGR2GRAY)

    tiles = sorted(by_grid)
    mx, my = np.median([t[0] for t in tiles]), np.median([t[1] for t in tiles])
    anchor = min(tiles, key=lambda t: abs(t[0] - mx) + abs(t[1] - my))
    pairs = measure_sample(gray, tiles)
    solved = solve_positions(tiles, pairs, anchor)
    flags = solved["flags"]
    unplaced = sorted(t for t, f in flags.items() if f == "unplaced")
    blocking = [t for t in unplaced if t not in allowed]
    residuals = np.array(solved["residuals"]) if solved["residuals"] else np.zeros(1)
    coverage = {
        "method": "registered",
        "expected": [p.name for p in by_grid.values()],
        "input_files": [str(p) for p in by_grid.values()],
        "anchor": _name(anchor),
        "positions": {_name(t): list(solved["pos"][t]) for t in tiles},
        "flags": {_name(t): f for t, f in flags.items()},
        "single_link": [_name(t) for t, f in flags.items() if f == "single_link"],
        "unplaced": [_name(t) for t in unplaced],
        "grid_prior_tiles": [_name(t) for t in sorted(allowed)],
        "dropped_pairs": [
            {"a": _name(d["a"]), "b": _name(d["b"]), "score": d["score"], "residual": d["residual"]}
            for d in solved["dropped"]
        ],
        "pairs_measured": len(pairs),
        "pairs_used": len(solved["used"]),
        "residual_px": {
            "median": float(np.median(residuals)),
            "max": float(residuals.max()),
        },
        "pairs": [
            {
                "a": _name(p["a"]),
                "b": _name(p["b"]),
                "kind": p["kind"],
                "score": None if np.isnan(p["score"]) else float(p["score"]),
                "dx": int(p["dx"]),
                "dy": int(p["dy"]),
            }
            for p in pairs
        ],
        "used": [],
        "excluded": [],
        "complete": False,
        "transforms": [],
    }
    coverage_path = Path(out_path).with_name("coverage.json")
    if blocking:
        write_json(coverage_path, coverage)
        raise ValueError(
            f"Tiles not placed by measurement and not in grid_prior_tiles: {[_name(t) for t in blocking]}"
        )
    tmp = tempfile.mkdtemp(dir=Path(out_path).parent)
    try:

        def factory(shape):
            return np.lib.format.open_memmap(f"{tmp}/canvas.npy", mode="w+", dtype=np.uint8, shape=shape)

        canvas, origin = compose(color, solved["pos"], (height, width), canvas_factory=factory)
        coverage["origin_px"] = [int(origin[0]), int(origin[1])]
        coverage["used"] = [by_grid[t].name for t in tiles]
        coverage["complete"] = True
        write_json(coverage_path, coverage)
        write_image(out_path, canvas, scales[0], provenance)
        del canvas
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return coverage
