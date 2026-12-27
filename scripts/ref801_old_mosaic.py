"""One-off mosaic for ***RETRY_REF_801_OLD.

OpenCV places 56 of 57 tiles and excludes file X5_Y5. Positions of the 56 come from the saved
OpenCV run (coverage.json, scaled by the registration resolution); X5_Y5 is placed from a
measured offset to X5_Y8. Composed with wood_stitch.compose (translation only).
"""

import argparse
import json
import os
import re
import shutil

import cv2
import numpy as np

from wood_stitch.compose import compose
from wood_stitch.image_io import read_image, write_image
from wood_stitch.stitch import to_uint8

PIXEL_SIZE_UM = 0.33819542379720452
MANUAL = {"tile": (5, 5), "relative_to": (5, 8), "dx": -273, "dy": -1141, "score": 0.90, "patches": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("coverage", help="coverage.json from the all-57-tile OpenCV run")
    ap.add_argument("outdir")
    a = ap.parse_args()
    c = json.load(open(a.coverage))
    h, w = 3072, 4080
    st = cv2.Stitcher.create(cv2.Stitcher_SCANS)
    scale = min(1.0, (st.registrationResol() * 1e6 / (h * w)) ** 0.5)
    paths, pos = {}, {}
    for fp in c["input_files"]:
        m = re.search(r"X(\d+)_Y(\d+)_", os.path.basename(fp))
        paths[(int(m[1]), int(m[2]))] = fp
    for n, t in zip(c["used"], c["transforms"]):
        m = re.search(r"X(\d+)_Y(\d+)_", n)
        pos[(int(m[1]), int(m[2]))] = (-t["R"][0][2] / scale, -t["R"][1][2] / scale)
    missing = set(paths) - set(pos)
    if missing != {MANUAL["tile"]}:
        raise SystemExit(f"Unexpected unplaced tiles: {sorted(missing)}")
    ref = pos[MANUAL["relative_to"]]
    # measured shift new->ref is (dx, dy); registered convention: pos[ref] = pos[new] - (dx, dy)
    pos[MANUAL["tile"]] = (ref[0] + MANUAL["dx"], ref[1] + MANUAL["dy"])
    os.makedirs(a.outdir, exist_ok=True)

    def load(t):
        return to_uint8(read_image(paths[t])[0])

    tmp = os.path.join(a.outdir, "canvas.npy")
    canvas, origin = compose(
        load,
        pos,
        (h, w),
        canvas_factory=lambda s: np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=s),
    )
    shape = canvas.shape[:2]
    write_image(
        os.path.join(a.outdir, "mosaic.ome.tif"),
        canvas,
        (PIXEL_SIZE_UM, PIXEL_SIZE_UM),
        {"note": "ref801 hybrid: OpenCV positions + manual X5_Y5"},
    )
    del canvas
    os.remove(tmp)
    shutil.copy(a.coverage, os.path.join(a.outdir, "opencv_coverage.json"))
    json.dump(
        {
            "scale": scale,
            "origin_px": [int(origin[0]), int(origin[1])],
            "manual": MANUAL,
            "positions": {f"X{x}_Y{y}": list(p) for (x, y), p in sorted(pos.items())},
        },
        open(os.path.join(a.outdir, "positions.json"), "w"),
        indent=1,
    )
    print("mosaic written, tiles:", len(pos), "shape:", shape)


if __name__ == "__main__":
    main()
