import csv
import os
import time
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops
from wood_stitch.image_io import read_image
from wood_stitch.segment import create_model, segment

S = 0.33819542379720452
d = os.path.expanduser("~/loblolly-scratch/ref801_mosaic/")
mosaic = read_image(d + "mosaic.ome.tif")[0]
tmask = read_image(d + "tissue_mask.ome.tif")[0] > 0
H, W = tmask.shape
STRIDE, M = 1600, 200
ys, xs = list(range(0, H, STRIDE)), list(range(0, W, STRIDE))
wins = []
for yi, cy0 in enumerate(ys):
    cy1 = ys[yi + 1] if yi + 1 < len(ys) else H
    for xi, cx0 in enumerate(xs):
        cx1 = xs[xi + 1] if xi + 1 < len(xs) else W
        y0, y1, x0, x1 = max(0, cy0 - M), min(H, cy1 + M), max(0, cx0 - M), min(W, cx1 + M)
        if tmask[y0:y1, x0:x1].mean() >= 0.02:
            wins.append((cy0, cy1, cx0, cx1, y0, y1, x0, x1))
print("windows to run:", len(wins), flush=True)
out = np.lib.format.open_memmap(d + "labels_full.npy", mode="w+", dtype=np.uint32, shape=(H, W))
model, info = create_model({"device": "mps", "model": "cpsam_v2"})
f = open(d + "cells_full.csv", "w", newline="")
w = csv.writer(f)
w.writerow(
    [
        "label",
        "cx_px",
        "cy_px",
        "area_px",
        "area_um2",
        "touches_outside_mask",
        "blue_minus_red",
        "eccentricity",
        "blue_band_candidate",
    ]
)
offset, t0, total = 0, time.time(), 0
for n, (cy0, cy1, cx0, cx1, y0, y1, x0, x1) in enumerate(wins, 1):
    tm = tmask[y0:y1, x0:x1]
    img = np.ascontiguousarray(mosaic[y0:y1, x0:x1])
    lab = segment(img, np.ones(tm.shape, bool), diameter=80, tile_norm_blocksize=200, model=model)
    ids = np.unique(lab[lab > 0])
    kept_n = 0
    if len(ids):
        cen = np.array(ndi.center_of_mass(lab > 0, lab, ids))
        gy, gx = cen[:, 0] + y0, cen[:, 1] + x0
        keep = (gy >= cy0) & (gy < cy1) & (gx >= cx0) & (gx < cx1)
        kept = ids[keep]
        if len(kept):
            sel = np.isin(lab, kept)
            lk = np.where(sel, lab, 0)
            outside = set(np.unique(lab[~tm]).tolist())
            blue = ndi.mean(img[..., 0].astype(np.float32), lk, kept)
            red = ndi.mean(img[..., 2].astype(np.float32), lk, kept)
            props = {p.label: p for p in regionprops(lk)}
            reg = out[y0:y1, x0:x1]
            put = sel & (reg == 0)
            reg[put] = lk[put] + offset
            for j, i in enumerate(kept):
                p = props[i]
                diff = float(blue[j] - red[j])
                w.writerow(
                    [
                        int(i) + offset,
                        round(float(gx[keep][j]), 1),
                        round(float(gy[keep][j]), 1),
                        int(p.area),
                        round(p.area * S * S, 1),
                        int(i in outside),
                        round(diff, 1),
                        round(float(p.eccentricity), 3),
                        int(diff > 25 and p.eccentricity > 0.75),
                    ]
                )
            kept_n = len(kept)
        offset += int(lab.max()) + 1
    total += kept_n
    f.flush()
    if n % 5 == 0:
        out.flush()
    el = time.time() - t0
    print(
        f"window {n}/{len(wins)}: kept {kept_n} | total {total} | {el / 60:.0f} min elapsed, ~{el / n * (len(wins) - n) / 60:.0f} min left",
        flush=True,
    )
out.flush()
f.close()
print("done. cells:", total)
