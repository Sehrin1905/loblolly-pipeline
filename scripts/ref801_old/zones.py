import os
import subprocess
import cv2
import numpy as np
import pandas as pd
from wood_stitch.classify import add_zones
from wood_stitch.image_io import read_image

S = 0.33819542379720452
d = os.path.expanduser("~/loblolly-scratch/ref801_mosaic/")
df = pd.read_csv(d + "cells_full_flagged.csv")
use = df[(df.blue_band_candidate == 0) & (df.fragment_candidate == 0) & (df.large_object == 0)].copy()
use["centroid_x_um"] = use.cx_px * S
use["centroid_y_um"] = use.cy_px * S
use["cell_type"] = "tracheid"
z = add_zones(use)
df = df.merge(z[["label", "zone_score", "zone"]], on="label", how="left")
mosaic = read_image(d + "mosaic.ome.tif")[0]
small = np.ascontiguousarray(mosaic[::8, ::8])
sat = cv2.blur(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32), (11, 11))
df["sat_local"] = [
    sat[min(int(y / 8), sat.shape[0] - 1), min(int(x / 8), sat.shape[1] - 1)]
    for x, y in zip(df.cx_px, df.cy_px)
]
print("cells with a zone:", int(df.zone.notna().sum()), "of", len(df))
print(
    df.groupby("zone")
    .agg(
        cells=("label", "size"),
        median_area_um2=("area_um2", "median"),
        mean_zone_score=("zone_score", "mean"),
        tissue_saturation=("sat_local", "mean"),
    )
    .round(1)
    .to_string()
)
df.to_csv(d + "cells_full_zones.csv", index=False)
col = {"earlywood-like": (255, 255, 0), "transition": (0, 255, 255), "latewood-like": (255, 0, 255)}
over = cv2.addWeighted(small, 0.45, np.full_like(small, 255), 0.55, 0)
for r in df[df.zone.notna()].itertuples():
    cv2.circle(over, (int(r.cx_px / 8), int(r.cy_px / 8)), 3, col[r.zone], -1)
p = d + "zones_overview.png"
cv2.imwrite(p, over)
print("saved", p)
subprocess.run(["open", p])
