import os
import subprocess
import cv2
import numpy as np
import pandas as pd
from wood_stitch.image_io import read_image

d = os.path.expanduser("~/loblolly-scratch/ref801_mosaic/")
df = pd.read_csv(d + "cells_full.csv")
med = df.area_um2.median()
df["large"] = df.area_um2 > 10 * med
print("cells:", len(df), "| duplicate labels:", int(df.label.duplicated().sum()))
print(
    "area um2 percentiles (1,25,50,75,99):",
    df.area_um2.quantile([0.01, 0.25, 0.5, 0.75, 0.99]).round(0).tolist(),
)
print(
    "touches outside mask:",
    int(df.touches_outside_mask.sum()),
    f"({100 * df.touches_outside_mask.mean():.1f}%)",
)
print(
    "blue-band candidates:",
    int(df.blue_band_candidate.sum()),
    f"({100 * df.blue_band_candidate.mean():.1f}%)",
)
print("over 10x median area:", int(df.large.sum()), "| median um2:", round(med))
near = (df.cx_px % 1600 < 100) | (df.cx_px % 1600 > 1500) | (df.cy_px % 1600 < 100) | (df.cy_px % 1600 > 1500)
print(f"share of cells within 100 px of a window border: {100 * near.mean():.1f}% (expected about 23%)")
mosaic = read_image(d + "mosaic.ome.tif")[0]
over = np.ascontiguousarray(mosaic[::8, ::8])
for r in df.itertuples():
    col = (0, 255, 255) if r.large else ((0, 0, 255) if r.blue_band_candidate else (0, 200, 0))
    cv2.circle(over, (int(r.cx_px / 8), int(r.cy_px / 8)), 2, col, -1)
p = d + "full_overview.png"
cv2.imwrite(p, over)
print("saved", p)
subprocess.run(["open", p])
