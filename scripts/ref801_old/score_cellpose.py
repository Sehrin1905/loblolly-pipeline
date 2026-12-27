import os
import subprocess
import cv2
import numpy as np
from skimage.segmentation import find_boundaries
from wood_stitch.segment import create_model, segment

S = 0.33819542379720452
CELLS = [  # (span_x0, span_x1, y, measured lumen um) in crop pixels, from your transects
    (158, 208, 743, 17.0),
    (240, 298, 736, 19.5),
    (349, 376, 736, 9.4),
    (421, 472, 732, 17.1),
    (520, 556, 731, 12.4),
    (593, 649, 728, 18.8),
    (686, 741, 728, 18.5),
    (789, 846, 728, 19.4),
    (891, 931, 728, 13.3),
    (978, 1099, 722, 41.0),
    (1121, 1227, 723, 35.8),
    (1252, 1383, 719, 44.2),
]
p = os.path.expanduser("~/Desktop/lumen_training/REF801_OLD_train_latewood_x6328_y2576.png")
img = cv2.imread(p)
model, _ = create_model({"device": "mps", "model": "cpsam_v2"})
lab = segment(img, np.ones(img.shape[:2], bool), diameter=80, tile_norm_blocksize=200, model=model)
print("cells found in crop:", len(np.unique(lab[lab > 0])))
print("cell | measured | cellpose chord | ratio | area-diam | note")
for i, (x0, x1, y, um) in enumerate(CELLS, 1):
    mx = (x0 + x1) // 2
    lbl = 0
    for dy in range(-8, 9, 2):
        if lab[y + dy, mx] > 0:
            lbl = lab[y + dy, mx]
            break
    if not lbl:
        print(f"{i:4d} | {um:8.1f} | no outline")
        continue
    row = np.where(lab[y] == lbl)[0]
    chord = (row.max() - row.min() + 1) * S if len(row) else 0
    area = (lab == lbl).sum() * S * S
    print(f"{i:4d} | {um:8.1f} | {chord:14.1f} | {chord / um:5.2f} | {2 * np.sqrt(area / np.pi):9.1f} |")
over = img.copy()
over[find_boundaries(lab, mode="thick")] = (0, 255, 0)
for x0, x1, y, um in CELLS:
    cv2.line(over, (x0, y), (x1, y), (0, 255, 255), 3)
out = os.path.expanduser("~/loblolly-scratch/score_cellpose.png")
cv2.imwrite(out, over[480:1000, 80:1400])
subprocess.run(["open", out])
