"""Translation-only tile registration from measured pairwise shifts.

Convention: a pair (a, b) with shift (dx, dy) means a patch at (px, py) in tile a
is found at (px + dx, py + dy) in tile b, so pos[b] = pos[a] - (dx, dy).
"""

import cv2
import numpy as np

# Patch origins as fractions of the tile, and patch size as a fraction of the tile.
FRAC_Y = (0.03, 0.23, 0.42, 0.62, 0.78)
FRAC_X = (0.07, 0.27, 0.47, 0.66, 0.78)
PATCH_FRAC_Y, PATCH_FRAC_X = 0.195, 0.196
# Patches must lie in the part of tile a that overlaps its neighbor (overlap is 40-60%).
REGIONS = {
    "X": ((0.1, 0.25, 0.4, 0.55, 0.7), (0.62, 0.68, 0.74, 0.80)),
    "Y": ((0.03, 0.08, 0.14, 0.2, 0.26, 0.32, 0.38), FRAC_X),
    None: (FRAC_Y, FRAC_X),
}


def measure_pair(a, b, min_std=20.0, n_patches=6, kind=None, agree_px=5):
    """Best shift of grayscale tile a inside tile b, supported by at least two textured patches.

    Flat patches (std < min_std) are skipped because correlation on them is degenerate.
    A shift is accepted only if two or more patches give it within agree_px; its score is the
    lowest score among those patches. If no two patches agree, the score is capped at 0.5 so
    callers using a 0.8 threshold ignore it. Returns dict(score, dx, dy, patches); score is NaN
    when no patch had enough texture.
    """
    height, width = a.shape
    ph, pw = int(PATCH_FRAC_Y * height), int(PATCH_FRAC_X * width)
    candidates = []
    fys, fxs = REGIONS[kind]
    for fy in fys:
        for fx in fxs:
            py, px = int(fy * height), int(fx * width)
            if py + ph <= height and px + pw <= width:
                candidates.append((float(a[py : py + ph, px : px + pw].std()), px, py))
    candidates.sort(reverse=True)
    found = []
    for std, px, py in candidates[:n_patches]:
        if std < min_std:
            break
        if ph > b.shape[0] or pw > b.shape[1]:
            continue
        result = cv2.matchTemplate(b, a[py : py + ph, px : px + pw], cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(result)
        found.append((float(score), int(loc[0] - px), int(loc[1] - py)))
    if not found:
        return {"score": float("nan"), "dx": 0, "dy": 0, "patches": 0}
    best = None
    for seed in found:
        near = [f for f in found if abs(f[1] - seed[1]) <= agree_px and abs(f[2] - seed[2]) <= agree_px]
        anchor = max(near)
        group = [f for f in found if abs(f[1] - anchor[1]) <= agree_px and abs(f[2] - anchor[2]) <= agree_px]
        key = (len(group), anchor[0])
        if best is None or key > best[0]:
            best = (key, group, anchor)
    (count, _), group, anchor = best
    if count >= 2:
        top_two = sorted((f[0] for f in group), reverse=True)[1]
        return {"score": top_two, "dx": anchor[1], "dy": anchor[2], "patches": count}
    top = max(found)
    return {"score": min(top[0], 0.5), "dx": top[1], "dy": top[2], "patches": 1}


def neighbor_pairs(tiles):
    """All (a, b, kind) with b one step right ('X') or one step up ('Y') of a."""
    present = set(tiles)
    out = []
    for x, y in sorted(present, key=lambda t: (t[1], t[0])):
        if (x + 1, y) in present:
            out.append(((x, y), (x + 1, y), "X"))
        if (x, y + 1) in present:
            out.append(((x, y), (x, y + 1), "Y"))
    return out


def measure_sample(load, tiles, **kwargs):
    """Measure every neighbor pair. load((x, y)) returns a grayscale array or None.

    A Y pair that does not reach 0.8 with the overlap-side patches is retried with the
    whole-tile patch grid, and the better result is kept.
    """
    pairs = []
    for a, b, kind in neighbor_pairs(tiles):
        img_a, img_b = load(a), load(b)
        if img_a is None or img_b is None:
            continue
        m = measure_pair(img_a, img_b, kind=kind, **kwargs)
        if kind in ("X", "Y"):
            alt = measure_pair(img_a, img_b, kind=None, **kwargs)
            if not np.isnan(alt["score"]) and (np.isnan(m["score"]) or alt["score"] > m["score"]):
                m = alt
        pairs.append({"a": a, "b": b, "kind": kind, **m})
    return pairs


def _solve_once(tiles, pairs, anchor, min_score=0.8, prior_weight=1e-4):
    """Weighted least squares over pair shifts, with a very weak grid prior.

    The prior only decides tiles that no measurement reaches. Pairs below min_score are ignored
    (not dropped silently: the caller still holds them). Returns dict with pos, residuals, flags.
    """
    tiles = sorted(tiles)
    idx = {t: i for i, t in enumerate(tiles)}
    used = [p for p in pairs if p["score"] >= min_score and p["a"] in idx and p["b"] in idx]
    steps = {}
    for kind in ("X", "Y"):
        shifts = [(-p["dx"], -p["dy"]) for p in used if p["kind"] == kind]
        steps[kind] = np.median(shifts, axis=0) if shifts else np.zeros(2)
    n = len(tiles)
    rows, rhs, weights = [], [], []
    for p in used:
        row = np.zeros(n)
        row[idx[p["b"]]], row[idx[p["a"]]] = 1, -1
        rows.append(row)
        rhs.append((-p["dx"], -p["dy"]))
        weights.append(p["score"])
    for t in tiles:
        row = np.zeros(n)
        row[idx[t]] = 1
        rows.append(row)
        rhs.append((t[0] - anchor[0]) * steps["X"] + (t[1] - anchor[1]) * steps["Y"])
        weights.append(prior_weight)
    row = np.zeros(n)
    row[idx[anchor]] = 1
    rows.append(row)
    rhs.append((0.0, 0.0))
    weights.append(1e6)
    w = np.array(weights)[:, None]
    sol = np.linalg.lstsq(np.array(rows) * w, np.array(rhs, dtype=float) * w, rcond=None)[0]

    residuals = [float(np.hypot(*(sol[idx[p["b"]]] - sol[idx[p["a"]]] + (p["dx"], p["dy"])))) for p in used]
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    links = np.zeros(n, int)
    for p in used:
        i, j = idx[p["a"]], idx[p["b"]]
        parent[find(i)] = find(j)
        links[i] += 1
        links[j] += 1
    root = find(idx[anchor])
    flags = {}
    for t in tiles:
        i = idx[t]
        if find(i) != root or (links[i] == 0 and t != anchor):
            flags[t] = "unplaced"
        elif links[i] == 1:
            flags[t] = "single_link"
        else:
            flags[t] = "placed"
    return {
        "pos": {t: (float(sol[idx[t], 0]), float(sol[idx[t], 1])) for t in tiles},
        "residuals": residuals,
        "used": used,
        "flags": flags,
    }


def solve_positions(tiles, pairs, anchor, min_score=0.8, prior_weight=1e-4, max_residual=60.0, max_drops=30):
    """Robust solve: repeatedly drop the single worst pair while its residual exceeds max_residual.

    Only pairs scoring >= min_score enter. Dropped pairs are returned in result["dropped"], so
    nothing disappears silently.
    """
    live = [p for p in pairs if p["score"] >= min_score]
    dropped = []
    while True:
        out = _solve_once(tiles, live, anchor, min_score, prior_weight)
        if not out["residuals"] or max(out["residuals"]) <= max_residual or len(dropped) >= max_drops:
            break
        worst = out["used"][int(np.argmax(out["residuals"]))]
        dropped.append({**worst, "residual": float(max(out["residuals"]))})
        live = [p for p in live if p is not worst]
    out["dropped"] = dropped
    return out
