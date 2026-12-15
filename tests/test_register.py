import cv2
import numpy as np
import pytest

from wood_stitch.register import measure_pair, neighbor_pairs, solve_positions


def texture(shape, seed=0):
    noise = np.random.default_rng(seed).random(shape).astype(np.float32)
    blur = cv2.GaussianBlur(noise, (0, 0), 1.5)
    blur = (blur - blur.mean()) / blur.std() * 50 + 128
    return np.clip(blur, 0, 255).astype(np.uint8)


def test_measure_pair_recovers_known_shift():
    big = texture((310, 600))
    a, b = big[0:300, 0:400], big[10:310, 200:600]
    m = measure_pair(a, b, n_patches=25)
    assert m["score"] > 0.8
    assert (m["dx"], m["dy"]) == (-200, -10)


def test_flat_tiles_have_no_score():
    flat = np.full((300, 400), 200, np.uint8)
    assert np.isnan(measure_pair(flat, flat)["score"])


def make_pairs(true, scores=None):
    tiles = list(true)
    pairs = []
    for a, b, kind in neighbor_pairs(tiles):
        d = np.array(true[b]) - np.array(true[a])
        pairs.append(
            {
                "a": a,
                "b": b,
                "kind": kind,
                "dx": -d[0],
                "dy": -d[1],
                "score": (scores or {}).get((a, b), 0.95),
            }
        )
    return tiles, pairs


def grid_truth():
    rng = np.random.default_rng(1)
    return {
        (x, y): (x * 2000 + rng.normal(0, 40), -y * 1400 + rng.normal(0, 40))
        for x in range(1, 5)
        for y in range(1, 4)
    }


def test_solver_recovers_positions_and_flags_all_placed():
    true = grid_truth()
    tiles, pairs = make_pairs(true)
    out = solve_positions(tiles, pairs, anchor=(2, 2))
    ox, oy = true[(2, 2)]
    for t, (x, y) in out["pos"].items():
        assert x == pytest.approx(true[t][0] - ox, abs=0.5)
        assert y == pytest.approx(true[t][1] - oy, abs=0.5)
    assert max(out["residuals"]) < 0.5
    assert set(out["flags"].values()) == {"placed"}


def test_low_score_pairs_are_ignored_and_isolated_tile_is_unplaced():
    true = grid_truth()
    tiles, pairs = make_pairs(true)
    for p in pairs:
        if (4, 3) in (p["a"], p["b"]):
            p["score"] = 0.3
            p["dx"] += 900
    out = solve_positions(tiles, pairs, anchor=(2, 2))
    assert out["flags"][(4, 3)] == "unplaced"
    ox, oy = true[(2, 2)]
    assert out["pos"][(1, 1)][0] == pytest.approx(true[(1, 1)][0] - ox, abs=0.5)


def test_measure_pair_with_kind_uses_overlap_side():
    big = texture((310, 600))
    a, b = big[0:300, 0:400], big[10:310, 200:600]
    m = measure_pair(a, b, n_patches=25, kind="X")
    assert m["score"] > 0.9
    assert (m["dx"], m["dy"]) == (-200, -10)


def test_unrelated_tiles_never_get_a_confident_score():
    a, b = texture((300, 400), seed=1), texture((300, 400), seed=2)
    m = measure_pair(a, b, kind="X")
    assert m["score"] <= 0.5


def test_agreeing_patches_are_reported():
    big = texture((310, 600))
    a, b = big[0:300, 0:400], big[10:310, 200:600]
    m = measure_pair(a, b, kind="X")
    assert m["patches"] >= 2 and m["score"] > 0.9


def test_measure_sample_finds_vertical_neighbor():
    from wood_stitch.register import measure_sample

    big = texture((450, 400))
    tiles = {(1, 1): big[150:450], (1, 2): big[0:300]}
    pairs = measure_sample(tiles.get, list(tiles))
    assert len(pairs) == 1 and pairs[0]["kind"] == "Y"
    assert (pairs[0]["dx"], pairs[0]["dy"]) == (0, 150)


def test_solver_drops_a_confident_false_pair_and_reports_it():
    true = grid_truth()
    tiles, pairs = make_pairs(true)
    bad = next(p for p in pairs if p["a"] == (1, 1) and p["kind"] == "Y")
    bad["dx"] += 1500
    bad["score"] = 0.95
    out = solve_positions(tiles, pairs, anchor=(2, 2))
    assert [(d["a"], d["b"]) for d in out["dropped"]] == [(bad["a"], bad["b"])]
    ox, oy = true[(2, 2)]
    assert out["pos"][(1, 1)][0] == pytest.approx(true[(1, 1)][0] - ox, abs=0.5)
    assert max(out["residuals"]) < 0.5


def test_compose_reproduces_source_image():
    from wood_stitch.compose import compose

    rng = np.random.default_rng(3)
    big = rng.integers(0, 255, (260, 360, 3), dtype=np.uint8)
    h, w = 160, 200
    positions = {(1, 1): (0, 0), (2, 1): (150, 3), (1, 2): (4, 95), (2, 2): (160, 100)}
    tiles = {t: big[int(y) : int(y) + h, int(x) : int(x) + w] for t, (x, y) in positions.items()}
    canvas, (ox, oy) = compose(tiles.get, positions, (h, w))
    assert canvas.shape[:2] == (260, 360)
    covered = np.zeros(canvas.shape[:2], bool)
    for t, (x, y) in positions.items():
        covered[int(y) : int(y) + h, int(x) : int(x) + w] = True
    assert (canvas[covered] == big[covered]).all()
