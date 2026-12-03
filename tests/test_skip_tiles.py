from pathlib import Path

import pytest

from wood_stitch.pipeline import apply_skip_tiles, validate_config

TILES = [Path("a/tile_X1_Y1_001.tif"), Path("a/tile_X1_Y2_001.tif"), Path("a/tile_X1_Y2_002.tif")]


def make_cfg(skip):
    return {"r2": {"bucket_name": "b"}, "pipeline": {"skip_tiles": skip}}


def test_valid_skip_tiles_accepted():
    cfg = validate_config(make_cfg({"Marsh_112_RECENT": ["tile_X1_Y2_001.tif"]}))
    assert cfg["pipeline"]["skip_tiles"] == {"Marsh_112_RECENT": ["tile_X1_Y2_001.tif"]}


@pytest.mark.parametrize("bad", [["x.tif"], {"Marsh_112_RECENT": "x.tif"}, {"Marsh_112_RECENT": [1]}])
def test_malformed_skip_tiles_rejected(bad):
    with pytest.raises(ValueError):
        validate_config(make_cfg(bad))


def test_apply_skip_tiles_drops_named_tile_and_rejects_unknown():
    kept = apply_skip_tiles(TILES, ["tile_X1_Y2_001.tif"], "S")
    assert [p.name for p in kept] == ["tile_X1_Y1_001.tif", "tile_X1_Y2_002.tif"]
    assert apply_skip_tiles(TILES, [], "S") == TILES
    with pytest.raises(ValueError):
        apply_skip_tiles(TILES, ["typo.tif"], "S")
