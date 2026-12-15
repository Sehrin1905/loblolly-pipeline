from pathlib import Path

import pytest

from wood_stitch.pipeline import validate_config
from wood_stitch.stitch import parse_grid, parse_tile_names


def test_parse_grid_maps_positions():
    tiles = parse_grid([Path("PT 1_X2_Y3_001.tif"), Path("PT 1_X10_Y1_002.tif")])
    assert set(tiles) == {(2, 3), (10, 1)}


def test_parse_grid_rejects_duplicates_and_bad_names():
    with pytest.raises(ValueError, match="skip_tiles"):
        parse_grid([Path("a_X1_Y1_001.tif"), Path("a_X1_Y1_002.tif")])
    with pytest.raises(ValueError):
        parse_grid([Path("no_position.tif")])


def test_parse_tile_names():
    assert parse_tile_names(["X18_Y1", "X2_Y10"]) == {(18, 1), (2, 10)}
    with pytest.raises(ValueError):
        parse_tile_names(["18,1"])


def cfg(**pipeline):
    return {"r2": {"bucket_name": "b"}, "pipeline": pipeline}


def test_config_accepts_registered_settings():
    out = validate_config(cfg(stitch_method="registered", grid_prior_tiles={"Marsh_112_RECENT": ["X18_Y1"]}))
    assert out["pipeline"]["stitch_method"] == "registered"


@pytest.mark.parametrize("bad", [{"stitch_method": "magic"}, {"grid_prior_tiles": {"S": "X1_Y1"}}])
def test_config_rejects_bad_settings(bad):
    with pytest.raises(ValueError):
        validate_config(cfg(**bad))
