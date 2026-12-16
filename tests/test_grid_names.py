from wood_stitch.stitch import parse_grid


def test_grid_position_with_and_without_underscore():
    tiles = parse_grid(["Sample_X2_Y3_001.tif", "_PTREF801OLDX1_Y10_001.tif"])
    assert set(tiles) == {(2, 3), (1, 10)}
