import numpy as np

from gempy.core.data.grid_modules.regular_grid import RegularGrid


def _rotated():
    return RegularGrid.from_corners_box(
        pivot=(0, 0), point_x_axis=(0, 2), distance_point3=2,
        zmin=0, zmax=2, resolution=np.array([2, 2, 2]), plot=False,
    )


def test_set_regular_grid_applies_new_transform():
    rotated = _rotated()
    grid = RegularGrid(rotated.extent, rotated.resolution)
    assert not np.allclose(grid.values, rotated.values)

    grid.set_regular_grid(rotated.extent, rotated.resolution, rotated.transform)

    np.testing.assert_allclose(grid.values, rotated.values)


def test_set_regular_grid_removes_transform():
    rotated = _rotated()
    plain = RegularGrid(rotated.extent, rotated.resolution)

    rotated.set_regular_grid(rotated.extent, rotated.resolution)

    np.testing.assert_allclose(rotated.values, plain.values)
