import numpy as np
import pytest
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

from glidergun import Extent, grid, stack
from glidergun.utils import get_crs_name
from tests.utils import extents_equal


def test_create_stack_1():
    g = grid((40, 30), (0, 0, 4, 3))
    s = stack([g, g, g])
    assert s.crs == 4326


def test_create_stack_2():
    g = grid((40, 30), (0, 0, 4, 3))
    s = stack([g, g, g])
    assert s.grids[0].extent == s.extent
    assert s.grids[1].extent == s.extent
    assert s.grids[2].extent == s.extent


def test_stack_crs():
    g1 = grid((40, 30), (0, 0, 4, 3))
    g2 = grid((40, 30), (0, 0, 4, 3))

    s = stack([g1, g2])
    assert s.crs == 4326
    assert len(s.grids) == 2


def test_stack_empty():
    s = stack([])
    assert len(s.grids) == 0


def test_stack_single_grid():
    g = grid((40, 30), (0, 0, 4, 3))
    s = stack([g])
    assert len(s.grids) == 1


@pytest.mark.parametrize(
    ("point", "altitude"),
    [((-80, 43), 10000), ((-80, 43, 4000), 4000)],
)
def test_stack_projected_grid_with_geographic_point(point, altitude):
    g = grid(
        np.arange(10000).reshape(100, 100),
        Extent(-9000000, 5300000, -8800000, 5400000, 3857),
    )
    expected_extent = Extent.from_xy_altitude(-80, 43, altitude).project(g.crs)
    expected = g.clip(expected_extent)

    result = stack([g, g], point)

    assert result.crs == g.crs
    for band in result.grids:
        assert band.extent == expected.extent
        np.testing.assert_array_equal(band.data, expected.data)


def test_stack_projected_point_crop_covers_transformed_bounds():
    point = (-80, 43, 10000)
    g = grid(
        np.ones((400, 400)),
        Extent(1200000, -560000, 1280000, -480000, 3979),
    )
    geographic_extent = Extent.from_xy_altitude(*point)
    expected_bounds = transform_bounds("EPSG:4326", g.crs, *geographic_extent)

    result = stack([g], point)

    assert tuple(result.extent) == pytest.approx(expected_bounds, abs=2 * g.cell_size.x)


def test_stack_projected_grid_with_geographic_extent():
    g = grid(
        np.arange(10000).reshape(100, 100),
        Extent(-9000000, 5300000, -8800000, 5400000, 3857),
    )
    extent = (-80.03, 42.97, -79.97, 43.03)

    result = stack([g], Extent(*extent))
    expected = g.clip(Extent(*extent).project(g.crs))

    assert result.extent == expected.extent
    np.testing.assert_array_equal(result.grids[0].data, expected.data)


def test_stack_projected_grid_with_projected_tuple_extent():
    g = grid(
        np.arange(100).reshape(10, 10),
        Extent(1000, 2000, 2000, 3000, 3857),
    )
    bounds = (1200, 2200, 1800, 2800)

    result = stack([g], bounds)

    assert result.crs == 3857
    assert tuple(result.extent) == bounds
    np.testing.assert_array_equal(result.grids[0].data, g.data[2:8, 2:8])


@pytest.fixture
def sample_grids():
    data = np.random.rand(10, 10)
    extent = Extent(0, 0, 10, 10, crs=4326)
    grid1 = grid(data, extent)
    grid2 = grid(data * 2, extent)
    return grid1, grid2


def test_stack_creation(sample_grids):
    grid1, grid2 = sample_grids
    s = stack([grid1, grid2])
    assert len(s.grids) == 2
    assert s.grids[0] == grid1
    assert s.grids[1] == grid2


def test_stack_repr(sample_grids):
    grid1, grid2 = sample_grids
    s = stack([grid1, grid2])
    assert (
        repr(s)
        == f"image: 10x10 float32 | crs: {grid1.crs} {get_crs_name(grid1.crs)} | count: 2 | rgb: (1, 2, 3) | cell: (1.0, 1.0) | extent: (0.0, 0.0, 10.0, 10.0)"
    )


def test_stack_addition(sample_grids):
    grid1, grid2 = sample_grids
    s = stack([grid1, grid2])
    result = s + 1
    assert np.all(result.grids[0].data == grid1.data + 1)
    assert np.all(result.grids[1].data == grid2.data + 1)


def test_stack_addition_rejects_mismatched_band_counts(sample_grids):
    grid1, grid2 = sample_grids
    two_bands = stack([grid1, grid2])
    one_band = stack([grid1])

    with pytest.raises(ValueError, match="Number of bands must match"):
        two_bands + one_band


def test_stack_subtraction(sample_grids):
    grid1, grid2 = sample_grids
    s = stack([grid1, grid2])
    result = s - 1
    assert np.all(result.grids[0].data == grid1.data - 1)
    assert np.all(result.grids[1].data == grid2.data - 1)


def test_stack_multiplication(sample_grids):
    grid1, grid2 = sample_grids
    s = stack([grid1, grid2])
    result = s * 2
    assert np.all(result.grids[0].data == grid1.data * 2)
    assert np.all(result.grids[1].data == grid2.data * 2)


def test_stack_division(sample_grids):
    grid1, grid2 = sample_grids
    s = stack([grid1, grid2])
    result = s / 2
    assert np.all(result.grids[0].data == grid1.data / 2)
    assert np.all(result.grids[1].data == grid2.data / 2)


def test_stack_resample(sample_grids):
    grid1, grid2 = sample_grids
    s = stack([grid1, grid2])
    result = s.resample(5)
    assert result.grids[0].cell_size == (5, 5)


def test_stack_clip(sample_grids):
    grid1, grid2 = sample_grids
    s = stack([grid1, grid2])
    result = s.clip((2, 2, 8, 8))
    assert extents_equal(result.grids[0].extent, Extent(2, 2, 8, 8, CRS.from_epsg(3857)))
    assert extents_equal(result.grids[1].extent, Extent(2, 2, 8, 8, CRS.from_epsg(3857)))


def test_stack_save(sample_grids, tmp_path):
    grid1, grid2 = sample_grids
    s = stack([grid1, grid2])
    file_path = tmp_path / "test.tif"
    s.save(str(file_path))
    assert file_path.exists()


def test_stack_upscale_requires_rgb(sample_grids):
    grid1, grid2 = sample_grids
    s = stack([grid1, grid2])

    with pytest.raises(ValueError, match="exactly 3 bands"):
        s.upscale()
