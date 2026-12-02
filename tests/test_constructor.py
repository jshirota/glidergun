import inspect

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from glidergun import grid
from glidergun.stack import from_tile_service, stack
from glidergun.types import Extent
from tests.utils import extents_equal


def test_max_tiles_defaults_to_100():
    assert inspect.signature(grid).parameters["max_tiles"].default == 100
    assert inspect.signature(stack).parameters["max_tiles"].default == 100
    assert inspect.signature(from_tile_service).parameters["max_tiles"].default == 100


def test_file():
    g = grid("./data/n55_e008_1arc_v3.bil")
    assert g
    assert g.crs.is_geographic or g.crs.is_projected


def test_dataset():
    with rasterio.open("./data/n55_e008_1arc_v3.bil") as dataset:
        g = grid(dataset)
        assert g
        assert g.crs.is_geographic or g.crs.is_projected


def test_ndarray():
    g = grid("./data/n55_e008_1arc_v3.bil").project(3857)
    g2 = grid(g.data, g.extent)
    assert g2.extent == g.extent
    assert g.crs.is_geographic or g.crs.is_projected
    assert g2.crs == g.crs
    assert g2.data.shape == g.data.shape


def test_ndarray_no_extent():
    g = grid(np.array([[1, 2], [3, 4]]))
    assert g.crs.is_geographic or g.crs.is_projected
    assert g.crs == 4326


@pytest.mark.parametrize(
    ("extent", "crs"),
    [
        ((0, 0), 3857),
        ((0, 0, 1000), "EPSG:3857"),
    ],
)
def test_ndarray_rejects_crs_conflicting_with_point_extent(extent, crs):
    with pytest.raises(ValueError, match="conflicts with extent CRS"):
        grid(np.ones((2, 2)), extent, crs=crs)


@pytest.mark.parametrize("extent", [(1000, 2000, 1200, 2200), [1000, 2000, 1200, 2200]])
def test_ndarray_four_coordinate_extent_uses_requested_crs(extent):
    g = grid(np.ones((2, 2)), extent, crs=3857)
    assert g.crs == 3857
    assert tuple(g.extent) == tuple(extent)


def test_projected_raster_four_coordinate_extent(tmp_path):
    data = np.arange(10000, dtype=np.uint16).reshape(100, 100)
    bounds = (-1995000, 461000, -1955000, 485000)
    with rasterio.io.MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            width=100,
            height=100,
            count=1,
            dtype=data.dtype,
            crs="EPSG:3979",
            transform=Affine(1000, 0, -2000000, 0, -1000, 500000),
        ) as dataset:
            dataset.write(data, 1)
        memory.seek(0)
        raster_bytes = memory.read()
        path = tmp_path / "projected.tif"
        path.write_bytes(raster_bytes)
        with memory.open() as dataset:
            for source in (dataset, memory, raster_bytes, str(path)):
                g = grid(source, bounds)
                s = stack(source, list(bounds))

                assert g.crs == 3979
                assert tuple(g.extent) == bounds
                np.testing.assert_array_equal(g.data, data[15:39, 5:45])
                assert tuple(s.extent) == bounds
                np.testing.assert_array_equal(s.grids[0].data, g.data)


def test_constant_with_four_coordinate_extent():
    g = grid(1, (0, 0, 2, 2), cell_size=1)
    assert g.crs == 4326
    assert tuple(g.extent) == (0, 0, 2, 2)


@pytest.mark.parametrize(
    ("extent", "crs"),
    [((0, 0, 1, 1), "EPSG:4326"), (Extent(0, 0, 100, 100, 3857), 3857)],
)
def test_ndarray_accepts_matching_extent_crs(extent, crs):
    g = grid(np.ones((2, 2)), extent, crs=crs)
    assert g.crs == rasterio.crs.CRS.from_user_input(crs)


def test_ndarray_accepts_crs_without_extent():
    g = grid(np.ones((2, 2)), crs=3857)
    assert g.crs == 3857


def test_ndarray_rejects_crs_conflicting_with_explicit_extent():
    extent = Extent(0, 0, 1, 1, 3857)
    with pytest.raises(ValueError, match="conflicts with extent CRS"):
        grid(np.ones((2, 2)), extent, crs=4326)


def test_ndarray_affine_extent():
    data = np.array([[1, 2], [3, 4]])
    transform = Affine(10, 0, 500, 0, -10, 1000)

    g = grid(data, transform, crs=3857)

    assert g.transform == transform
    assert g.crs == 3857
    np.testing.assert_array_equal(g.data, data)


def test_affine_extent_requires_ndarray():
    with pytest.raises(TypeError, match="data must be an ndarray"):
        grid(1, Affine.identity())


def test_box():
    g = grid((40, 30))
    assert extents_equal(g.extent, (0.0, 0.0, 0.04, 0.03))
    assert g.crs.is_geographic or g.crs.is_projected
    assert g.crs == 4326
    assert g.width == 40
    assert g.height == 30


def test_constant_int():
    g = grid(123, Extent(-120, 30, -119, 31, 4326), cell_size=0.1)
    assert extents_equal(g.extent, (-120, 30, -119, 31))
    assert g.crs.is_geographic or g.crs.is_projected
    assert g.crs == 4326
    assert g.cell_size == (0.1, 0.1)
    assert pytest.approx(g.min, 0.001) == 123
    assert pytest.approx(g.max, 0.001) == 123
    assert pytest.approx(g.mean, 0.001) == 123


def test_constant_float():
    g = grid(123.456, Extent(-120, 30, -119, 31, 4326), cell_size=0.1)
    assert extents_equal(g.extent, (-120, 30, -119, 31))
    assert g.crs.is_geographic or g.crs.is_projected
    assert g.crs == 4326
    assert g.cell_size == (0.1, 0.1)
    assert pytest.approx(g.min, 0.001) == 123.456
    assert pytest.approx(g.max, 0.001) == 123.456
    assert pytest.approx(g.mean, 0.001) == 123.456


def test_constant_grid_preserves_requested_origin():
    g = grid(123, Extent(1, 2, 10, 12, 4326), cell_size=2)

    assert g.extent.xmin == 1
    assert g.extent.ymax == 12
    assert g.width == 5
    assert g.height == 5


def test_bing_grid():
    g = grid("microsoft")
    assert g.crs.is_geographic or g.crs.is_projected
    assert g.crs == 3857


def test_bing_stack():
    s = stack("microsoft")
    assert s.crs.is_geographic or s.crs.is_projected
    assert s.crs == 3857
