import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

from glidergun.grid import Grid
from glidergun.stack import Stack
from glidergun.types import Extent

T = TypeVar("T", bound=(Grid | Stack))

logger = logging.getLogger(__name__)


def process_tiles(
    self,
    func: Callable[[T], T],
    tile_size: int = 256,
    buffer: int = 0,
    max_workers: int = 1,
) -> T:
    """Returns a grid by applying a function to tiles and mosaicking results."""
    cell_x, cell_y = self.cell_size
    tiles = list(self.extent.tiles(cell_x * tile_size, cell_y * tile_size))

    if len(tiles) <= 4:
        return func(self)

    x = buffer * cell_x
    y = buffer * cell_y

    def f(tile: Extent):
        xmin, ymin, xmax, ymax = tile
        g = func(self.clip((xmin - x, ymin - y, xmax + x, ymax + y)))
        if buffer == 0:
            return g
        return g.clip((xmin, ymin, xmax, ymax))

    result: T | None = None

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers or 1) as executor:
            for r in executor.map(f, tiles):
                result = result.mosaic(r) if result else r
    else:
        for i, tile in enumerate(tiles):
            logger.info(f"Processing tile {i + 1} of {len(tiles)}...")
            result = result.mosaic(f(tile)) if result else f(tile)

    if not result:
        raise ValueError("Resulting mosaic is empty or invalid.")
    return result
