import logging
from datetime import datetime, timezone
from typing import Generic, Literal, NoReturn, TypeVar, cast, overload

import requests
from pystac.item import Item as PystacItem
from rasterio.crs import CRS
from rasterio.warp import Resampling
from shapely.geometry import shape

from glidergun.grid import Grid, standardize
from glidergun.literals import ResamplingMethod
from glidergun.mosaic import mosaic
from glidergun.stack import Stack, stack
from glidergun.types import BBox, Extent

logger = logging.getLogger(__name__)

planetary_computer_url = "https://planetarycomputer.microsoft.com/api/stac/v1"

DateRange = (
    str | tuple[str | None, str | None] | tuple[datetime | None, datetime | None]
)


class ItemBase(PystacItem):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.url: str = None  # type: ignore
        self.extent: Extent = None  # type: ignore
        self.crs: CRS = None  # type: ignore
        self.fully_contains_search_extent: bool = None  # type: ignore

    def get_url(self, asset: str) -> str:
        if asset not in self.assets:
            raise ValueError(
                f"Asset '{asset}' not found in item assets: {list(self.assets.keys())}"
            )
        url = self.assets[asset].href
        if self.url == planetary_computer_url:
            import planetary_computer as pc

            return pc.sign(url)
        return url

    def get(
        self,
        asset: str | list[str],
        *,
        clip_to_search_extent: bool = True,
        resample_by: float | None = None,
        resampling: ResamplingMethod | Resampling = "nearest",
    ) -> Grid | Stack:
        if isinstance(asset, list):
            return stack(
                standardize(
                    *(
                        cast(
                            Grid,
                            self.get(
                                a,
                                clip_to_search_extent=clip_to_search_extent,
                                resample_by=resample_by,
                                resampling=resampling,
                            ),
                        )
                        for a in asset
                    )
                )
            )
        s = stack(
            self.get_url(asset),
            self.extent if clip_to_search_extent else None,
            resample_by=resample_by,
            resampling=resampling,
        )
        if len(s.grids) == 1:
            return s.first
        return s


TGrid = TypeVar("TGrid", bound=str)
TStack = TypeVar("TStack", bound=str)


class Item(ItemBase, Generic[TGrid, TStack]):
    @overload
    def get(
        self,
        asset: TGrid,
        *,
        clip_to_search_extent: bool = True,
        resample_by: float | None = None,
        resampling: ResamplingMethod | Resampling = "nearest",
    ) -> Grid: ...

    @overload
    def get(
        self,
        asset: TStack,
        *,
        clip_to_search_extent: bool = True,
        resample_by: float | None = None,
        resampling: ResamplingMethod | Resampling = "nearest",
    ) -> Stack: ...

    @overload
    def get(
        self,
        asset: list[TGrid],
        *,
        clip_to_search_extent: bool = True,
        resample_by: float | None = None,
        resampling: ResamplingMethod | Resampling = "nearest",
    ) -> Stack: ...

    def get(
        self,
        asset,
        *,
        clip_to_search_extent: bool = True,
        resample_by: float | None = None,
        resampling: ResamplingMethod | Resampling = "nearest",
    ):
        return super().get(
            asset,
            clip_to_search_extent=clip_to_search_extent,
            resample_by=resample_by,
            resampling=resampling,
        )


@overload
def search(
    collection: Literal["aster", "aster-l1t"],
    extent: BBox | Literal["#"],
    query: dict | None = None,
    *,
    datetime: DateRange | None = None,
    limit: int = 10,
    max_cloud_cover_percent: float | None = None,
) -> list[
    Item[
        NoReturn,
        Literal["TIR", "SWIR", "VNIR"],
    ]
]: ...


@overload
def search(
    collection: Literal["landsat", "landsat-c2-l2"],
    extent: BBox | Literal["#"],
    query: dict | None = None,
    *,
    datetime: DateRange | None = None,
    limit: int = 10,
    max_cloud_cover_percent: float | None = None,
) -> list[
    Item[
        Literal[
            "qa",
            "red",
            "blue",
            "drad",
            "emis",
            "emsd",
            "trad",
            "urad",
            "atran",
            "cdist",
            "green",
            "nir08",
            "lwir11",
            "swir16",
            "swir22",
            "coastal",
            "qa_pixel",
            "qa_radsat",
            "qa_aerosol",
        ],
        NoReturn,
    ]
]: ...


@overload
def search(
    collection: Literal["sentinel", "sentinel-2-l2a"],
    extent: BBox | Literal["#"],
    query: dict | None = None,
    *,
    datetime: DateRange | None = None,
    limit: int = 10,
    max_cloud_cover_percent: float | None = None,
) -> list[
    Item[
        Literal[
            "AOT",
            "B01",
            "B02",
            "B03",
            "B04",
            "B05",
            "B06",
            "B07",
            "B08",
            "B09",
            "B11",
            "B12",
            "B8A",
            "SCL",
            "WVP",
        ],
        Literal["visual"],
    ]
]: ...


@overload
def search(
    collection: str,
    extent: BBox | Literal["#"],
    query: dict | None = None,
    *,
    url: str = planetary_computer_url,
    datetime: DateRange | None = None,
    limit: int = 10,
) -> list[ItemBase]: ...


def search(
    collection: str,
    extent: BBox | Literal["#"],
    query: dict | None = None,
    *,
    url: str = planetary_computer_url,
    datetime: DateRange | None = None,
    limit: int = 10,
    fully_contains_search_extent: bool = True,
    max_cloud_cover_percent: float | None = None,
):
    collection_aliases = {
        "aster": "aster-l1t",
        "landsat": "landsat-c2-l2",
        "sentinel": "sentinel-2-l2a",
    }
    collection = collection_aliases.get(collection, collection)

    if extent == "#":
        try:
            extent = Extent.from_active_map()
        except RuntimeError as ex:
            raise ValueError(
                "The symbol '#' is only suppoted within ArcGIS Pro or QGIS.  Please provide an explicit extent."
            ) from ex

    from_crs = CRS.from_epsg(4326)
    search_extent = (
        extent.project(from_crs)
        if isinstance(extent, Extent)
        else Extent(*extent, crs=from_crs)
    )
    search_polygon = search_extent.to_polygon()

    json = {
        "bbox": list(search_extent),
        "limit": limit,
        "collections": [collection],
    }

    if max_cloud_cover_percent is not None:
        json["query"] = {"eo:cloud_cover": {"lt": max_cloud_cover_percent}} | (
            query or {}
        )
    elif query:
        json["query"] = query

    if isinstance(datetime, tuple):
        datetime = "/".join(map(to_iso_string, datetime))

    if datetime and len(datetime) > 10:
        json["datetime"] = datetime

    for _ in range(4):
        response = requests.post(f"{url}/search", json=json)
        if response.status_code != 504:
            break
        logger.warning(
            f"Search request failed with status code {response.status_code}.  Retrying..."
        )

    response.raise_for_status()  # type: ignore

    features = []

    for feature in response.json()["features"]:  # type: ignore
        geometry = shape(feature["geometry"])
        fully_contains_search_extent = search_polygon.within(geometry)
        if fully_contains_search_extent:
            data_extent = search_extent
        else:
            data_extent = Extent(
                *search_polygon.intersection(geometry).bounds, from_crs
            )
        properties = feature["properties"]
        if properties.get("proj:code"):
            to_crs = CRS.from_string(properties["proj:code"])
        else:
            to_crs = CRS.from_epsg(properties["proj:epsg"])
        item = ItemBase.from_dict(feature)
        item.url = url
        item.extent = data_extent.project(to_crs)
        item.crs = to_crs
        item.fully_contains_search_extent = fully_contains_search_extent
        features.append(item)

    return features


def to_iso_string(t: str | datetime | None) -> str:
    if isinstance(t, str):
        return t
    if t is None:
        return ""
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def search_mosaic(
    url: str,
    collection: str,
    asset: str,
    extent: BBox,
    limit: int,
    resample_by: float | None,
    resampling: Resampling | ResamplingMethod,
) -> Grid:
    items = search(collection, extent, url=url, limit=limit)
    if not items:
        raise ValueError(f"No items found for the given extent: {extent}")
    m = mosaic(*[i.get_url(asset) for i in items])
    g = m.clip(extent, resample_by=resample_by, resampling=resampling)
    if not g:
        raise ValueError(f"Mosaic resulted in no data for the given extent: {extent}")
    return g
