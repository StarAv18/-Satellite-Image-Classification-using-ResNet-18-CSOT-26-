import numpy as np
import rasterio as rio
from PIL import Image
from pyproj import Transformer
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds


def grid(lat, lon):
    if not (12 < lat < 14 and 76 < lon < 79):
        raise ValueError("Choose a point near Bengaluru.")
    x, y = Transformer.from_crs(4326, 32643, always_xy=True).transform(lon, lat)
    return rio.transform.from_origin(
        round(x / 10) * 10 - 1600, round(y / 10) * 10 + 1600, 10, 10
    )


def read(asset, g, scl):
    with (
        rio.open(asset.href) as src,
        WarpedVRT(
            src,
            crs="EPSG:32643",
            transform=g,
            width=320,
            height=320,
            resampling=rio.enums.Resampling.nearest
            if scl
            else rio.enums.Resampling.bilinear,
        ) as vrt,
    ):
        raw = vrt.read(1, masked=True)
        if scl:
            return raw.filled(0)
        meta = asset.extra_fields.get("raster:bands", [{}])[0]
        scale = meta.get("scale", src.scales[0] if src.scales[0] != 1 else 0.0001)
        offset = meta.get("offset", src.offsets[0])
        return raw.astype(float).filled(np.nan) * scale + offset


def scene(g, year):
    import planetary_computer as pc
    from pystac_client import Client

    bounds = transform_bounds(32643, 4326, *rio.transform.array_bounds(320, 320, g))
    catalog = Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1", timeout=15
    )
    items = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bounds,
        datetime=f"{year}-01-01/{year}-02-28",
        query={"eo:cloud_cover": {"lt": 20}},
    )
    best = None
    for item in sorted(items.items(), key=lambda i: i.properties["eo:cloud_cover"])[:6]:
        assets = pc.sign(item).assets
        with rio.Env(
            GDAL_HTTP_TIMEOUT=20,
            GDAL_HTTP_CONNECTTIMEOUT=10,
            GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        ):
            mask = np.isin(read(assets["SCL"], g, True), [4, 5, 6])
            if not mask.any() or (best and mask.mean() <= best[1].mean()):
                continue
            rgb = np.stack(
                [read(assets[b], g, False) for b in ("B04", "B03", "B02")], 2
            )
            mask &= np.isfinite(rgb).all(2)
            image = Image.fromarray(
                (np.clip(np.nan_to_num(rgb) / 0.3, 0, 1) * 255).astype("uint8")
            )
            best = image, mask, str(item.datetime.date()), item.id
            if mask.all():
                break
    if not best:
        raise LookupError("No clear observation")
    return best
