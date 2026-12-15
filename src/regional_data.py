"""2021 Indian Sentinel-2 tiles weakly labeled by ESA WorldCover v200."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import planetary_computer as pc
import pystac
import rasterio as rio
import requests
from pyproj import Geod, Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT

from .india_data import SITES
from .satellite import raster, reflectance_offset

ROOT = Path("data/regional")
# Purposively sample urban areas, farmland, reservoirs and woodland.
POINTS = [
    (28.62, 77.22),
    (22.57, 88.36),
    (17.39, 78.47),
    (18.52, 73.86),
    (23.03, 72.58),
    (26.91, 75.81),
    (21.15, 79.09),
    (26.85, 80.95),
    (22.72, 75.86),
    (25.32, 82.97),
    (11.02, 76.96),
    (15.36, 75.13),
    (12.97, 77.59),
    (26.17, 91.75),
    (11.65, 76.46),
    (10.26, 77.12),
    (14.63, 74.65),
    (19.41, 80.31),
    (22.31, 80.62),
    (22.49, 78.41),
    (23.77, 84.28),
    (25.32, 90.38),
    (27.15, 92.82),
    (30.19, 78.24),
    (15.42, 74.31),
    (20.15, 80.22),
    (24.27, 93.67),
    (19.67, 83.12),
    (30.86, 75.54),
    (29.58, 76.74),
    (27.34, 80.51),
    (26.43, 82.65),
    (25.65, 84.52),
    (22.33, 87.72),
    (23.41, 88.42),
    (21.42, 81.68),
    (23.54, 77.34),
    (24.26, 75.14),
    (20.63, 76.45),
    (18.29, 76.36),
    (16.57, 80.43),
    (14.53, 79.89),
    (10.73, 78.61),
    (15.68, 75.64),
    (27.62, 77.62),
    (28.14, 78.24),
    (16.09, 78.78),
    (16.57, 79.24),
    (21.55, 83.82),
    (22.22, 76.53),
    (24.13, 82.81),
    (19.48, 85.33),
    (23.25, 77.34),
    (24.5, 78.35),
    (19.49, 75.32),
    (15.26, 76.33),
    (17.75, 73.74),
    (22.39, 73.79),
    (30.40, 78.47),
    (26.8, 93.52),
    (26.27, 73.03),
    (24.58, 73.71),
    (17.72, 83.30),
    (20.30, 85.83),
    (23.36, 85.32),
    (21.17, 72.83),
    (27.18, 78.02),
    (28.31, 74.95),
    (25.25, 75.86),
    (24.77, 80.84),
    (21.64, 77.47),
    (17.99, 79.61),
    (18.93, 78.14),
    (13.62, 79.42),
    (12.3, 75.62),
    (10.54, 76.21),
]


def distance(lat, lon):
    return (
        min(
            Geod(ellps="WGS84").inv(lon, lat, float(s["lon"]), float(s["lat"]))[2]
            for s in SITES
        )
        / 1000
    )


def get(i):
    lat, lon = POINTS[i]
    dest = ROOT / f"{i}.npz"
    if dest.exists() or distance(lat, lon) < 60:
        return
    crs = 32601 + int((lon + 180) // 6)
    x, y = Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat)
    n = 768
    spec = dict(
        crs=f"EPSG:{crs}",
        transform=rio.transform.from_origin(
            round(x / 10) * 10 - 5 * n, round(y / 10) * 10 + 5 * n, 10, 10
        ),
        width=n,
        height=n,
    )
    url = f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N{int(lat // 3) * 3:02}E{int(lon // 3) * 3:03}_Map.tif"

    def read(url, nearest=True):
        with (
            raster(url) as src,
            WarpedVRT(
                src,
                **spec,
                resampling=Resampling.nearest if nearest else Resampling.bilinear,
            ) as ds,
        ):
            return ds.read(1, masked=True).filled(0)

    q = requests.get(
        "https://planetarycomputer.microsoft.com/api/stac/v1/search",
        params=dict(
            collections="sentinel-2-l2a",
            datetime="2021-01-01T00:00:00Z/2021-03-31T23:59:59Z",
            bbox=f"{lon - 0.002},{lat - 0.002},{lon + 0.002},{lat + 0.002}",
            limit=100,
        ),
        timeout=35,
    )
    q.raise_for_status()
    items = sorted(
        q.json()["features"], key=lambda f: (f["properties"]["eo:cloud_cover"], f["id"])
    )
    for f in items[:12]:
        item = pc.sign(pystac.Item.from_dict(f))
        valid = np.isin(read(item.assets["SCL"].href), [4, 5, 6])
        if valid.mean() > 0.65:
            break
    else:
        raise ValueError("cloud")
    with ThreadPoolExecutor(3) as pool:
        wc = pool.submit(read, url)
        bands = list(
            pool.map(lambda b: read(item.assets[b].href, False), ["B04", "B03", "B02"])
        )
        ref = wc.result()
    raw = np.stack(bands, 2)
    valid &= (raw > 0).all(2)
    rgb = (
        np.clip(
            (
                raw.astype(float) * 0.0001
                + reflectance_offset(item.properties["s2:processing_baseline"])
            )
            / 0.3,
            0,
            1,
        )
        * 255
    ).astype("uint8")
    np.savez_compressed(
        dest, ref=ref, valid=valid, rgb=rgb, scene=item.id, lat=lat, lon=lon
    )
    print(i, "ok", round(valid.mean(), 2), np.unique(ref), flush=True)


def retrieve(i):
    try:
        get(i)
    except Exception as e:
        print(i, type(e).__name__, str(e).split("?")[0][:95], flush=True)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(retrieve, range(len(POINTS))))
    missing = [i for i in range(len(POINTS)) if not (ROOT / f"{i}.npz").exists()]
    if missing:
        raise RuntimeError(
            f"Missing sites {missing}. Re-run to retry only missing files."
        )
