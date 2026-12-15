"""Download only the expert-label ZIP members and corresponding Sentinel-2 windows."""

import csv
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio as rio
import requests

ROOT = Path("data/india")
URL = "https://zenodo.org/api/records/4766508/files/dw_test.zip/content"
with open("reports/india_sites.csv", newline="") as manifest:
    SITES = list(csv.DictReader(manifest))
# Fixed byte range for the central directory in the DOI-pinned 3.9 GB archive.
TAIL_START, TAIL_END = 3897665689, 3897915688


def fetch(a, b):
    for i in range(4):
        try:
            r = requests.get(URL, headers={"Range": f"bytes={a}-{b}"}, timeout=75)
            if r.status_code != 206 or not r.headers["Content-Range"].startswith(
                f"bytes {a}-"
            ):
                raise IOError(r.status_code)
            return r.content
        except requests.RequestException:
            if i == 3:
                raise
        except IOError:
            if i == 3:
                raise
        time.sleep(5 * (i + 1))


def labels(row):
    name = row["filename"]
    target = ROOT / (name + ".tif")
    if target.exists():
        return
    with zipfile.ZipFile(ROOT / "zend") as archive:
        item = archive.getinfo("dw_test_zenodo/label_" + name + ".tif")
    start = item.header_offset + TAIL_START
    data = fetch(start, start + item.compress_size + 512)
    offset = 30 + sum(struct.unpack("<HH", data[26:30]))
    raw = zlib.decompress(data[offset:], -15)
    if zlib.crc32(raw) != item.CRC:
        raise IOError("ZIP checksum failed")
    target.write_bytes(raw)
    print(name, "verified", flush=True)


def imagery(row):
    import planetary_computer as pc
    import pystac
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    from .satellite import raster, reflectance_offset

    name = row["filename"]
    out = ROOT / (name + ".npz")
    if out.exists():
        return
    with rio.open(ROOT / (name + ".tif")) as ds:
        spec = dict(
            crs=ds.crs, transform=ds.transform, width=ds.width, height=ds.height
        )
    stamp, _, tile = row["s2_system_index"].split("_")
    day = f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]}"
    x, y = float(row["lon"]), float(row["lat"])
    q = requests.get(
        "https://planetarycomputer.microsoft.com/api/stac/v1/search",
        params=dict(
            collections="sentinel-2-l2a",
            datetime=f"{day}T00:00:00Z/{day}T23:59:59Z",
            bbox=f"{x - 0.025},{y - 0.025},{x + 0.025},{y + 0.025}",
        ),
        timeout=40,
    )
    q.raise_for_status()
    items = sorted(
        [f for f in q.json()["features"] if tile in f["id"] and stamp in f["id"]],
        key=lambda f: f["id"],
    )
    if not items:
        raise LookupError("missing scene")
    item = pc.sign(pystac.Item.from_dict(items[-1]))

    def band(b):
        scl = b == "SCL"
        asset = item.assets[b]
        with (
            raster(asset.href) as src,
            WarpedVRT(
                src,
                **spec,
                resampling=Resampling.nearest if scl else Resampling.bilinear,
            ) as vrt,
        ):
            data = vrt.read(1, masked=True)
            if scl:
                return data.filled(0)
            meta = asset.extra_fields.get("raster:bands", [{}])[0]
            scale = meta.get("scale", src.scales[0] if src.scales[0] != 1 else 0.0001)
            offset = meta.get(
                "offset",
                src.offsets[0]
                or reflectance_offset(item.properties["s2:processing_baseline"]),
            )
            return data.astype(float).filled(np.nan) * scale + offset

    with ThreadPoolExecutor(2) as pool:
        r, g, b, scl = pool.map(band, ["B04", "B03", "B02", "SCL"])
    rgb = np.stack([r, g, b], 2)
    valid = np.isin(scl, [4, 5, 6]) & np.isfinite(rgb).all(2)
    image = (np.clip(np.nan_to_num(rgb) / 0.3, 0, 1) * 255).astype("uint8")
    np.savez_compressed(out, rgb=image, valid=valid, scene=item.id)
    print(name, item.id, valid.mean(), flush=True)


def retrieve(row):
    try:
        imagery(row)
    except Exception as e:
        raise RuntimeError(
            f"Could not retrieve {row['filename']} ({type(e).__name__}). Retry the download."
        ) from None


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / "zend").exists():
        (ROOT / "zend").write_bytes(fetch(TAIL_START, TAIL_END))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(labels, SITES))
        list(pool.map(retrieve, SITES))
