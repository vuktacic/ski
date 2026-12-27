"""Download the public inputs into the cache and verify them. Run: python -m terrain.fetch

Metro Vancouver publishes multi-gigabyte zips. Only the members listed in sources.json
are read, with HTTP range requests. Every file is checked against its recorded SHA-256.
`--lock` records hashes for the current cache instead (after reviewing a new download).
"""

import hashlib
import io
import json
import os
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from terrain import CACHE

SOURCES = Path(__file__).with_name("sources.json")


class Remote(io.RawIOBase):
    """Seekable read-only view of a URL that honours Range."""

    def __init__(self, url):
        with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": "bytes=0-0"}), timeout=60) as r:
            self.url, self.size = r.url, int(r.headers["Content-Range"].split("/")[1])
        self.at = 0

    def readable(self):
        return True

    seekable = readable

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        if self.at >= self.size:
            return 0
        last = min(self.at + len(buffer), self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-{last}"})
        with urllib.request.urlopen(request, timeout=120) as r:
            data = r.read()
        buffer[: len(data)] = data
        self.at += len(data)
        return len(data)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(item):
    target = CACHE / item["path"]
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        with open(part, "wb") as out:
            if "member" in item:
                archive = zipfile.ZipFile(io.BufferedReader(Remote(item["url"]), 8 << 20))
                name = next(n for n in archive.namelist() if n.rsplit("/", 1)[-1] == item["member"])
                with archive.open(name) as data:
                    shutil.copyfileobj(data, out, 8 << 20)
            else:
                with urllib.request.urlopen(item["url"], timeout=120) as data:
                    shutil.copyfileobj(data, out, 8 << 20)
        found = digest(part)
        if item.get("sha256") not in (None, found):
            raise SystemExit(f"{target}: publisher's file changed (sha256 {found}). Left as {part.name}.")
        os.replace(part, target)
        print("fetched", item["path"], flush=True)
    elif digest(target) != item["sha256"]:
        raise SystemExit(f"{target}: does not match sources.json. Move it aside and fetch again.")
    else:
        print("verified", item["path"], flush=True)


def context():
    """Crop NRCan's 30 m MRDEM around the resort for distant scenery. It is revised in place, so not hash-locked."""
    import rasterio
    import rasterio.shutil
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT

    target = CACHE / "mrdem_context.tif"
    if target.exists():
        return
    url = "https://canelevation-dem.s3.ca-central-1.amazonaws.com/mrdem-30/mrdem-30-dtm.tif"
    with rasterio.open(url) as src, WarpedVRT(
        src, crs="EPSG:3157", transform=from_origin(465000, 5498000, 30, 30), width=1533, height=1533,
        resampling=Resampling.bilinear,
    ) as vrt:
        rasterio.shutil.copy(vrt, target, driver="GTiff", compress="deflate")
    print("fetched mrdem_context.tif", flush=True)


def main():
    sources = json.loads(SOURCES.read_text())
    items = [{**f, "url": f.get("url", s.get("url"))} for s in sources for f in s["files"]]
    if "--lock" in sys.argv:
        for source in sources:
            for f in source["files"]:
                path = CACHE / f["path"]
                f["bytes"], f["sha256"] = path.stat().st_size, digest(path)
        SOURCES.write_text(json.dumps(sources, indent=1) + "\n")
        return
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, items))
    context()


if __name__ == "__main__":
    main()
