"""Step 0: monthly MODIS files (NDVI, LST, composite-median ET) and annual land cover from Google Earth Engine.

Each monthly file is the median of all composites whose start date falls in the month, on a geographic
grid (EPSG:4326). Masked pixels are written as 0 by the export. Existing files are kept. ET in the paper
is the calendar-month total of 00_download_modis_et.py, which takes its grid from the ET files written here.

Usage: python3 00_download_modis.py [ndvi|lst|et|landcover] [YYYY-MM ...]     (no argument: everything)
"""
import os
import sys
import time

import ee
import requests

import config as C

# name: (collection, bands, scale factor, offset, output names, resolution in m, folder, file prefix)
PRODUCTS = {
    "ndvi": ("MODIS/061/MOD13Q1", ["NDVI"], 0.0001, 0, ["NDVI"], 250, C.NDVI_DIR, "Aral_NDVI"),
    "lst": ("MODIS/061/MOD11A2", ["LST_Day_1km", "LST_Night_1km"], 0.02, -273.15, ["LST_Day_C", "LST_Night_C"], 1000, C.LST_DIR, "Aral_LST"),
    "et": ("MODIS/061/MOD16A2GF", ["ET", "PET"], 0.1, 0, ["ET_mm", "PET_mm"], 500, C.ET_DIR, "Aral_ET"),
}


def fetch(img, path, scale, geom):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for attempt in range(6):
        try:
            url = img.getDownloadURL({"region": geom, "scale": scale, "crs": "EPSG:4326", "format": "GeoTIFF", "maxPixels": 1e8})
            r = requests.get(url, timeout=600)
            r.raise_for_status()
            with open(path + ".part", "wb") as f:
                f.write(r.content)
            os.replace(path + ".part", path)
            print("saved", path, flush=True)
            return
        except Exception as e:
            print("  retry", os.path.basename(path), attempt, str(e)[:200], flush=True)
            time.sleep(5 * 2 ** attempt)
    raise SystemExit(f"download failed: {path}")


def main():
    names = [a for a in sys.argv[1:] if a in (*PRODUCTS, "landcover")] or [*PRODUCTS, "landcover"]
    months = [tuple(map(int, a.split("-"))) for a in sys.argv[1:] if a[:1].isdigit()]
    if not months:
        months = [(y, m) for y in range(C.START[0], C.END[0] + 1) for m in range(1, 13) if C.START <= (y, m) <= C.END]
    ee.Initialize(project=C.GEE_PROJECT)
    geom = ee.Geometry.Rectangle(list(C.BOUNDS))
    for name in names:
        if name == "landcover":
            for y in range(2001, 2023):
                img = ee.ImageCollection("MODIS/061/MCD12Q1").filterDate(f"{y}-01-01", f"{y + 1}-01-01").select("LC_Type1").median()
                fetch(img.clip(geom).rename("LandCover"), os.path.join(C.LC_DIR, f"Aral_LandCover_{y}.tif"), 500, geom)
            continue
        coll, bands, fac, off, out, scale, folder, prefix = PRODUCTS[name]
        for y, m in months:
            end = f"{y + 1}-01-01" if m == 12 else f"{y}-{m + 1:02d}-01"
            img = ee.ImageCollection(coll).filterDate(f"{y}-{m:02d}-01", end).select(bands).median().clip(geom)
            img = img.multiply(fac).add(off) if off else img.multiply(fac)
            fetch(img.rename(out), os.path.join(folder, f"{prefix}_{y}_{m:02d}.tif"), scale, geom)


if __name__ == "__main__":
    main()
