"""Step 0: re-download ERA5-Land monthly climate (revision).

The original download (14_ARAL_SEA_Data.py) summed the 24 hourly bands of
ECMWF/ERA5_LAND/MONTHLY_BY_HOUR. In that product total_precipitation is an accumulation
since 00 UTC, so the sum of the 24 hourly values is not a monthly total (it gave ~40 % of
the true value, e.g. 59 mm instead of 145 mm in 2010).

Here we use ECMWF/ERA5_LAND/MONTHLY_AGGR (ERA5-Land monthly aggregates, Munoz-Sabater et
al. 2021), which provides
    total_precipitation_sum  [m]   monthly total precipitation
    temperature_2m           [K]   monthly mean 2 m air temperature
on the native 0.1 deg grid. Output: one 2-band GeoTIFF per month,
band 1 = precipitation (mm per month), band 2 = air temperature (degC).
"""
import os
import time
import requests
import ee

import config as C

COLL = "ECMWF/ERA5_LAND/MONTHLY_AGGR"
# native 0.1 deg grid; ERA5-Land cell centres lie on multiples of 0.1 deg
CRS_TRANSFORM = [0.1, 0, C.BOUNDS[0] - 0.05, 0, -0.1, C.BOUNDS[3] + 0.05]
DIMENSIONS = "51x56"


def months():
    y, m = 2000, 1
    while (y, m) <= C.END:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def main():
    ee.Initialize(project=C.GEE_PROJECT)
    os.makedirs(C.ERA5_DIR, exist_ok=True)
    col = ee.ImageCollection(COLL)
    for y, m in months():
        fn = os.path.join(C.ERA5_DIR, f"ERA5L_{y}_{m:02d}.tif")
        if os.path.exists(fn):
            continue
        start = ee.Date.fromYMD(y, m, 1)
        img = col.filterDate(start, start.advance(1, "month")).first()
        img = ee.Image.cat([
            img.select("total_precipitation_sum").multiply(1000).rename("precip_mm"),
            img.select("temperature_2m").subtract(273.15).rename("t2m_C"),
        ]).toFloat()
        url = img.getDownloadURL({"crs": "EPSG:4326", "crs_transform": CRS_TRANSFORM,
                                  "dimensions": DIMENSIONS, "format": "GEO_TIFF"})
        for attempt in range(5):
            try:
                r = requests.get(url, timeout=300)
                r.raise_for_status()
                with open(fn, "wb") as f:
                    f.write(r.content)
                print("saved", fn, flush=True)
                break
            except Exception as e:  # network hiccups
                print("retry", y, m, e, flush=True)
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"failed {y}-{m:02d}")


if __name__ == "__main__":
    main()
