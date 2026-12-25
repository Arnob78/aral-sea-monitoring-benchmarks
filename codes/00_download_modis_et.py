"""Step 0b: re-download MODIS ET as calendar-month totals and recover three missing exports.

MOD16A2GF gives ET as a sum over each composite. A composite covers 8 days, except the last one of
the year (start on day 361), which covers 5 days or 6 days in leap years. A composite can also cross
a month boundary. The files used so far hold the monthly MEDIAN of the composite sums.

Output 1: data/modis_et_calendar/ET_YYYY_MM.tif (float32, NoData = -9999, grid of the original files)
    band 1  ET_total    calendar-month total (mm per month): every composite sum is divided by its
                        length in days, multiplied by the days it shares with the month and summed;
                        the sum is scaled by (days in month / days with valid data)
    band 2  valid_days  days of the month covered by valid composites
    band 3  ET_median   median of the composite sums whose start date falls in the month
                        (the quantity of the original files, mm per composite)
Output 2: data/modis_lst_recovered/LST_2019_02.tif, same definition as the original LST files
    (band 1 day, band 2 night, degC), NoData = -9999
Output 3: data/modis_composites.csv, dated source composites behind every monthly value

The original exports wrote masked pixels as 0. Here the mask is written as -9999, so a valid zero
stays distinct from NoData.

Usage: python3 00_download_modis_et.py [YYYY-MM ...]     (no argument: all months; existing files are kept)
"""
import calendar
import datetime as dt
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import ee
import pandas as pd
import rasterio
import requests

import config as C

FILL = -9999
WORKERS = 8                  # parallel downloads
ET_COLL, LST_COLL, NDVI_COLL = "MODIS/061/MOD16A2GF", "MODIS/061/MOD11A2", "MODIS/061/MOD13Q1"
LST_MISSING = [(2019, 2)]


def month_list():
    y, m = C.START
    while (y, m) <= C.END:
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def composite_end(d):
    """Exclusive end date of an 8-day composite; the composite series restarts on 1 January."""
    return min(d + dt.timedelta(days=8), dt.date(d.year + 1, 1, 1))


def month_bounds(y, m):
    a = dt.date(y, m, 1)
    return a, a + dt.timedelta(days=calendar.monthrange(y, m)[1])


def index_dates(coll):
    ids = ee.ImageCollection(coll).filterDate("2000-01-01", f"{C.END[0] + 1}-01-01").aggregate_array("system:index").getInfo()
    return sorted(dt.date(*map(int, i.split("_"))) for i in ids)


def grid_of(folder, prefix):
    f = sorted(x for x in os.listdir(folder) if x.startswith(prefix) and x.endswith(".tif"))[0]
    with rasterio.open(os.path.join(folder, f)) as s:
        return list(s.transform)[:6], f"{s.width}x{s.height}"


def fetch(img, path, grid):
    tf, dims = grid
    for attempt in range(6):
        try:
            url = img.getDownloadURL({"crs": "EPSG:4326", "crs_transform": tf, "dimensions": dims, "format": "GEO_TIFF"})
            r = requests.get(url, timeout=600)
            r.raise_for_status()
            with open(path + ".part", "wb") as f:
                f.write(r.content)
            with rasterio.open(path + ".part") as s:       # readable and on the expected grid
                assert f"{s.width}x{s.height}" == dims
                s.read(1)
            os.replace(path + ".part", path)
            return
        except Exception as e:
            print("  retry", os.path.basename(path), attempt, str(e)[:200], flush=True)
            time.sleep(5 * 2 ** attempt)
    raise SystemExit(f"download failed: {path}")


def et_image(y, m, dates):
    a, b = month_bounds(y, m)
    n_days = (b - a).days
    tot, days = [], []
    for d in dates:
        ov = (min(composite_end(d), b) - max(d, a)).days
        if ov <= 0:
            continue
        et = ee.Image(f"{ET_COLL}/{d:%Y_%m_%d}").select("ET").multiply(0.1)
        tot.append(et.multiply(ov / (composite_end(d) - d).days).rename("x").toFloat())
        days.append(et.mask().multiply(ov).rename("x").toFloat())
    valid = ee.ImageCollection(days).sum()
    total = ee.ImageCollection(tot).sum().multiply(n_days).divide(valid.updateMask(valid.gt(0)))
    med = ee.ImageCollection(ET_COLL).filterDate(str(a), str(b)).select("ET").median().multiply(0.1)
    return ee.Image.cat([total.rename("ET_total"), valid.rename("valid_days"), med.rename("ET_median")]).unmask(FILL).toFloat()


def lst_image(y, m):
    a, b = month_bounds(y, m)
    med = ee.ImageCollection(LST_COLL).filterDate(str(a), str(b)).select(["LST_Day_1km", "LST_Night_1km"]).median()
    return med.multiply(0.02).subtract(273.15).unmask(FILL).toFloat()


def main():
    ee.Initialize(project=C.GEE_PROJECT)
    os.makedirs(C.ET_CAL_DIR, exist_ok=True)
    os.makedirs(C.LST_REC_DIR, exist_ok=True)
    et_dates = index_dates(ET_COLL)

    rows = []
    for name, coll, dates in [("ET", ET_COLL, et_dates), ("LST", LST_COLL, index_dates(LST_COLL)),
                              ("NDVI", NDVI_COLL, index_dates(NDVI_COLL))]:
        for y, m in month_list():
            a, b = month_bounds(y, m)
            for d in dates:
                starts = a <= d < b
                ov = (min(composite_end(d), b) - max(d, a)).days if name != "NDVI" else None
                if starts or (name == "ET" and ov > 0):
                    rows.append({"variable": name, "collection": coll, "year": y, "month": m, "composite_start": d,
                                 "in_monthly_median": starts, "overlap_days": ov if name == "ET" else None,
                                 "composite_days": (composite_end(d) - d).days if name == "ET" else None})
    pd.DataFrame(rows).to_csv(C.COMPOSITES_CSV, index=False)

    g_lst = grid_of(C.LST_DIR, "Aral_LST_")
    for y, m in LST_MISSING:
        f = os.path.join(C.LST_REC_DIR, f"LST_{y}_{m:02d}.tif")
        if not os.path.exists(f):
            fetch(lst_image(y, m), f, g_lst)
            print("saved", f, flush=True)

    todo = [tuple(map(int, s.split("-"))) for s in sys.argv[1:]] or list(month_list())
    g_et = grid_of(C.ET_DIR, "Aral_ET_")
    t0 = time.time()

    def one(ym):
        y, m = ym
        f = os.path.join(C.ET_CAL_DIR, f"ET_{y}_{m:02d}.tif")
        if not os.path.exists(f):
            fetch(et_image(y, m, et_dates), f, g_et)
            print(f"saved {f} {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:      # requests wait on the server, so threads are enough
        list(ex.map(one, todo))                  # list() raises the first error
    print("done", flush=True)


if __name__ == "__main__":
    main()
