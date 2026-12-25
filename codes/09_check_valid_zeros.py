"""Step 9: how many valid zeros did the original NDVI and LST exports turn into NoData?

The original exports wrote masked cells as 0. Earth Engine counts, per month and on the export grid, the cells
whose monthly median is valid and exactly zero (NDVI = 0; LST = 13657.5 x 0.02 K = 0 degC).
"""
from concurrent.futures import ThreadPoolExecutor

import ee
import pandas as pd

import config as C

_dl = C.load_step("00_download_modis_et")


def main():
    ee.Initialize(project=C.GEE_PROJECT)
    region = ee.Geometry.Rectangle(list(C.BOUNDS), "EPSG:4326", False)
    grids = {"NDVI": _dl.grid_of(C.NDVI_DIR, "Aral_NDVI_")[0], "LST": _dl.grid_of(C.LST_DIR, "Aral_LST_")[0]}

    def one(a):
        v, y, m = a
        lo, hi = _dl.month_bounds(y, m)
        coll, band, zero = {"NDVI": (_dl.NDVI_COLL, "NDVI", 0), "LST": (_dl.LST_COLL, "LST_Day_1km", 13657.5)}[v]
        med = ee.ImageCollection(coll).filterDate(str(lo), str(hi)).select(band).median()
        img = ee.Image.cat([med.eq(zero).rename("zero"), med.mask().rename("valid")])
        for k in range(5):
            try:
                r = img.reduceRegion(ee.Reducer.sum(), region, crs="EPSG:4326", crsTransform=grids[v], maxPixels=1e9).getInfo()
                return {"variable": v, "year": y, "month": m, **r}
            except Exception as e:
                err = e
        raise err

    with ThreadPoolExecutor(8) as ex:
        d = pd.DataFrame(ex.map(one, [(v, y, m) for v in grids for y, m in _dl.month_list()]))
    d.to_csv(C.out("09_check_valid_zeros", "valid_zeros.csv"), index=False)
    print(d.groupby("variable")[["zero", "valid"]].sum())


if __name__ == "__main__":
    main()
