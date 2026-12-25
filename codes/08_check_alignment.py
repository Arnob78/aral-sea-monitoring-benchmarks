"""Step 8: independent check that every row of the data cubes is the time series of its own pixel.

500 random domain pixels: for every month the raster is opened by DATE and sampled at the pixel's
longitude and latitude with rasterio, without the index arrays of step 01, and compared with the cubes.
"""
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
import rasterio

import config as C

STEP = "08_check_alignment"
DOM = np.load(C.out("01_prepare_data", "domain.npz"))
IDX = np.sort(np.random.default_rng([C.SEED, 8]).choice(DOM["lon"].size, 500, replace=False))
XY = list(zip(DOM["lon"][IDX], DOM["lat"][IDX]))
DATES = pd.read_csv(C.out("01_prepare_data", "dates.csv"))
SRC = {"ndvi": [(C.NDVI_DIR, "Aral_NDVI_", 0.0)], "lst": [(C.LST_REC_DIR, "LST_", C.FILL), (C.LST_DIR, "Aral_LST_", 0.0)],
       "et": [(C.ET_CAL_DIR, "ET_", C.FILL)]}


def month(ym):
    y, m = ym
    out = []
    for v in SRC:
        x = np.full(len(XY), np.nan)
        for folder, prefix, nodata in SRC[v]:
            f = glob.glob(os.path.join(folder, f"{prefix}{y}_{m:02d}.tif"))
            if f:
                with rasterio.open(f[0]) as s:
                    x = np.array([q[0] for q in s.sample(XY, indexes=1)], float)
                x[x == nodata] = np.nan
                break
        out.append(x)
    return out


def main():
    with Pool(8) as p:
        R = np.array(p.map(month, list(zip(DATES.year, DATES.month)), chunksize=5))      # (T, var, pixel)
    res = {}
    for i, v in enumerate(SRC):
        cube = np.asarray(np.load(C.out("01_prepare_data", f"{v}.npy"), mmap_mode="r")[IDX], float)
        ref = R[:, i].T
        same_nan = np.isfinite(cube) == np.isfinite(ref)
        res[v] = {"values_compared": int(np.isfinite(ref).sum()), "gap_mismatches": int((~same_nan).sum()),
                  "max_abs_difference": float(np.nanmax(np.abs(cube - ref)))}
    json.dump(res, open(C.out(STEP, "alignment.json"), "w"), indent=2)
    print(json.dumps(res, indent=2))
    assert all(r["gap_mismatches"] == 0 and r["max_abs_difference"] < 1e-4 for r in res.values())


if __name__ == "__main__":
    main()
