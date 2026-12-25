"""Step 7: sensitivity of the ET results to the definition of monthly ET.

calendar  calendar-month total, composites weighted by shared days (used in the paper)
median    median of the composite sums x days / 8 (first revision; recovered months included)
Writes et_median_selected.npy (used by steps 03 and 04 with ARAL_ET=median) and et_definition.csv, the
agreement of the 50 selected pixels with the domain for both definitions.
"""
import calendar
from multiprocessing import Pool

import numpy as np
import pandas as pd
import rasterio

import config as C

_s2 = C.load_step("02_node_selection")
STEP = "07_et_definition"
DOM = np.load(C.out("01_prepare_data", "domain.npz"))
W_AREA = DOM["w_area"].astype(np.float64)
SEL = pd.read_csv(C.out("02_node_selection", "selected_pixels.csv")).domain_idx.values
DATES = pd.read_csv(C.out("01_prepare_data", "dates.csv"))
with rasterio.open(f"{C.ET_CAL_DIR}/ET_2012_07.tif") as _s:
    TF, SHAPE = _s.transform, _s.shape
FLAT = (np.floor((DOM["lat"] - TF.f) / TF.e).astype(int) * SHAPE[1] + np.floor((DOM["lon"] - TF.c) / TF.a).astype(int))
CELL_W = np.bincount(FLAT, W_AREA, SHAPE[0] * SHAPE[1])


def month(ym):
    y, m = ym
    with rasterio.open(f"{C.ET_CAL_DIR}/ET_{y}_{m:02d}.tif") as s:
        a = s.read().reshape(3, -1).astype(np.float64)
    a[a == C.FILL] = np.nan
    out = []
    for x in (a[0], a[2] * calendar.monthrange(y, m)[1] / 8.0):
        out.append((np.nansum(x * CELL_W) / CELL_W[np.isfinite(x)].sum(), x[FLAT[SEL]]))
    return out


def main():
    with Pool(8) as p:
        R = p.map(month, list(zip(DATES.year, DATES.month)), chunksize=5)
    test = (DATES.year > C.TRAIN_END[0]).values
    rows = []
    for i, name in enumerate(["calendar", "median"]):
        D = np.array([r[i][0] for r in R])
        X = np.array([r[i][1] for r in R]).T
        S = _s2.sample_mean(X, np.arange(len(SEL)), W_AREA[SEL])
        for per, mk in [("2000-2012", ~test), ("2013-2024", test)]:
            rows.append({"definition": name, "period": per, **_s2.metrics(S, D, DATES.month.values, mk)})
        if name == "median":
            np.save(C.out(STEP, "et_median_selected.npy"), X)
    pd.DataFrame(rows).to_csv(C.out(STEP, "et_definition.csv"), index=False)
    print(pd.DataFrame(rows).T.to_string())


if __name__ == "__main__":
    main()
