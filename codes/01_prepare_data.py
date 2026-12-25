"""Step 1: build date-aligned, NoData-masked monthly data cubes (revision).

Corrections with respect to the submitted pipeline
--------------------------------------------------
1. Months are matched by calendar DATE parsed from the file name, never by list position.
   A missing month becomes a NaN layer instead of silently shifting all later months.
2. GEE exports store masked pixels as 0 (GeoTIFF nodata = 0). These are converted to NaN.
3. ET (MOD16A2GF) is the calendar-month total of step 00_download_modis_et (composite sums
   weighted by the days they share with the month). LST 2019-02, ET 2012-01 and ET 2019-03, which
   were missing in the original exports, come from the same step.
4. LST (1 km) and ET (500 m) are mapped to the 250 m NDVI grid by nearest neighbour (the
   coarse cell that contains the NDVI pixel centre); no smoothing is introduced.
5. Arrays are stored as (pixel, time) so a row is a true pixel time series.
6. Analysis domain: pixels inside the study window whose NDVI is valid in >= 80 % of the 299
   months and that are not MCD12Q1 water (class 17) in every year 2001-2022.
   Exposed seabed that emerged after 2000 is therefore inside the domain.
7. Every pixel carries an area weight cos(latitude) for domain means.

Outputs (outputs/01_prepare_data/)
    dates.csv                      month index -> year, month
    domain.npz                     rows, cols, lon, lat, area weight, land-cover mode, ERA5 cell
    ndvi.npy, lst.npy, et.npy      float32 (n_domain, 299), NaN = missing
    era5_precip.npy, era5_t2m.npy  float32 (299, ny, nx) ERA5-Land grids
    climate_domain_mean.csv        area-weighted domain means of precipitation and t2m
    monthly_coverage.csv           fraction of domain pixels with valid data per month
    trace_pixels.csv               raw file value -> processed value for trace pixels
    summary.json
"""
import os
import re
import glob
import json
import warnings

import numpy as np
import pandas as pd
import rasterio

import config as C

warnings.filterwarnings("ignore")
STEP = "01_prepare_data"


def month_list():
    out, (y, m) = [], C.START
    while (y, m) <= C.END:
        out.append((y, m))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def files_by_date(folder, pattern):
    d = {}
    for f in glob.glob(os.path.join(folder, pattern)):
        mo = re.search(r"(\d{4})_(\d{2})\.tif$", f)
        if mo:
            d[(int(mo.group(1)), int(mo.group(2)))] = f
    return d


def read_band(path, band=1):
    with rasterio.open(path) as s:
        a = s.read(band).astype(np.float32)
    # files of revision 2 mark NoData as -9999, the original exports as 0
    new = os.path.dirname(path) in (C.ET_CAL_DIR, C.LST_REC_DIR)
    a[a == (C.FILL if new else C.NODATA)] = np.nan
    return a


def grid_index(src_transform, src_shape, lon, lat):
    """Row/col of the source cell that contains each (lon, lat); -1 if outside."""
    c = np.floor((lon - src_transform.c) / src_transform.a).astype(np.int64)
    r = np.floor((lat - src_transform.f) / src_transform.e).astype(np.int64)
    ok = (r >= 0) & (r < src_shape[0]) & (c >= 0) & (c < src_shape[1])
    r[~ok] = -1
    c[~ok] = -1
    return r, c


def main():
    months = month_list()
    T = len(months)
    pd.DataFrame(months, columns=["year", "month"]).rename_axis("t").to_csv(C.out(STEP, "dates.csv"))

    f_ndvi = files_by_date(C.NDVI_DIR, "Aral_NDVI_*.tif")
    f_lst = files_by_date(C.LST_DIR, "Aral_LST_*.tif")
    f_lst.update(files_by_date(C.LST_REC_DIR, "LST_*.tif"))
    f_et = files_by_date(C.ET_CAL_DIR, "ET_*.tif")
    f_era = files_by_date(C.ERA5_DIR, "ERA5L_*.tif")
    missing = {name: [f"{y}-{m:02d}" for (y, m) in months if (y, m) not in fd]
               for name, fd in [("NDVI", f_ndvi), ("LST", f_lst), ("ET", f_et), ("ERA5", f_era)]}
    print("missing months:", missing, flush=True)
    if missing["ERA5"]:
        raise SystemExit("ERA5-Land download incomplete - run 00_download_era5.py first")

    with rasterio.open(next(iter(f_ndvi.values()))) as s:
        H, W, tf = s.height, s.width, s.transform

    # ---------------------------------------------------------------- pass 1: NDVI validity count
    print("pass 1: NDVI validity", flush=True)
    valid_count = np.zeros((H, W), np.int32)
    mask_months = [ym for ym in months if C.DOMAIN_MODE == "full" or ym <= C.TRAIN_END]
    for ym in mask_months:
        if ym in f_ndvi:
            valid_count += np.isfinite(read_band(f_ndvi[ym]))

    # ---------------------------------------------------------------- land cover (ET grid)
    lc_files = sorted(glob.glob(os.path.join(C.LC_DIR, "Aral_LandCover_*.tif")))
    if C.DOMAIN_MODE != "full":
        lc_files = [f for f in lc_files if int(re.search(r"(\d{4})", os.path.basename(f)).group(1)) <= C.TRAIN_END[0]]
    print(f"domain mode {C.DOMAIN_MODE}: {len(mask_months)} NDVI months, {len(lc_files)} land-cover years", flush=True)
    with rasterio.open(lc_files[0]) as s:
        lc_tf, lc_shape = s.transform, (s.height, s.width)
    lc_stack = np.stack([rasterio.open(f).read(1) for f in lc_files]).astype(np.int16)
    always_water = (lc_stack == C.WATER_CLASS).all(axis=0)
    # mode over years (classes 0..17)
    counts = np.stack([(lc_stack == k).sum(0) for k in range(18)])
    lc_mode = counts.argmax(0).astype(np.int16)

    rows_all, cols_all = np.mgrid[0:H, 0:W]
    lon_all = tf.c + (cols_all + 0.5) * tf.a
    lat_all = tf.f + (rows_all + 0.5) * tf.e
    lr, lcol = grid_index(lc_tf, lc_shape, lon_all, lat_all)
    water_on_ndvi = np.where(lr >= 0, always_water[lr.clip(0), lcol.clip(0)], True)
    lcmode_on_ndvi = np.where(lr >= 0, lc_mode[lr.clip(0), lcol.clip(0)], -1)

    in_window = ((lon_all >= C.BOUNDS[0]) & (lon_all <= C.BOUNDS[2]) &
                 (lat_all >= C.BOUNDS[1]) & (lat_all <= C.BOUNDS[3]))
    domain = in_window & (valid_count >= C.MIN_VALID_FRACTION * len(mask_months)) & ~water_on_ndvi
    rr, cc = np.nonzero(domain)
    N = rr.size
    lon, lat = lon_all[rr, cc], lat_all[rr, cc]
    w_area = np.cos(np.deg2rad(lat)).astype(np.float32)
    print(f"grid {H}x{W} = {H*W:,} cells; in window {in_window.sum():,}; "
          f"NDVI valid>=80% {(valid_count >= C.MIN_VALID_FRACTION*T).sum():,}; "
          f"always water {water_on_ndvi.sum():,}; DOMAIN {N:,}", flush=True)

    # ---------------------------------------------------------------- index maps to coarse grids
    def coarse_map(fd):
        with rasterio.open(next(iter(fd.values()))) as s:
            return grid_index(s.transform, (s.height, s.width), lon, lat), (s.height, s.width), s.transform
    (lst_r, lst_c), _, _ = coarse_map(f_lst)
    (et_r, et_c), _, _ = coarse_map(f_et)
    (era_r, era_c), era_shape, era_tf = coarse_map(f_era)
    assert (lst_r >= 0).all() and (et_r >= 0).all() and (era_r >= 0).all()

    # ---------------------------------------------------------------- pass 2: cubes (pixel, time)
    ndvi = np.full((N, T), np.nan, np.float32)
    lst = np.full((N, T), np.nan, np.float32)
    et = np.full((N, T), np.nan, np.float32)
    era_p = np.full((T,) + era_shape, np.nan, np.float32)
    era_t = np.full((T,) + era_shape, np.nan, np.float32)
    cover = []
    for t, (y, m) in enumerate(months):
        if (y, m) in f_ndvi:
            ndvi[:, t] = read_band(f_ndvi[(y, m)])[rr, cc]
        if (y, m) in f_lst:
            lst[:, t] = read_band(f_lst[(y, m)], 1)[lst_r, lst_c]          # band 1 = daytime LST (degC)
        if (y, m) in f_et:
            et[:, t] = read_band(f_et[(y, m)], 1)[et_r, et_c]              # calendar-month total (mm)
        with rasterio.open(f_era[(y, m)]) as s:
            era_p[t] = s.read(1)
            era_t[t] = s.read(2)
        cover.append({"t": t, "year": y, "month": m,
                      "ndvi_valid": float(np.isfinite(ndvi[:, t]).mean()),
                      "lst_valid": float(np.isfinite(lst[:, t]).mean()),
                      "et_valid": float(np.isfinite(et[:, t]).mean())})
        if t % 24 == 0:
            print(f"  {y}-{m:02d}", flush=True)
    pd.DataFrame(cover).to_csv(C.out(STEP, "monthly_coverage.csv"), index=False)

    # ---------------------------------------------------------------- climate domain means (area weighted)
    pcell = era_p[:, era_r, era_c]       # (T, N) climate at each domain pixel's ERA5 cell
    tcell = era_t[:, era_r, era_c]
    clim = pd.DataFrame({"year": [y for y, _ in months], "month": [m for _, m in months],
                         "precip_mm": (pcell * w_area).sum(1) / w_area.sum(),
                         "t2m_C": (tcell * w_area).sum(1) / w_area.sum()})
    clim.to_csv(C.out(STEP, "climate_domain_mean.csv"), index_label="t")
    del pcell, tcell

    # ---------------------------------------------------------------- save
    np.savez_compressed(C.out(STEP, "domain.npz"), rows=rr, cols=cc, lon=lon, lat=lat, w_area=w_area,
                        lc_mode=lcmode_on_ndvi[rr, cc], era_r=era_r, era_c=era_c,
                        H=H, W=W, transform=np.array(tf)[:6], ndvi_valid_count=valid_count[rr, cc])
    f_nd = C.out(STEP, "ndvi.npy")      # unchanged NDVI is not rewritten (5 GB)
    if not (os.path.exists(f_nd) and np.load(f_nd, mmap_mode="r").shape == ndvi.shape
            and np.array_equal(np.load(f_nd), ndvi, equal_nan=True)):
        np.save(f_nd, ndvi)
    np.save(C.out(STEP, "lst.npy"), lst)
    np.save(C.out(STEP, "et.npy"), et)
    np.save(C.out(STEP, "era5_precip.npy"), era_p)
    np.save(C.out(STEP, "era5_t2m.npy"), era_t)

    # ---------------------------------------------------------------- trace pixels (reviewer 2)
    # pixel 0 of the submitted manuscript (row 1258, col 1003) plus the domain pixel with the
    # median mean NDVI among vegetated pixels.
    trace_rc = [(1258, 1003)]
    mean_ndvi = np.nanmean(ndvi, 1)
    veg = np.nonzero(mean_ndvi > 0.15)[0]
    k = veg[np.argsort(mean_ndvi[veg])[veg.size // 2]]
    trace_rc.append((int(rr[k]), int(cc[k])))
    lut = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(rr, cc))}
    trace = []
    for (r0, c0) in trace_rc:
        lon0, lat0 = lon_all[r0, c0], lat_all[r0, c0]
        i = lut.get((r0, c0))
        for t, (y, m) in enumerate(months):
            rec = {"row": r0, "col": c0, "lon": lon0, "lat": lat0, "in_domain": i is not None,
                   "year": y, "month": m}
            for name, fd, band in [("ndvi", f_ndvi, 1), ("lst", f_lst, 1), ("et8d", f_et, 3), ("et_month", f_et, 1)]:
                if (y, m) in fd:
                    with rasterio.open(fd[(y, m)]) as s:
                        rr0, cc0 = s.index(lon0, lat0)
                        rec[f"raw_{name}"] = float(s.read(band, window=((rr0, rr0 + 1), (cc0, cc0 + 1)))[0, 0])
                else:
                    rec[f"raw_{name}"] = "missing file"
            with rasterio.open(f_era[(y, m)]) as s:
                rr0, cc0 = s.index(lon0, lat0)
                rec["raw_precip_mm"] = float(s.read(1)[rr0, cc0])
                rec["raw_t2m_C"] = float(s.read(2)[rr0, cc0])
            if i is not None:
                rec.update(ndvi=ndvi[i, t], lst=lst[i, t], et_month=et[i, t])
            trace.append(rec)
    pd.DataFrame(trace).to_csv(C.out(STEP, "trace_pixels.csv"), index=False)

    summary = {
        "domain_mode": C.DOMAIN_MODE, "mask_months": len(mask_months), "land_cover_years": len(lc_files),
        "n_months": T, "first_month": f"{months[0][0]}-{months[0][1]:02d}",
        "last_month": f"{months[-1][0]}-{months[-1][1]:02d}",
        "missing_months": missing, "grid_cells": int(H * W), "in_window": int(in_window.sum()),
        "ndvi_valid_ge_80pct": int((valid_count >= C.MIN_VALID_FRACTION * T).sum()),
        "always_water_cells": int(water_on_ndvi.sum()), "domain_pixels": int(N),
        "domain_fraction_with_any_valid_et": float(np.isfinite(et).any(1).mean()),
        "domain_fraction_et_valid_ge_80pct": float((np.isfinite(et).mean(1) >= 0.8).mean()),
        "domain_fraction_lst_valid_ge_80pct": float((np.isfinite(lst).mean(1) >= 0.8).mean()),
        "domain_mean_ndvi_area_weighted": float(np.nansum(np.nanmean(ndvi, 1) * w_area) / w_area.sum()),
        "trace_pixels_rowcol": trace_rc,
        "lc_mode_fractions": {int(k): float(v) for k, v in
                              zip(*np.unique(lcmode_on_ndvi[rr, cc], return_counts=True))},
    }
    summary["lc_mode_fractions"] = {k: v / N for k, v in summary["lc_mode_fractions"].items()}
    with open(C.out(STEP, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
