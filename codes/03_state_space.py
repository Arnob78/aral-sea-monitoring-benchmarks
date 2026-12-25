"""Step 3: adaptive (liquid) state-space model, baselines and regime-shift tests (revision).

Model (one discretisation, used identically here and in the Kalman filter of step 4)
    z(k+1) = A(k) z(k) + B(k) u(k) + e(k)
    z = standardised state [NDVI, LST, ET] of the pixel (ET dropped where MODIS ET is undefined)
    u = standardised ERA5-Land [precipitation, t2m] of the ERA5 cell that contains the pixel
    Theta(k) = [A(k) B(k)] is updated online by normalised least mean squares (NLMS), i.e. the
    gradient of the squared one-step error of this linear model:
        Theta <- Theta + eta * e x^T / (1 + x^T x),  x = [z(k); u(k)],  e = z(k+1) - Theta x
    (the tanh factor of the submitted version is removed: it does not belong to the gradient of a
    linear model). B is learned, not fixed at random values.

Information set for the prediction of month k+1: z(k), u(k), Theta(k) (learned from months <= k);
scaling statistics from the training period only (Feb 2000 - Dec 2012). Test period Jan 2013 -
Dec 2024. Gaps are NOT filled. A forecast of month k+1 is issued only if all states of the pixel were
observed in month k, the matrices are updated only if month k+1 was observed as well, and a forecast
is scored only against an observed value. All models are scored on the same months.

Initialisation
    * "burn-in LS" (primary): Theta0 = ridge least squares on the first 36 months, online learning
      afterwards; regime-shift detection only after month 48
    * "random" (submitted): A0 = 0.85 I + N(0, 0.05^2), B0 = N(0, 0.05^2); 10 seeds

Baselines on identical months and information
    persistence, monthly climatology (training), seasonal naive (k-11), AR(1) per variable,
    climatology + AR(1) anomaly, static VARX z(k+1) = A z + B u + c (OLS on training, frozen),
    and the LSS frozen at the end of training.

Regime shifts
    detector of the submitted version (relative change of ||A||_F > kappa sd, kappa = 3, min
    separation 5 months), evaluated for: seed reproducibility, burn-in initialisation, synthetic
    series without and with a known break, and agreement with (i) binary-segmentation change
    points of the NDVI anomaly and (ii) MCD12Q1 land-cover class changes at the pixel.

Outputs: outputs/03_state_space/
"""
import glob
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
import rasterio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

warnings.filterwarnings("ignore", category=RuntimeWarning)
STEP = "03_state_space"
VARS = ["ndvi", "lst", "et"]
UNITS = {"ndvi": "", "lst": "degC", "et": "mm/month"}
BURN = 36
DETECT_FROM = 48
KAPPA = 3.0
MIN_SEP = 5
ETAS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
N_SEEDS = 10
N_SYN = 200


# ============================================================================ data
def load_pixels():
    sel = pd.read_csv(C.out("02_node_selection", "selected_pixels.csv"))
    dom = np.load(C.out("01_prepare_data", "domain.npz"))
    dates = pd.read_csv(C.out("01_prepare_data", "dates.csv"))
    idx = sel.domain_idx.values
    cubes = {v: np.load(C.out("01_prepare_data", f"{v}.npy"), mmap_mode="r") for v in VARS}
    X = np.stack([np.asarray(cubes[v][idx]) for v in VARS], axis=-1)          # (P, T, 3)
    if C.ET_DEFINITION == "median":          # sensitivity test, file written by 07_et_definition.py
        X[:, :, 2] = np.load(C.out("07_et_definition", "et_median_selected.npy"))
    P_ = np.load(C.out("01_prepare_data", "era5_precip.npy"))
    T_ = np.load(C.out("01_prepare_data", "era5_t2m.npy"))
    er, ec = dom["era_r"][idx], dom["era_c"][idx]
    U = np.stack([P_[:, er, ec].T, T_[:, er, ec].T], axis=-1)                # (P, T, 2)
    return sel, dates, X, U


def prepare(xp, up, train):
    """Choose variables and standardise, both with the training period only. Gaps stay NaN."""
    use = [j for j in range(3) if np.isfinite(xp[train, j]).mean() >= 0.8]
    x = xp[:, use].astype(float)
    mu, sd = np.nanmean(x[train], 0), np.nanstd(x[train], 0)
    sd[sd == 0] = 1
    um, us = up[train].mean(0), up[train].std(0)
    return use, (x - mu) / sd, (up - um) / us, mu, sd


# ============================================================================ LSS
def ridge_ls(Z, U, k0, k1, lam=1e-2, intercept=False):
    Xr, Yr = [], []
    for k in range(k0, k1 - 1):
        if np.all(np.isfinite(Z[k])) and np.all(np.isfinite(Z[k + 1])):
            Xr.append(np.r_[Z[k], U[k], [1.0] if intercept else []])
            Yr.append(Z[k + 1])
    Xr, Yr = np.array(Xr), np.array(Yr)
    Th = np.linalg.solve(Xr.T @ Xr + lam * np.eye(Xr.shape[1]), Xr.T @ Yr).T
    return Th, Xr, Yr


def run_lss(Z, U, eta, Th0, k_start, freeze_from=None):
    """Online NLMS. Returns one-step predictions (T, d) and Theta history (T, d, d+2)."""
    T, d = Z.shape
    Th = Th0.copy()
    pred = np.full((T, d), np.nan)
    hist = np.full((T, d, d + 2), np.nan)
    for k in range(k_start, T - 1):
        hist[k] = Th
        if not (np.all(np.isfinite(Z[k])) and np.all(np.isfinite(U[k]))):
            continue
        x = np.r_[Z[k], U[k]]
        pred[k + 1] = Th @ x
        if freeze_from is not None and k + 1 >= freeze_from:
            continue
        if np.all(np.isfinite(Z[k + 1])):
            e = Z[k + 1] - pred[k + 1]
            Th = Th + eta * np.outer(e, x) / (1.0 + x @ x)
    hist[T - 1] = Th
    return pred, hist


def detect(hist, d, k_from):
    nA = np.array([np.linalg.norm(h[:, :d]) if np.all(np.isfinite(h)) else np.nan for h in hist])
    rel = np.full_like(nA, np.nan)
    rel[1:] = np.diff(nA) / nA[:-1]
    r = rel.copy()
    r[:k_from] = np.nan
    mu, sd = np.nanmean(r), np.nanstd(r)
    cand = np.nonzero(np.abs(r - mu) > KAPPA * sd)[0] if sd > 0 else np.array([], int)
    flags = []
    for k in cand:
        if not flags or k - flags[-1] >= MIN_SEP:
            flags.append(int(k))
    return flags, nA


def random_init(rng, d):
    A0 = 0.85 * np.eye(d) + rng.normal(0, 0.05, (d, d)) * (1 - np.eye(d))
    B0 = rng.normal(0, 0.05, (d, 2))
    return np.hstack([A0, B0])


def deseason(Z, months, train):
    clim = np.zeros_like(Z)
    for m in range(1, 13):
        clim[months == m] = np.nanmean(Z[(months == m) & train], 0)
    return Z - clim, clim


# ============================================================================ baselines
def baselines(Z, U, months, train):
    T, d = Z.shape
    out = {}
    pers = np.full_like(Z, np.nan)
    pers[1:] = Z[:-1]
    out["persistence"] = pers
    clim = np.full_like(Z, np.nan)
    for m in range(1, 13):
        mm = (months == m)
        clim[mm] = np.nanmean(Z[mm & train], 0)
    out["climatology"] = clim
    sn = np.full_like(Z, np.nan)
    sn[12:] = Z[:-12]                      # same calendar month one year earlier (k-11 for target k+1)
    out["seasonal naive"] = sn
    ar = np.full_like(Z, np.nan)
    an = np.full_like(Z, np.nan)
    tr_idx = np.nonzero(train)[0]
    for j in range(d):
        x, y = Z[tr_idx[:-1], j], Z[tr_idx[1:], j]
        ok = np.isfinite(x) & np.isfinite(y)
        b, a = np.polyfit(x[ok], y[ok], 1)
        ar[1:, j] = a + b * Z[:-1, j]
        anom = Z[:, j] - clim[:, j]
        xa, ya = anom[tr_idx[:-1]], anom[tr_idx[1:]]
        ok = np.isfinite(xa) & np.isfinite(ya)
        phi = np.sum(xa[ok] * ya[ok]) / np.sum(xa[ok] ** 2)
        an[1:, j] = clim[1:, j] + phi * anom[:-1]
    out["AR(1)"] = ar
    out["climatology + AR(1) anomaly"] = an
    Th, _, _ = ridge_ls(Z, U, 0, int(train.sum()), lam=1e-6, intercept=True)
    vx = np.full_like(Z, np.nan)
    for k in range(T - 1):
        if np.all(np.isfinite(Z[k])):
            vx[k + 1] = Th @ np.r_[Z[k], U[k], 1.0]
    out["static VARX (OLS)"] = vx
    return out, Th


def score(pred, Z, mask, sd):
    """Per-variable metrics in physical units; mask (T, d) marks the scored months of every variable."""
    res = []
    for j in range(Z.shape[1]):
        y, p, y0 = Z[:, j], pred[:, j], np.r_[np.nan, Z[:-1, j]]
        ok = mask[:, j] & np.isfinite(y) & np.isfinite(p) & np.isfinite(y0)
        e = (p[ok] - y[ok]) * sd[j]
        pe = (y0[ok] - y[ok]) * sd[j]
        dy, dp = y[ok] - y0[ok], p[ok] - y0[ok]
        res.append({"rmse": np.sqrt(np.mean(e ** 2)), "mae": np.mean(np.abs(e)),
                    "r": np.corrcoef(p[ok], y[ok])[0, 1],
                    "skill_vs_persistence": 1 - np.mean(e ** 2) / np.mean(pe ** 2),
                    "r_change": np.corrcoef(dp, dy)[0, 1] if np.std(dp) > 0 else np.nan,
                    "n": int(ok.sum())})
    return res


# ============================================================================ change points
def binseg_mean(x, min_size=24):
    """Binary segmentation for changes in mean with a BIC-type penalty (sigma from MAD of diffs)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    idx_map = np.nonzero(ok)[0]
    x = x[ok]
    n = x.size
    sigma = np.median(np.abs(np.diff(x) - np.median(np.diff(x)))) * 1.4826 / np.sqrt(2)
    pen = 2 * sigma ** 2 * np.log(n) * 2
    cps = []

    def rec(a, b):
        if b - a < 2 * min_size:
            return
        seg = x[a:b]
        cs = np.cumsum(seg)
        tot = cs[-1]
        best, kbest = 0, None
        for k in range(min_size, b - a - min_size):
            n1, n2 = k, b - a - k
            gain = (cs[k - 1] ** 2) / n1 + ((tot - cs[k - 1]) ** 2) / n2 - tot ** 2 / (b - a)
            if gain > best:
                best, kbest = gain, k
        if kbest is not None and best > pen:
            cps.append(a + kbest)
            rec(a, a + kbest)
            rec(a + kbest, b)
    rec(0, n)
    return sorted(int(idx_map[c]) for c in cps)


def lc_change_years(sel):
    files = sorted(glob.glob(os.path.join(C.LC_DIR, "Aral_LandCover_*.tif")))
    years = [int(os.path.basename(f)[15:19]) for f in files]
    vals = []
    for f in files:
        with rasterio.open(f) as s:
            a = s.read(1)
            rc = [s.index(lo, la) for lo, la in zip(sel.lon, sel.lat)]
            vals.append([a[r, c] for r, c in rc])
    vals = np.array(vals)                                   # (years, P)
    out = []
    for p in range(vals.shape[1]):
        out.append([years[i] for i in range(1, len(years)) if vals[i, p] != vals[i - 1, p]])
    return out, years, vals


def match(flags, ref, tol):
    if not flags or not ref:
        return 0
    return sum(any(abs(f - r) <= tol for r in ref) for f in flags)


def jaccard(a, b, tol=2):
    if not a and not b:
        return 1.0
    hits = match(a, b, tol)
    return hits / (len(a) + len(b) - hits) if (len(a) + len(b) - hits) > 0 else 1.0


# ============================================================================ main
def main():
    t0 = time.time()
    sel, dates, X, U_all = load_pixels()
    months = dates.month.values
    ym = dates.year.values * 100 + months
    train = ym <= C.TRAIN_END[0] * 100 + C.TRAIN_END[1]
    test = ~train
    T = len(dates)
    k_train_end = int(train.sum())
    Pn = len(sel)
    print(f"{Pn} pixels, {T} months, train {train.sum()}, test {test.sum()}", flush=True)

    prep = [prepare(X[p], U_all[p], train) for p in range(Pn)]

    # ---------------------------------------------------------------- choose eta on training (global)
    eta_scores = {}
    for eta in ETAS:
        errs = []
        for p in range(Pn):
            use, Z, U, mu, sd = prep[p]
            Th0, _, _ = ridge_ls(Z, U, 0, BURN)
            pred, _ = run_lss(Z, U, eta, Th0, BURN)
            m = train.copy()
            m[:BURN + 1] = False
            e = (pred - Z)[m]
            errs.append(np.sqrt(np.nanmean(e ** 2)))
        eta_scores[eta] = float(np.median(errs))
    eta = min(eta_scores, key=eta_scores.get)
    print("training RMSE (standardised) by eta:", {k: round(v, 3) for k, v in eta_scores.items()}, "-> eta", eta, flush=True)

    # ---------------------------------------------------------------- per pixel fits and baselines
    pairs = []
    rows, models, flags_main, flags_seed, cps, nA_store = [], {}, {}, {}, {}, {}
    rng = np.random.default_rng(C.SEED)
    eval_mask = test.copy()
    for p in range(Pn):
        use, Z, U, mu, sd = prep[p]
        d = len(use)
        Th0, _, _ = ridge_ls(Z, U, 0, BURN)
        pred, hist = run_lss(Z, U, eta, Th0, BURN)
        predF, histF = run_lss(Z, U, eta, Th0, BURN, freeze_from=k_train_end)
        base, Th_varx = baselines(Z, U, months, train)
        # anomaly formulation: training monthly climatology removed from states and inputs,
        # prediction = climatology(k+1) + Theta [z_anom(k); u_anom(k)]
        Za, cz = deseason(Z, months, train)
        Ua, _ = deseason(U, months, train)
        ThA0, _, _ = ridge_ls(Za, Ua, 0, BURN)
        predA, _ = run_lss(Za, Ua, eta, ThA0, BURN)
        ThVA, _, _ = ridge_ls(Za, Ua, 0, k_train_end, lam=1e-6, intercept=True)
        varxA = np.full_like(Z, np.nan)
        for k in range(T - 1):
            if np.all(np.isfinite(Za[k])):
                varxA[k + 1] = ThVA @ np.r_[Za[k], Ua[k], 1.0] + cz[k + 1]
        allp = {"LSS adaptive (online)": pred, "LSS frozen after 2012": predF,
                "LSS adaptive on anomalies": predA + cz, "static VARX on anomalies": varxA, **base}
        # common scoring months: all states observed in month k, target observed in month k+1 and a
        # forecast available from every model
        origin = np.r_[False, np.all(np.isfinite(Z[:-1]), 1)]
        fc_ok = np.all([np.isfinite(pr) for pr in allp.values()], axis=0)
        smask = eval_mask[:, None] & origin[:, None] & np.isfinite(Z) & fc_ok
        for i, j in enumerate(use):
            tgt = eval_mask & np.isfinite(Z[:, i])
            pairs.append({"pixel": p, "variable": VARS[j], "test_months": int(eval_mask.sum()),
                          "target_missing": int((eval_mask & ~np.isfinite(Z[:, i])).sum()),
                          "origin_incomplete": int((tgt & ~origin).sum()), "scored": int(smask[:, i].sum())})
        for name, pr in allp.items():
            for j, sc in zip(use, score(pr, Z, smask, sd)):
                rows.append({"pixel": p, "model": name, "variable": VARS[j], **sc})
        fl, nA = detect(hist, d, DETECT_FROM)
        flags_main[p] = fl
        nA_store[p] = nA
        # random initialisation, several seeds (submitted configuration, no burn-in)
        flags_seed[p] = []
        for s in range(N_SEEDS):
            r_ = np.random.default_rng(C.SEED + 1000 * p + s)
            _, h = run_lss(Z, U, eta, random_init(r_, d), 0)
            flags_seed[p].append(detect(h, d, 1)[0])
        # NDVI anomaly change points (full record, diagnostic)
        an = pd.Series(X[p][:, 0]).groupby(months).transform(lambda s: s - s.mean()).values
        an = pd.Series(an).rolling(3, center=True, min_periods=1).mean().values
        cps[p] = binseg_mean(an)
        models[p] = {"use": use, "mu": mu, "sd": sd,
                     "A_end_train": histF[k_train_end][:, :d], "B_end_train": histF[k_train_end][:, d:],
                     "A_final": hist[T - 1][:, :d], "B_final": hist[T - 1][:, d:],
                     "A_varx": Th_varx[:, :d], "B_varx": Th_varx[:, d:d + 2], "c_varx": Th_varx[:, -1],
                     "u_mean": U_all[p][train].mean(0), "u_sd": U_all[p][train].std(0)}
        if p % 10 == 0:
            print(f"  pixel {p} done {time.time()-t0:.0f}s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(C.out(STEP, "forecast_scores_per_pixel.csv"), index=False)
    pd.DataFrame(pairs).to_csv(C.out(STEP, "forecast_scored_pairs.csv"), index=False)
    np.save(C.out(STEP, "models.npy"), models, allow_pickle=True)

    # summary across pixels
    summ = res.groupby(["variable", "model"]).agg(
        rmse_median=("rmse", "median"), mae_median=("mae", "median"), skill_median=("skill_vs_persistence", "median"),
        skill_p25=("skill_vs_persistence", lambda x: x.quantile(.25)),
        skill_p75=("skill_vs_persistence", lambda x: x.quantile(.75)),
        share_beats_persistence=("skill_vs_persistence", lambda x: (x > 0).mean()),
        r_median=("r", "median"), r_change_median=("r_change", "median"), n_pixels=("pixel", "nunique"))
    # paired comparison per pixel; no significance test, because the pixels share climate cells and
    # coarse grid cells and are therefore not independent
    wil = []
    for v in VARS:
        g = res[res.variable == v].pivot(index="pixel", columns="model", values="rmse")
        for ref in ["LSS adaptive (online)", "LSS adaptive on anomalies"]:
            for mname in g.columns.drop(ref):
                dif = g[ref] - g[mname]
                wil.append({"variable": v, "model": ref, "baseline": mname, "n": len(dif),
                            "share_lower_rmse": float((dif < 0).mean()), "median_rmse_difference": dif.median()})
    summ.to_csv(C.out(STEP, "forecast_summary.csv"))
    pd.DataFrame(wil).to_csv(C.out(STEP, "forecast_paired.csv"), index=False)
    print(summ[["rmse_median", "skill_median", "share_beats_persistence", "r_change_median"]].round(3), flush=True)

    # ---------------------------------------------------------------- coupling (R3 comment)
    coup = []
    for p, form in [(p, f) for f in ["raw", "anomaly"] for p in range(Pn)]:
        use, Z, U, mu, sd = prep[p]
        d = len(use)
        if form == "anomaly":
            Z, _ = deseason(Z, months, train)
            U, _ = deseason(U, months, train)
        Th, Xr, Yr = ridge_ls(Z, U, 0, T, lam=1e-6, intercept=True)
        # moving-block bootstrap of regression pairs (block 12)
        nb = Xr.shape[0]
        boots = []
        r_ = np.random.default_rng(C.SEED + p)
        for b in range(300):
            starts = r_.integers(0, nb - 12, int(np.ceil(nb / 12)))
            ii = np.concatenate([np.arange(s, s + 12) for s in starts])[:nb]
            Xb, Yb = Xr[ii], Yr[ii]
            boots.append(np.linalg.lstsq(Xb, Yb, rcond=None)[0].T)
        boots = np.array(boots)
        lo, hi = np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0)
        for i in range(d):
            for j in range(d + 2):
                coup.append({"pixel": p, "form": form, "to": VARS[use[i]],
                             "from": (VARS[use[j]] if j < d else (["precip", "t2m", "const"][j - d])),
                             "coef": Th[i, j], "ci_lo": lo[i, j], "ci_hi": hi[i, j],
                             "significant": bool(lo[i, j] > 0 or hi[i, j] < 0),
                             "type": "diag" if i == j else ("A offdiag" if j < d else "B/const")})
    coup = pd.DataFrame(coup)
    coup.to_csv(C.out(STEP, "varx_coupling_full_record.csv"), index=False)

    # ---------------------------------------------------------------- regime-shift diagnostics
    lc_changes, lc_years, lc_vals = lc_change_years(sel)
    rs = []
    for p in range(Pn):
        seeds = flags_seed[p]
        jac = [jaccard(seeds[a], seeds[b]) for a in range(N_SEEDS) for b in range(a + 1, N_SEEDS)]
        yrs_flag = sorted({int(dates.year[k]) for k in flags_main[p]})
        rs.append({"pixel": p,
                   "n_flags_burnin_LS": len(flags_main[p]),
                   "n_flags_random_mean": np.mean([len(s) for s in seeds]),
                   "n_flags_random_min": min(len(s) for s in seeds),
                   "n_flags_random_max": max(len(s) for s in seeds),
                   "jaccard_between_seeds_mean": float(np.mean(jac)),
                   "share_random_flags_first_36m": float(np.mean([np.mean(np.array(s) < 36) if s else np.nan for s in seeds])),
                   "n_ndvi_changepoints": len(cps[p]),
                   "flags_matching_changepoint_pm6": match(flags_main[p], cps[p], 6),
                   "n_lc_changes": len(lc_changes[p]),
                   "flag_years_matching_lc_change_pm1": sum(any(abs(y - z) <= 1 for z in lc_changes[p]) for y in yrs_flag),
                   "n_flag_years": len(yrs_flag),
                   "flags_months": ";".join(f"{dates.year[k]}-{dates.month[k]:02d}" for k in flags_main[p]),
                   "changepoints": ";".join(f"{dates.year[k]}-{dates.month[k]:02d}" for k in cps[p]),
                   "lc_change_years": ";".join(map(str, lc_changes[p]))})
    rs = pd.DataFrame(rs)
    rs.to_csv(C.out(STEP, "regime_shift_diagnostics.csv"), index=False)

    # chance level for matching: random flags with the same count
    rng2 = np.random.default_rng(C.SEED + 7)
    chance = []
    for p in range(Pn):
        nflag = len(flags_main[p])
        if nflag == 0 or not cps[p]:
            continue
        for _ in range(200):
            fake = sorted(rng2.choice(np.arange(DETECT_FROM, T - 1), nflag, replace=False).tolist())
            chance.append(match(fake, cps[p], 6) / nflag)
    obs_share = rs.flags_matching_changepoint_pm6.sum() / max(rs.n_flags_burnin_LS[rs.n_ndvi_changepoints > 0].sum(), 1)

    # ---------------------------------------------------------------- synthetic test of the detector
    use, Z0, U0, _, _ = prep[0]
    d = 3
    syn = []
    r_ = np.random.default_rng(C.SEED + 99)
    A1 = np.diag([0.6, 0.6, 0.6])
    A2 = np.diag([0.9, 0.3, 0.9])
    Bs = np.array([[0.1, 0.2], [0.0, 0.6], [0.1, 0.3]])
    kb = 150
    for scen in ["null (no break)", "break at month 150"]:
        for rep in range(N_SYN):
            z = np.zeros((T, d))
            for k in range(T - 1):
                A = A2 if (scen.startswith("break") and k >= kb) else A1
                z[k + 1] = A @ z[k] + Bs @ U0[k] + r_.normal(0, 0.4, d)
            z = (z - z[train].mean(0)) / z[train].std(0)
            Th0, _, _ = ridge_ls(z, U0, 0, BURN)
            _, h = run_lss(z, U0, eta, Th0, BURN)
            fl, _ = detect(h, d, DETECT_FROM)
            hit = any(abs(f - kb) <= 6 for f in fl) if scen.startswith("break") else np.nan
            false = sum(abs(f - kb) > 6 for f in fl) if scen.startswith("break") else len(fl)
            cp = binseg_mean(z[:, 0])
            syn.append({"scenario": scen, "rep": rep, "n_flags": len(fl), "hit_pm6": hit,
                        "false_flags": false, "binseg_hit_pm6": any(abs(c - kb) <= 6 for c in cp) if scen.startswith("break") else np.nan,
                        "binseg_n": len(cp)})
    syn = pd.DataFrame(syn)
    syn.to_csv(C.out(STEP, "synthetic_detector_test.csv"), index=False)
    syn_s = syn.groupby("scenario").agg(mean_flags=("n_flags", "mean"), detection_rate=("hit_pm6", "mean"),
                                        false_flags_per_series=("false_flags", "mean"),
                                        binseg_detection_rate=("binseg_hit_pm6", "mean"),
                                        binseg_mean_n=("binseg_n", "mean"))
    syn_s.to_csv(C.out(STEP, "synthetic_detector_summary.csv"))
    print(syn_s.round(3), flush=True)

    summary = {
        "eta_selected": eta, "eta_training_rmse": eta_scores,
        "flags_burnin_LS": {"mean": rs.n_flags_burnin_LS.mean(), "median": rs.n_flags_burnin_LS.median(),
                            "min": int(rs.n_flags_burnin_LS.min()), "max": int(rs.n_flags_burnin_LS.max())},
        "flags_random_init": {"mean": rs.n_flags_random_mean.mean(),
                              "jaccard_between_seeds_mean": rs.jaccard_between_seeds_mean.mean(),
                              "share_in_first_36_months": rs.share_random_flags_first_36m.mean()},
        "share_flags_matching_ndvi_changepoint_pm6": float(obs_share),
        "chance_share_matching_pm6": float(np.mean(chance)) if chance else None,
        **{f"coupling_{fm}_share_significant_offdiag_A": float(coup[(coup.form == fm) & (coup.type == "A offdiag")].significant.mean()) for fm in ["raw", "anomaly"]},
        **{f"coupling_{fm}_share_significant_B": float(coup[(coup.form == fm) & (coup.type == "B/const") & (coup["from"] != "const")].significant.mean()) for fm in ["raw", "anomaly"]},
        **{f"coupling_{fm}_median_abs_offdiag": float(coup[(coup.form == fm) & (coup.type == "A offdiag")].coef.abs().median()) for fm in ["raw", "anomaly"]},
        **{f"coupling_{fm}_median_diag": float(coup[(coup.form == fm) & (coup.type == "diag")].coef.median()) for fm in ["raw", "anomaly"]},
        "pixels_era5_cells": int(len({(a, b) for a, b in zip(*[np.load(C.out("01_prepare_data", "domain.npz"))[q][sel.domain_idx.values] for q in ("era_r", "era_c")])})),
        "pixels_with_et": int(sum(2 in pr[0] for pr in prep)),
        "runtime_s": time.time() - t0,
    }
    with open(C.out(STEP, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(json.dumps(summary, indent=2, default=float))
    make_figures(sel, dates, X, U_all, prep, eta, res, rs, nA_store, flags_main, flags_seed, cps, k_train_end)


# ============================================================================ figures
def make_figures(sel, dates, X, U_all, prep, eta, res, rs, nA_store, flags_main, flags_seed, cps, k_train_end):
    tt = dates.year.values + (dates.month.values - 0.5) / 12
    cmap = plt.get_cmap("tab10")
    # representative pixel = pixel with median mean NDVI among pixels with all three variables
    cand = [p for p in range(len(sel)) if len(prep[p][0]) == 3]
    p0 = cand[np.argsort(sel.mean_ndvi.values[cand])[len(cand) // 2]] if cand else 0
    use, Z, U, mu, sd = prep[p0]
    Th0, _, _ = ridge_ls(Z, U, 0, BURN)
    pred, hist = run_lss(Z, U, eta, Th0, BURN)
    base, _ = baselines(Z, U, dates.month.values, np.arange(len(tt)) < k_train_end)
    fig, ax = plt.subplots(len(use) + 2, 1, figsize=(12, 2.4 * (len(use) + 2)), sharex=True, constrained_layout=True)
    for i, j in enumerate(use):
        ax[i].plot(tt, Z[:, i] * sd[i] + mu[i], color="k", lw=1.2, label="observed")
        ax[i].plot(tt, pred[:, i] * sd[i] + mu[i], color=cmap(3), lw=1, label="LSS one-step")
        ax[i].plot(tt, base["climatology + AR(1) anomaly"][:, i] * sd[i] + mu[i], color=cmap(0), lw=1, ls="--",
                   label="climatology + AR(1) anomaly")
        ax[i].set_ylabel(f"{VARS[j].upper()} {UNITS[VARS[j]]}")
    ax[0].legend(fontsize=8, ncol=3)
    ax[len(use)].plot(tt, nA_store[p0], color=cmap(2))
    for k in flags_main[p0]:
        ax[len(use)].axvline(tt[k], color=cmap(3), alpha=0.6)
    for k in cps[p0]:
        ax[len(use)].axvline(tt[k], color="k", ls=":", alpha=0.8)
    ax[len(use)].set_ylabel("||A(k)||_F")
    ax[len(use)].set_title("flags (red) and NDVI-anomaly change points (dotted)", fontsize=9)
    ax[-1].plot(tt, U_all[p0][:, 0], color=cmap(0), lw=1)
    ax2 = ax[-1].twinx()
    ax2.plot(tt, U_all[p0][:, 1], color=cmap(1), lw=1)
    ax[-1].set_ylabel("ERA5-Land precip (mm)", color=cmap(0))
    ax2.set_ylabel("ERA5-Land t2m (degC)", color=cmap(1))
    for a in ax:
        a.axvline(2013, color="grey", ls=":")
    fig.suptitle(f"Representative pixel {p0} ({sel.lon[p0]:.2f} E, {sel.lat[p0]:.2f} N): one-step predictions, test period right of 2013")
    fig.savefig(C.out(STEP, "fig_representative_pixel.png"), dpi=200)
    plt.close(fig)
    with open(C.out(STEP, "representative_pixel.txt"), "w") as f:
        f.write(str(p0))

    # skill across pixels
    models = ["LSS adaptive (online)", "LSS frozen after 2012", "LSS adaptive on anomalies", "static VARX (OLS)",
              "static VARX on anomalies", "AR(1)",
              "climatology + AR(1) anomaly", "climatology", "seasonal naive"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    for j, v in enumerate(VARS):
        data = [res[(res.variable == v) & (res.model == m)].skill_vs_persistence.dropna().values for m in models]
        bp = ax[j].boxplot(data, patch_artist=True, showfliers=False)
        for i, b in enumerate(bp["boxes"]):
            b.set_facecolor(cmap(i))
            b.set_alpha(0.6)
        ax[j].axhline(0, color="k", lw=1)
        ax[j].set_xticks(range(1, len(models) + 1))
        ax[j].set_xticklabels([m.replace(" (", "\n(").replace(" after", "\nafter").replace(" + ", "+\n") for m in models], fontsize=6.5)
        ax[j].set_title(f"{v.upper()} (n = {res[res.variable == v].pixel.nunique()} pixels)")
        ax[j].set_ylabel("MSE skill vs persistence, 2013-2024")
        lo = np.nanpercentile(np.concatenate([d for d in data if d.size]), 2)
        ax[j].set_ylim(max(lo, -3), None)
    fig.savefig(C.out(STEP, "fig_skill_boxplots.png"), dpi=200)
    plt.close(fig)

    # flags timing
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    allr = [k for p in flags_seed for s in flags_seed[p] for k in s]
    allm = [k for p in flags_main for k in flags_main[p]]
    bins = np.arange(2000, 2026)
    ax[0].hist(tt[allr], bins=bins, color=cmap(3), alpha=0.7, label="random init (10 seeds)", density=True)
    ax[0].hist(tt[allm], bins=bins, color=cmap(0), alpha=0.7, label="burn-in LS init", density=True)
    ax[0].legend(fontsize=8)
    ax[0].set_title("Timing of flagged months, all pixels")
    ax[1].scatter(rs.n_flags_random_mean, rs.jaccard_between_seeds_mean, color=cmap(4))
    ax[1].set_xlabel("mean flags per pixel (random init)")
    ax[1].set_ylabel("mean Jaccard similarity between seeds")
    ax[1].set_title("Reproducibility across seeds")
    fig.savefig(C.out(STEP, "fig_regime_flags.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
