"""Step 2: structure-based node selection with benchmarks and sensitivity analysis.

Method (Qin et al. 2026, adapted to gridded series)
    * nodes = spatial blocks of b x b NDVI pixels (block series = mean of its domain pixels;
      blocks with < 25 % domain pixels are dropped)
    * functional network: edge if |Pearson r| >= rho between block NDVI series
    * eigenvector centrality (power iteration, max 1000 it, tol 1e-6)
    * stratified sampling: n quantile intervals of centrality, block closest to the interval mean
    * representative pixel = domain pixel whose NDVI series correlates best with its block mean

Design of the comparison
    * selection uses ONLY the selection period Feb 2000 - Dec 2012; validation is reported for
      the selection period and for the independent period Jan 2013 - Dec 2024
    * NDVI, LST and ET are all validated; LST errors are also given in absolute units
    * metrics: aggregate relative error eps (original metric), monthly RMSE / MAE, correlation of
      the monthly series, correlation of monthly anomalies (seasonal cycle removed), and
      linear trends
    * benchmarks (same n, same estimator, R = 1000 replicates each): simple random sampling,
      spatially balanced sampling (systematic sample along a Morton space-filling curve with
      random start), land-cover-stratified random sampling (proportional allocation over the
      MCD12Q1 modal class), NDVI-stratified random sampling (n quantile strata of mean NDVI),
      a randomised version of the network design (random block and random pixel inside each
      centrality interval), the network blocks with a random pixel, and random blocks with the
      best-correlated pixel
    * sensitivity: rho in {0.5..0.9}, block size in {16, 32, 64}, n in {10, 25, 50, 100, 200}
    * domain and sample means are area weighted (cos latitude)

Outputs: outputs/02_node_selection/
"""
import json
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C

warnings.filterwarnings("ignore", category=RuntimeWarning)
STEP = "02_node_selection"
VARS = ["ndvi", "lst", "et"]
UNITS = {"ndvi": "", "lst": "degC", "et": "mm/month"}
R_BENCH = 1000
R_CURVE = 200
MIN_BLOCK_FILL = 0.25
N_PROC = 8


# ============================================================================ data
def load():
    dom = dict(np.load(C.out("01_prepare_data", "domain.npz")))
    dates = pd.read_csv(C.out("01_prepare_data", "dates.csv"))
    cubes = {v: np.load(C.out("01_prepare_data", f"{v}.npy")) for v in VARS}
    return dom, dates, cubes


def weighted_col_mean(x, w, chunk=400_000):
    """Area-weighted mean over pixels for every month, ignoring NaN. x: (N, T)."""
    num = np.zeros(x.shape[1])
    den = np.zeros(x.shape[1])
    for a in range(0, x.shape[0], chunk):
        xa = np.asarray(x[a:a + chunk], dtype=np.float64)
        wa = w[a:a + chunk, None].astype(np.float64)
        ok = np.isfinite(xa)
        num += np.where(ok, xa, 0.0).__mul__(wa).sum(0)
        den += (ok * wa).sum(0)
    with np.errstate(invalid="ignore"):
        return num / den


def sample_mean(x, idx, w):
    xs = x[idx].astype(np.float64)
    ws = w[idx][:, None].astype(np.float64)
    ok = np.isfinite(xs)
    with np.errstate(invalid="ignore"):
        return np.where(ok, xs, 0).__mul__(ws).sum(0) / (ok * ws).sum(0)


# ============================================================================ metrics
def anomalies(series, months):
    s = pd.Series(series)
    clim = s.groupby(months).transform("mean")
    return (s - clim).values


def metrics(S, D, months, mask):
    """Compare sample series S with domain series D over the months in mask."""
    s, d, mo = S[mask], D[mask], months[mask]
    ok = np.isfinite(s) & np.isfinite(d)
    s, d, mo = s[ok], d[ok], mo[ok]
    out = {"n_months": int(ok.sum())}
    out["domain_mean"] = d.mean()
    out["sample_mean"] = s.mean()
    out["bias"] = s.mean() - d.mean()
    out["eps_pct"] = 100 * abs(s.mean() - d.mean()) / abs(d.mean())
    out["rmse"] = np.sqrt(np.mean((s - d) ** 2))
    out["mae"] = np.mean(np.abs(s - d))
    out["rel_rmse_pct"] = 100 * out["rmse"] / abs(d.mean())
    out["r"] = np.corrcoef(s, d)[0, 1]
    sa, da = anomalies(s, mo), anomalies(d, mo)
    out["r_anom"] = np.corrcoef(sa, da)[0, 1]
    out["rmse_anom"] = np.sqrt(np.mean((sa - da) ** 2))
    t = np.arange(len(s)) / 12.0
    out["trend_sample_per_yr"] = np.polyfit(t, s, 1)[0]
    out["trend_domain_per_yr"] = np.polyfit(t, d, 1)[0]
    return out


# ============================================================================ network design
def block_index(dom, b):
    nbw = int(np.ceil(int(dom["W"]) / b))
    return (dom["rows"] // b) * nbw + (dom["cols"] // b), nbw


def block_series(x_sel, bidx, b):
    """Block mean series from (N, T_sel) pixel matrix; returns block ids, (Nb, T_sel)."""
    ids, inv, cnt = np.unique(bidx, return_inverse=True, return_counts=True)
    T = x_sel.shape[1]
    sums = np.zeros((ids.size, T))
    nval = np.zeros((ids.size, T))
    for t in range(T):
        col = x_sel[:, t]
        ok = np.isfinite(col)
        sums[:, t] = np.bincount(inv[ok], weights=col[ok], minlength=ids.size)
        nval[:, t] = np.bincount(inv[ok], minlength=ids.size)
    with np.errstate(invalid="ignore"):
        ts = sums / nval
    keep = cnt >= MIN_BLOCK_FILL * b * b
    ts = ts[keep]
    # fill remaining gaps by linear interpolation in time
    df = pd.DataFrame(ts.T).interpolate(limit_direction="both")
    return ids[keep], df.values.T, inv, keep


def eigen_centrality(ts, rho, max_iter=1000, tol=1e-6):
    z = (ts - ts.mean(1, keepdims=True)).astype(np.float32)
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
    R = (z @ z.T).astype(np.float32)
    G = (np.abs(R) >= rho).astype(np.float32)
    np.fill_diagonal(G, 0)
    c = np.ones(G.shape[0], np.float64) / np.sqrt(G.shape[0])
    for _ in range(max_iter):
        c_new = G @ c
        nrm = np.linalg.norm(c_new)
        if nrm == 0:
            break
        c_new /= nrm
        if np.linalg.norm(c_new - c) < tol:
            c = c_new
            break
        c = c_new
    n_edges = int(G.sum() // 2)
    # rounding removes differences at machine precision, so ties between blocks are broken by block order and the
    # selection does not depend on the number of processor threads
    return np.round(np.abs(c), 10), n_edges


def quantile_intervals(c, n):
    edges = np.quantile(c, np.linspace(0, 1, n + 1))
    lab = np.clip(np.searchsorted(edges, c, side="right") - 1, 0, n - 1)
    return lab


def representative_pixel(pix_in_block, x_sel, block_ts_row):
    xs = x_sel[pix_in_block]
    best, best_r = pix_in_block[0], -np.inf
    for p, s in zip(pix_in_block, xs):
        ok = np.isfinite(s)
        if ok.sum() < 12 or np.nanstd(s) == 0:
            continue
        r = np.corrcoef(s[ok], block_ts_row[ok])[0, 1]
        if r > best_r:
            best, best_r = p, r
    return best


def block_pixels(inv, pos, cache, b):
    """Domain pixels of every block (cached; same order as np.nonzero)."""
    key = ("pix", b)
    if cache is None or key not in cache:
        order = np.argsort(inv, kind="stable")
        parts = np.split(order, np.cumsum(np.bincount(inv))[:-1])
        if cache is None:
            return parts[pos]
        cache[key] = parts
    return cache[key][pos]


def network_design(x_sel, dom, b, rho, n, rng=None, cache=None, random_block=None, random_pixel=None, best=None):
    """Return selected domain-pixel indices (and diagnostics).
    rng = None: network design. rng given: random block and random pixel, unless random_block or
    random_pixel is False. best: representative pixel of every block, precomputed."""
    random_block = rng is not None if random_block is None else random_block
    random_pixel = rng is not None if random_pixel is None else random_pixel
    key = b
    if cache is not None and key in cache:
        ids, ts, inv, keep = cache[key]
    else:
        bidx, _ = block_index(dom, b)
        ids, ts, inv, keep = block_series(x_sel, bidx, b)
        if cache is not None:
            cache[key] = (ids, ts, inv, keep)
    ckey = (b, rho)
    if cache is not None and ckey in cache:
        cent, n_edges = cache[ckey]
    else:
        cent, n_edges = eigen_centrality(ts, rho)
        if cache is not None:
            cache[ckey] = (cent, n_edges)
    lab = quantile_intervals(cent, n)
    kept_block_pos = np.nonzero(keep)[0]            # position in ids-of-all-blocks
    sel, sel_blocks = [], []
    for k in range(n):
        members = np.nonzero(lab == k)[0]
        if members.size == 0:
            continue
        if not random_block:
            j = members[np.argmin(np.abs(cent[members] - cent[members].mean()))]
        else:
            j = rng.choice(members)
        if random_pixel:
            p = rng.choice(block_pixels(inv, kept_block_pos[j], cache, b))
        elif best is not None:
            p = best[j]
        else:
            p = representative_pixel(block_pixels(inv, kept_block_pos[j], cache, b), x_sel, ts[j])
        sel.append(p)
        sel_blocks.append(j)
    info = {"n_blocks": int(ts.shape[0]), "n_edges": n_edges,
            "centrality": cent[sel_blocks], "block_ids": ids[sel_blocks]}
    return np.array(sel), info


# ============================================================================ benchmark designs
def morton_order(rows, cols):
    def spread(v):
        v = v.astype(np.uint64)
        out = np.zeros_like(v)
        for i in range(16):
            out |= ((v >> np.uint64(i)) & np.uint64(1)) << np.uint64(2 * i)
        return out
    return np.argsort(spread(rows) | (spread(cols) << np.uint64(1)), kind="stable")


def srs(rng, N, n, **_):
    return rng.choice(N, n, replace=False)


def balanced(rng, N, n, order, **_):
    step = N / n
    start = rng.uniform(0, step)
    return order[(start + step * np.arange(n)).astype(int)]


def lc_stratified(rng, N, n, lc, lc_pools, **_):
    classes, counts = lc_pools[0], np.array([p.size for p in lc_pools[1]])
    alloc = np.floor(n * counts / N).astype(int)
    rem = n - alloc.sum()
    frac = n * counts / N - alloc
    alloc[np.argsort(-frac)[:rem]] += 1
    out = []
    for pool, a in zip(lc_pools[1], alloc):
        if a:
            out.append(rng.choice(pool, a, replace=False))
    return np.concatenate(out)


def ndvi_stratified(rng, N, n, ndvi_pools, **_):
    return np.array([rng.choice(p) for p in ndvi_pools])


def _best_of_block(j):
    x_sel, ts, pools = _BEST
    return representative_pixel(pools[j], x_sel, ts[j])


# ============================================================================ main
def main():
    t0 = time.time()
    rng = np.random.default_rng(C.SEED)
    dom, dates, cubes = load()
    N = dom["rows"].size
    w = dom["w_area"]
    months = dates["month"].values
    ym = dates["year"].values * 100 + months
    sel_mask = ym <= C.TRAIN_END[0] * 100 + C.TRAIN_END[1]
    test_mask = ~sel_mask
    full_mask = np.ones_like(sel_mask)
    periods = {"selection_2000_2012": sel_mask, "independent_2013_2024": test_mask, "full": full_mask}
    print(f"domain pixels {N:,}; selection months {sel_mask.sum()}, test months {test_mask.sum()}", flush=True)

    # domain mean series
    D = {v: weighted_col_mean(cubes[v], w) for v in VARS}
    pd.DataFrame({**{f"domain_{v}": D[v] for v in VARS}, "year": dates.year, "month": dates.month}) \
        .to_csv(C.out(STEP, "domain_mean_series.csv"), index_label="t")
    print(f"domain means done {time.time()-t0:.0f}s", flush=True)

    # NDVI in selection period, in memory
    x_sel = np.asarray(cubes["ndvi"][:, np.nonzero(sel_mask)[0]], dtype=np.float32)
    cache = {}

    def evaluate(idx, label, extra=None):
        rows = []
        for v in VARS:
            S = sample_mean(cubes[v], idx, w)
            for pname, pm in periods.items():
                m = metrics(S, D[v], months, pm)
                m.update(design=label, variable=v, period=pname,
                         n_pixels_with_data=int(np.isfinite(cubes[v][idx]).any(1).sum()))
                if extra:
                    m.update(extra)
                rows.append(m)
        return rows

    # ------------------------------------------------------------------ main design
    sel, info = network_design(x_sel, dom, 32, 0.7, 50, cache=cache)
    print(f"main design: {info['n_blocks']} blocks, {info['n_edges']} edges, {len(sel)} pixels", flush=True)
    main_rows = evaluate(sel, "network (rho=0.7, b=32, n=50)")
    pd.DataFrame(main_rows).to_csv(C.out(STEP, "main_design_validation.csv"), index=False)
    seldf = pd.DataFrame({
        "domain_idx": sel, "row": dom["rows"][sel], "col": dom["cols"][sel],
        "lon": dom["lon"][sel], "lat": dom["lat"][sel], "block_id": info["block_ids"],
        "centrality": info["centrality"], "lc_mode": dom["lc_mode"][sel],
        "mean_ndvi": np.nanmean(cubes["ndvi"][sel], 1),
        "valid_ndvi": np.isfinite(cubes["ndvi"][sel]).mean(1),
        "valid_lst": np.isfinite(cubes["lst"][sel]).mean(1),
        "valid_et": np.isfinite(cubes["et"][sel]).mean(1),
    })
    seldf.index.name = "pixel"
    seldf.to_csv(C.out(STEP, "selected_pixels.csv"))
    print(pd.DataFrame(main_rows)[["variable", "period", "eps_pct", "rel_rmse_pct", "r", "r_anom"]].round(3), flush=True)

    # ------------------------------------------------------------------ benchmarks at n = 50
    order = morton_order(dom["rows"], dom["cols"])
    mean_ndvi_sel = np.nanmean(x_sel, 1)

    def strata_for(n):
        q = np.quantile(mean_ndvi_sel[np.isfinite(mean_ndvi_sel)], np.linspace(0, 1, n + 1))
        lab = np.clip(np.searchsorted(q, np.nan_to_num(mean_ndvi_sel, nan=q[0]), side="right") - 1, 0, n - 1)
        return [np.nonzero(lab == k)[0] for k in range(n)]
    lc_classes = np.unique(dom["lc_mode"])
    lc_pools = (lc_classes, [np.nonzero(dom["lc_mode"] == k)[0] for k in lc_classes])

    designs = {"simple random": srs, "spatially balanced": balanced,
               "land-cover stratified": lc_stratified, "NDVI stratified": ndvi_stratified}

    def bench_stats(idx):
        out = {}
        for v in VARS:
            S = sample_mean(cubes[v], idx, w)
            for pname in ["independent_2013_2024", "full"]:
                m = metrics(S, D[v], months, periods[pname])
                for k in ["eps_pct", "bias", "rel_rmse_pct", "rmse", "r", "r_anom"]:
                    out[f"{v}|{pname}|{k}"] = m[k]
        return out

    bench = []
    kw = dict(order=order, lc=dom["lc_mode"], lc_pools=lc_pools, ndvi_pools=strata_for(50))
    for name, fn in designs.items():
        for r in range(R_BENCH):
            idx = fn(rng, N, 50, **kw)
            bench.append({"design": name, "rep": r, **bench_stats(idx)})
        print(f"  benchmark {name} done {time.time()-t0:.0f}s", flush=True)
    for r in range(R_BENCH):
        idx, _ = network_design(x_sel, dom, 32, 0.7, 50, rng=rng, cache=cache)
        bench.append({"design": "network randomised", "rep": r, **bench_stats(idx)})
    print(f"  benchmark network randomised done {time.time()-t0:.0f}s", flush=True)
    # attribution of the bias: change one of the two choices at a time
    global _BEST
    ids, ts, inv, keep = cache[32]
    _BEST = (x_sel, ts, [block_pixels(inv, q, cache, 32) for q in np.nonzero(keep)[0]])
    with Pool(N_PROC) as pool:
        best = np.array(pool.map(_best_of_block, range(ts.shape[0]), chunksize=20))
    chk, _ = network_design(x_sel, dom, 32, 0.7, 50, cache=cache, best=best)
    assert np.array_equal(chk, sel)
    for name, s_, rb, rp in [("same blocks, random pixel", 1, False, True), ("random block, best pixel", 2, True, False)]:
        rng_a = np.random.default_rng([C.SEED, s_])      # separate random streams
        for r in range(R_BENCH):
            idx, _ = network_design(x_sel, dom, 32, 0.7, 50, rng=rng_a, cache=cache, random_block=rb,
                                    random_pixel=rp, best=best)
            bench.append({"design": name, "rep": r, **bench_stats(idx)})
        print(f"  benchmark {name} done {time.time()-t0:.0f}s", flush=True)
    bench = pd.DataFrame(bench)
    bench.to_csv(C.out(STEP, "benchmark_replicates.csv"), index=False)

    main_stats = bench_stats(sel)
    summ = []
    for col, val in main_stats.items():
        v, p, k = col.split("|")
        for name, g in bench.groupby("design"):
            x = g[col].values
            better = (np.abs(x) < abs(val)) if k in ("eps_pct", "bias", "rel_rmse_pct", "rmse") else (x > val)
            summ.append({"variable": v, "period": p, "metric": k, "design": name,
                         "network_value": val, "bench_median": np.nanmedian(x),
                         "bench_p05": np.nanpercentile(x, 5), "bench_p95": np.nanpercentile(x, 95),
                         "share_of_replicates_better_than_network": np.nanmean(better)})
    pd.DataFrame(summ).to_csv(C.out(STEP, "benchmark_summary.csv"), index=False)

    # ------------------------------------------------------------------ sensitivity rho x block
    sens = []
    for b in [16, 32, 64]:
        for rho in [0.5, 0.6, 0.7, 0.8, 0.9]:
            idx, inf = network_design(x_sel, dom, b, rho, 50, cache=cache)
            st = bench_stats(idx)
            sens.append({"block": b, "rho": rho, "n_blocks": inf["n_blocks"], "n_edges": inf["n_edges"], **st})
            print(f"  sens b={b} rho={rho}: NDVI eps(indep)={st['ndvi|independent_2013_2024|eps_pct']:.2f}% "
                  f"{time.time()-t0:.0f}s", flush=True)
        cache.pop(b, None)
    pd.DataFrame(sens).to_csv(C.out(STEP, "sensitivity_rho_block.csv"), index=False)

    # ------------------------------------------------------------------ sample-size curve
    curve = []
    for n in [10, 25, 50, 100, 200]:
        idx, _ = network_design(x_sel, dom, 32, 0.7, n, cache=cache)
        curve.append({"n": n, "design": "network", "rep": 0, **bench_stats(idx)})
        kw_n = dict(order=order, lc=dom["lc_mode"], lc_pools=lc_pools, ndvi_pools=strata_for(n))
        for name in ["simple random", "spatially balanced", "NDVI stratified"]:
            for r in range(R_CURVE):
                curve.append({"n": n, "design": name, "rep": r, **bench_stats(designs[name](rng, N, n, **kw_n))})
        print(f"  curve n={n} done {time.time()-t0:.0f}s", flush=True)
    pd.DataFrame(curve).to_csv(C.out(STEP, "sample_size_curve.csv"), index=False)

    make_figures(dom, dates, cubes, D, sel, seldf, bench, main_stats, pd.DataFrame(curve), pd.DataFrame(sens))
    with open(C.out(STEP, "run_info.json"), "w") as f:
        json.dump({"seed": C.SEED, "R_bench": R_BENCH, "R_curve": R_CURVE, "runtime_s": time.time() - t0,
                   "n_blocks_main": info["n_blocks"], "n_edges_main": info["n_edges"]}, f, indent=2)
    print(f"done in {time.time()-t0:.0f}s")


# ============================================================================ figures
LC_NAMES = {0: "unclassified", 7: "open shrubland", 10: "grassland", 12: "cropland", 13: "urban",
            16: "barren", 17: "water", 11: "wetland", 14: "crop/natural mosaic", 15: "snow/ice"}


def make_figures(dom, dates, cubes, D, sel, seldf, bench, main_stats, curve, sens):
    H, W = int(dom["H"]), int(dom["W"])
    # ---- Figure: selection map over land cover and mean NDVI
    lc_img = np.full((H, W), np.nan)
    lc_img[dom["rows"], dom["cols"]] = dom["lc_mode"]
    nd_img = np.full((H, W), np.nan)
    step = 4
    sub = (dom["rows"] % step == 0) & (dom["cols"] % step == 0)
    mn = np.nanmean(cubes["ndvi"][np.nonzero(sub)[0]], 1)
    nd_img[dom["rows"][sub], dom["cols"][sub]] = mn
    nd_img = nd_img[::step, ::step]
    tf = dom["transform"]
    ext = [tf[2], tf[2] + W * tf[0], tf[5] + H * tf[4], tf[5]]
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), constrained_layout=True)
    classes = [k for k in LC_NAMES if np.any(lc_img == k)]
    cmap = plt.get_cmap("tab10")
    lc_rgb = np.ones((H, W, 3))
    for i, k in enumerate(classes):
        lc_rgb[lc_img == k] = cmap(i)[:3]
    ax[0].imshow(lc_rgb[::2, ::2], extent=ext, interpolation="nearest")
    for i, k in enumerate(classes):
        ax[0].plot([], [], "s", color=cmap(i), label=LC_NAMES[k])
    ax[0].legend(loc="lower left", fontsize=7, framealpha=0.9)
    ax[0].set_title("(a) MCD12Q1 modal land cover (2001-2022) and selected pixels")
    im = ax[1].imshow(nd_img, extent=ext, cmap="YlGn", vmin=0, vmax=0.4)
    plt.colorbar(im, ax=ax[1], shrink=0.7, label="mean NDVI 2000-2024")
    ax[1].set_title("(b) Mean NDVI and selected pixels")
    for a in ax:
        a.scatter(seldf.lon, seldf.lat, s=40, marker="x", color="red", linewidths=1.6)
        a.set_xlabel("Longitude (deg E)")
        a.set_ylabel("Latitude (deg N)")
    fig.savefig(C.out(STEP, "fig_selection_map.png"), dpi=200)
    plt.close(fig)

    # ---- Figure: benchmark distributions (independent period)
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    order = ["simple random", "spatially balanced", "land-cover stratified", "NDVI stratified", "network randomised"]
    colors = plt.get_cmap("tab10")
    for j, v in enumerate(VARS):
        for i, k in enumerate(["eps_pct", "r_anom"]):
            col = f"{v}|independent_2013_2024|{k}"
            data = [bench.loc[bench.design == d, col].dropna().values for d in order]
            bp = ax[i, j].boxplot(data, vert=True, patch_artist=True, showfliers=False, widths=0.6)
            for p, c in zip(bp["boxes"], range(len(order))):
                p.set_facecolor(colors(c))
                p.set_alpha(0.6)
            ax[i, j].axhline(main_stats[col], color="red", lw=2, label="network design")
            ax[i, j].set_xticks(range(1, len(order) + 1))
            ax[i, j].set_xticklabels([o.replace(" ", "\n") for o in order], fontsize=7)
            ax[i, j].set_title(f"{v.upper()} - {'relative error of mean (%)' if k=='eps_pct' else 'anomaly correlation'}")
            if k == "eps_pct" and v == "ndvi":
                ax[i, j].axhline(5, color="k", ls="--", lw=1, label="5 % level")
            ax[i, j].legend(fontsize=7)
    fig.suptitle("Network design (red) versus 1000 replicates of benchmark designs, n = 50, 2013-2024")
    fig.savefig(C.out(STEP, "fig_benchmarks.png"), dpi=200)
    plt.close(fig)

    # ---- Figure: sample-size curve
    fig, ax = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for j, v in enumerate(VARS):
        col = f"{v}|independent_2013_2024|eps_pct"
        for i, d in enumerate(["simple random", "spatially balanced", "NDVI stratified"]):
            g = curve[curve.design == d].groupby("n")[col]
            ax[j].plot(g.median().index, g.median().values, "-o", color=colors(i), label=f"{d} (median)")
            ax[j].fill_between(g.median().index, g.quantile(0.1).values, g.quantile(0.9).values,
                               color=colors(i), alpha=0.15)
        g = curve[curve.design == "network"]
        ax[j].plot(g.n, g[col], "-s", color="red", lw=2, label="network")
        ax[j].set_xscale("log")
        ax[j].set_xlabel("number of pixels n")
        ax[j].set_ylabel("relative error of mean (%)")
        ax[j].set_title(v.upper())
        if v == "ndvi":
            ax[j].axhline(5, color="k", ls="--", lw=1)
    ax[0].legend(fontsize=7)
    fig.suptitle("Sample size versus error of the domain mean, independent period 2013-2024 (bands: 10-90 %)")
    fig.savefig(C.out(STEP, "fig_sample_size.png"), dpi=200)
    plt.close(fig)

    # ---- Figure: domain vs sample series
    fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    tt = dates.year.values + (dates.month.values - 0.5) / 12
    w = dom["w_area"]
    for j, v in enumerate(VARS):
        S = sample_mean(cubes[v], sel, w)
        ax[j].plot(tt, D[v], color="k", lw=1.2, label="domain mean")
        ax[j].plot(tt, S, color="tab:red", lw=1.0, label="50 selected pixels")
        ax[j].axvline(2013, color="grey", ls=":")
        ax[j].set_ylabel(f"{v.upper()} {UNITS[v]}")
    ax[0].legend(fontsize=8)
    ax[0].set_title("Domain mean and selected-pixel mean (selection period left of dotted line)")
    fig.savefig(C.out(STEP, "fig_series.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
