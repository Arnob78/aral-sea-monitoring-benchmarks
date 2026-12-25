"""Step 5: all manuscript figures from the outputs of steps 01-04 (one script, one style).

Main figures   -> outputs/05_paper_figures/main/       (Fig3 ... Fig9; Fig1 study area and Fig2 workflow are separate)
Appendix       -> outputs/05_paper_figures/appendix/   (FigA1 ...)
Labels follow the manuscript terms; legends are placed outside map panels.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import config as C
_ss = C.load_step("03_state_space")
(load_pixels, prepare, ridge_ls, run_lss, baselines, deseason, detect, BURN, DETECT_FROM) = (
    _ss.load_pixels, _ss.prepare, _ss.ridge_ls, _ss.run_lss, _ss.baselines, _ss.deseason, _ss.detect, _ss.BURN,
    _ss.DETECT_FROM)

warnings.filterwarnings("ignore")
MAIN = C.out("05_paper_figures", "main")
APP = C.out("05_paper_figures", "appendix")
os.makedirs(MAIN, exist_ok=True)
os.makedirs(APP, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
                     "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
VARS = ["ndvi", "lst", "et"]
VLAB = {"ndvi": "NDVI", "lst": "LST (°C)", "et": "ET (mm month$^{-1}$)"}
VNAME = {"ndvi": "NDVI", "lst": "LST", "et": "ET"}
COL = {"network": "#d62728", "simple random": "#1f77b4", "spatially balanced": "#2ca02c",
       "land-cover stratified": "#9467bd", "NDVI stratified": "#ff7f0e", "network randomised": "#8c564b",
       "random block, best pixel": "#e377c2", "same blocks, random pixel": "#7f7f7f"}
DLAB = {"network": "Network design", "simple random": "Simple random", "spatially balanced": "Spatially balanced",
        "land-cover stratified": "Land-cover stratified", "NDVI stratified": "NDVI stratified",
        "network randomised": "Random block, random pixel", "random block, best pixel": "Random block, best pixel",
        "same blocks, random pixel": "Same blocks, random pixel"}
PER = "independent_2013_2024"


def panel(ax, letter):
    ax.text(-0.02, 1.02, f"({letter})", transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


def strip(ax, data, positions, colors, vert=True, width=0.17, s=6, alpha=0.55, seed=0):
    """Overlay the individual values of each box as jittered dots."""
    rng = np.random.default_rng(seed)
    for d, p, c in zip(data, positions, colors):
        d = np.asarray(d, float)
        d = d[np.isfinite(d)]
        jit = p + rng.uniform(-width, width, d.size)
        if vert:
            ax.scatter(jit, d, s=s, color=c, alpha=alpha, edgecolor="none", zorder=3)
        else:
            ax.scatter(d, jit, s=s, color=c, alpha=alpha, edgecolor="none", zorder=3)


def toprow(ax, xs, vals, fmt="{:.2f}", frac=0.12, fontsize=7):
    """Write values (medians) in a free row above the data; extends the y axis to make room."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + frac * (hi - lo))
    y = hi + 0.55 * frac * (hi - lo)
    for x, v in zip(xs, vals):
        ax.text(x, y, fmt.format(v + 0.0).replace("-0.00", "0.00"), ha="center", va="center", fontsize=fontsize,
                color="black")
    return y


def save(fig, folder, name):
    fig.savefig(os.path.join(folder, name + ".png"), bbox_inches="tight")
    fig.savefig(os.path.join(folder, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


# ============================================================================ Fig 3: selection map
LC_NAMES = {7: "Open shrubland", 10: "Grassland", 12: "Cropland", 13: "Urban", 16: "Barren",
            11: "Wetland", 15: "Snow and ice", 17: "Water"}
LC_COL = {7: "#8c6d31", 10: "#b5cf6b", 12: "#e7ba52", 13: "#d6616b", 16: "#d9d9d9", 11: "#6baed6",
          15: "#9ecae1", 17: "#3182bd"}


def fig_selection(dom, sel, cubes_ndvi):
    H, W = int(dom["H"]), int(dom["W"])
    tf = dom["transform"]
    ext = [tf[2], tf[2] + W * tf[0], tf[5] + H * tf[4], tf[5]]
    step = 3
    sub = (dom["rows"] % step == 0) & (dom["cols"] % step == 0)
    rr, cc = dom["rows"][sub] // step, dom["cols"][sub] // step
    h2, w2 = int(np.ceil(H / step)), int(np.ceil(W / step))
    lc = np.full((h2, w2), -1)
    lc[rr, cc] = dom["lc_mode"][sub]
    rgb = np.ones((h2, w2, 3))
    for k, c in LC_COL.items():
        rgb[lc == k] = matplotlib.colors.to_rgb(c)
    nd = np.full((h2, w2), np.nan)
    nd[rr, cc] = np.nanmean(cubes_ndvi[np.nonzero(sub)[0]], 1)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 5.6), constrained_layout=True)
    ax[0].imshow(rgb, extent=ext, interpolation="nearest")
    im = ax[1].imshow(nd, extent=ext, cmap="YlGn", vmin=0, vmax=0.35, interpolation="nearest")
    for a, l in zip(ax, "ab"):
        a.scatter(sel.lon, sel.lat, s=46, marker="o", facecolor="#08306b", edgecolor="white", linewidths=1.0, zorder=3)
        a.set_xlabel("Longitude (°E)")
        a.set_ylabel("Latitude (°N)")
        a.set_facecolor("white")
        panel(a, l)
    present = [k for k in LC_COL if (lc == k).any()]
    handles = [Patch(facecolor=LC_COL[k], edgecolor="grey", label=LC_NAMES[k]) for k in present]
    handles.append(plt.Line2D([], [], marker="o", ls="", markerfacecolor="#08306b", markeredgecolor="white",
                              markersize=7, label="Selected pixel"))
    ax[0].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, frameon=False)
    cb = fig.colorbar(im, ax=ax[1], orientation="horizontal", shrink=0.8, pad=0.02, aspect=35)
    cb.set_label("Mean NDVI, February 2000 to December 2024")
    save(fig, MAIN, "Fig3_selection_map")


# ============================================================================ Fig 4: domain vs sample series
def fig_series(dates):
    ser = pd.read_csv(C.out("02_node_selection", "domain_mean_series.csv"))
    sel = pd.read_csv(C.out("02_node_selection", "selected_pixels.csv"))
    dom = np.load(C.out("01_prepare_data", "domain.npz"))
    w = dom["w_area"][sel.domain_idx.values]
    tt = dates.year.values + (dates.month.values - 0.5) / 12
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True, constrained_layout=True)
    for j, v in enumerate(VARS):
        x = np.load(C.out("01_prepare_data", f"{v}.npy"), mmap_mode="r")[sel.domain_idx.values].astype(float)
        ok = np.isfinite(x)
        S = np.where(ok, x, 0).T @ w / (ok.T @ w)
        ax[j].plot(tt, ser[f"domain_{v}"], color="black", lw=1.3, label="Domain mean")
        ax[j].plot(tt, S, color=COL["network"], lw=1.0, label="Mean of the 50 selected pixels")
        ax[j].axvspan(2013, 2025, color="#f0f0f0", zorder=0)
        ax[j].set_ylabel(VLAB[v])
        panel(ax[j], "abc"[j])
    ax[0].text(2013.2, ax[0].get_ylim()[1] * 0.97, "Independent period", va="top", fontsize=8)
    ax[0].text(2000.2, ax[0].get_ylim()[1] * 0.97, "Selection period", va="top", fontsize=8)
    ax[-1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    ax[-1].set_xlim(2000, 2025)
    save(fig, MAIN, "Fig4_domain_vs_selected")


# ============================================================================ Fig 5: benchmarks and sample size
ELAB = {"ndvi": "Relative error of the mean (%)", "lst": "Absolute error of the mean (°C)", "et": "Relative error of the mean (%)"}


def lst_in_degc(d):
    """The error of mean LST is shown in degC: a relative error would depend on the zero of the Celsius scale."""
    d = d.copy()
    d[f"lst|{PER}|eps_pct"] = d[f"lst|{PER}|bias"].abs()
    return d


def fig_benchmarks():
    bench = pd.read_csv(C.out("02_node_selection", "benchmark_replicates.csv"))
    summ = pd.read_csv(C.out("02_node_selection", "benchmark_summary.csv"))
    curve = pd.read_csv(C.out("02_node_selection", "sample_size_curve.csv"))
    order = ["simple random", "spatially balanced", "land-cover stratified", "NDVI stratified", "network randomised",
             "random block, best pixel", "same blocks, random pixel"]
    fig = plt.figure(figsize=(12, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    bench, curve = lst_in_degc(bench), lst_in_degc(curve)
    for j, v in enumerate(VARS):
        a = fig.add_subplot(gs[0, j])
        col = f"{v}|{PER}|eps_pct"
        data = [bench.loc[bench.design == d, col].dropna().values for d in order]
        bp = a.boxplot(data, patch_artist=True, showfliers=False, widths=0.6, medianprops=dict(color="black", lw=1.5))
        for b, d in zip(bp["boxes"], order):
            b.set_facecolor(COL[d])
            b.set_alpha(0.25)
        strip(a, data, range(1, len(order) + 1), [COL[d] for d in order], s=2, alpha=0.25, width=0.22)
        netv = abs(summ[(summ.variable == v) & (summ.period == PER) & (summ.metric == ("bias" if v == "lst" else "eps_pct"))].network_value.iloc[0])
        a.axhline(netv, color=COL["network"], lw=2)

        a.set_xticks(range(1, len(order) + 1))
        a.set_xticklabels([DLAB[d] for d in order], fontsize=7.5, rotation=35, ha="right")
        a.set_ylabel(ELAB[v])
        a.set_title(VNAME[v])
        a.set_xlim(0.4, len(order) + 1.35)
        yr = np.diff(a.get_ylim())[0]
        for k, d in enumerate(data, start=1):
            med = np.median(d)
            y = med
            if abs(med - netv) < 0.035 * yr:          # keep the label off the network line
                y = netv - 0.04 * yr if med <= netv else netv + 0.04 * yr
            a.text(k + 0.33, y, f"{med:.2f}" if v == "lst" else f"{med:.1f}", ha="left", va="center", fontsize=6.5, color="black", zorder=6)
        a.set_xlim(0.4, len(order) + 0.95)
        a.text(0.98, 1.0, "Network design (red line): " + (f"{netv:.2f} °C" if v == "lst" else f"{netv:.1f}%"),
               transform=a.transAxes, ha="right", va="top", fontsize=7, color="black", zorder=6)
        panel(a, "abc"[j])
    for j, v in enumerate(VARS):
        a = fig.add_subplot(gs[1, j])
        col = f"{v}|{PER}|eps_pct"
        rngc = np.random.default_rng(1)
        for d, off in zip(["simple random", "spatially balanced", "NDVI stratified"], [0.88, 1.0, 1.13]):
            q = curve[curve.design == d]
            a.scatter(q.n * off * np.exp(rngc.uniform(-0.03, 0.03, len(q))), q[col], s=2, color=COL[d], alpha=0.18,
                      edgecolor="none", zorder=1)
            g = q.groupby("n")[col]
            a.plot(g.median().index * off, g.median().values, "-o", ms=4, color=COL[d], mec="white", mew=0.6, zorder=4,
                   label=f"{DLAB[d]} (replicates and median)")
        g = curve[curve.design == "network"]
        a.plot(g.n, g[col], "-s", ms=5, color=COL["network"], lw=1.8, mec="white", mew=0.6, zorder=5, label="Network design")
        a.text(0.97, 0.96, "Network design, $n$ = 10, 25, 50, 100, 200:\n" + ", ".join(f"{y_:.2f}" if v == "lst" else f"{y_:.1f}%" for y_ in g[col]),
               transform=a.transAxes, ha="right", va="top", fontsize=7, color="black")
        a.set_xscale("log")
        a.set_xticks([10, 25, 50, 100, 200])
        a.set_xticklabels(["10", "25", "50", "100", "200"])
        a.set_xlabel("Number of pixels $n$")
        a.set_ylabel(ELAB[v])
        panel(a, "def"[j])
        if j == 1:
            h, l = a.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, -0.0), ncol=4, frameon=False)
    save(fig, MAIN, "Fig5_benchmarks")


# ============================================================================ Fig 6 & 7: forecasting
MODELS = ["LSS adaptive (online)", "LSS frozen after 2012", "LSS adaptive on anomalies", "static VARX (OLS)",
          "static VARX on anomalies", "AR(1)", "climatology", "seasonal naive", "climatology + AR(1) anomaly"]
MLAB = {"LSS adaptive (online)": "LSS", "LSS frozen after 2012": "LSS frozen",
        "LSS adaptive on anomalies": "LSS anomaly", "static VARX (OLS)": "VARX",
        "static VARX on anomalies": "VARX anomaly", "AR(1)": "AR(1)", "climatology": "Climatology",
        "seasonal naive": "Seasonal naive", "climatology + AR(1) anomaly": "Climatology\n+ AR(1) anomaly",
        "persistence": "Persistence"}
MCOL = {"LSS adaptive (online)": "#d62728", "LSS frozen after 2012": "#ff9896", "LSS adaptive on anomalies": "#9467bd",
        "static VARX (OLS)": "#8c564b", "static VARX on anomalies": "#c49c94", "AR(1)": "#7f7f7f",
        "climatology": "#2ca02c", "seasonal naive": "#bcbd22", "climatology + AR(1) anomaly": "#1f77b4"}


def fig_representative(sel, dates, X, U_all):
    months = dates.month.values
    train = dates.year.values * 100 + months <= C.TRAIN_END[0] * 100 + C.TRAIN_END[1]
    p0 = int(open(C.out("03_state_space", "representative_pixel.txt")).read())
    eta = json.load(open(C.out("03_state_space", "summary.json")))["eta_selected"]
    use, Z, U, mu, sd = prepare(X[p0], U_all[p0], train)
    Th0, _, _ = ridge_ls(Z, U, 0, BURN)
    pred, hist = run_lss(Z, U, eta, Th0, BURN)
    Za, cz = deseason(Z, months, train)
    Ua, _ = deseason(U, months, train)
    ThA, _, _ = ridge_ls(Za, Ua, 0, BURN)
    predA, _ = run_lss(Za, Ua, eta, ThA, BURN)
    base, _ = baselines(Z, U, months, train)
    fl, nA = detect(hist, len(use), DETECT_FROM)
    tt = dates.year.values + (months - 0.5) / 12
    test = ~train
    fig, ax = plt.subplots(len(use) + 1, 1, figsize=(10, 2.1 * (len(use) + 1)), sharex=True, constrained_layout=True)
    for i, j in enumerate(use):
        f = lambda z: z * sd[i] + mu[i]
        ax[i].plot(tt, f(Z[:, i]), color="black", lw=1.2, label="Observed")
        ax[i].plot(tt[test], f(pred[test, i]), color=MCOL["LSS adaptive (online)"], lw=0.9, label="LSS")
        ax[i].plot(tt[test], f(predA[test, i] + cz[test, i]), color=MCOL["LSS adaptive on anomalies"], lw=0.9,
                   label="LSS anomaly")
        ax[i].plot(tt[test], f(base["climatology + AR(1) anomaly"][test, i]), color=MCOL["climatology + AR(1) anomaly"],
                   lw=0.9, ls="--", label="Climatology + AR(1) anomaly")
        ax[i].set_ylabel(VLAB[VARS[j]])
        ax[i].axvspan(2000, 2013, color="#f0f0f0", zorder=0)
        panel(ax[i], "abcd"[i])
    a = ax[-1]
    a.plot(tt, nA, color="#2ca02c", lw=1.2, label=r"$\|\mathbf{A}_i(k)\|_F$")
    for k in fl:
        a.axvline(tt[k], color="black", lw=0.9, ls=":")
    a.plot([], [], color="black", ls=":", label="Flagged month")
    a.axvspan(2000, 2013, color="#f0f0f0", zorder=0)
    a.set_ylabel("Frobenius norm")
    panel(a, "abcd"[len(use)])
    ax[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=False)
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False)
    a.set_xlim(2000, 2025)
    save(fig, MAIN, "Fig6_representative_pixel")
    return p0


def fig_skill():
    res = pd.read_csv(C.out("03_state_space", "forecast_scores_per_pixel.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 4.4), sharey=True, constrained_layout=True)
    for j, v in enumerate(VARS):
        q = res[res.variable == v]
        data = [q[q.model == m].skill_vs_persistence.dropna().values for m in MODELS]
        bp = ax[j].boxplot(data, vert=False, patch_artist=True, showfliers=False, widths=0.6,
                           medianprops=dict(color="black", lw=1.5))
        for b, m in zip(bp["boxes"], MODELS):
            b.set_facecolor(MCOL[m])
            b.set_alpha(0.3)
        strip(ax[j], [np.clip(d, -1.5, None) for d in data], range(1, len(MODELS) + 1), [MCOL[m] for m in MODELS],
              vert=False, s=7, alpha=0.7)
        ax[j].axvline(0, color="#9e9e9e", lw=0.9, ls="--", zorder=0)
        ax[j].set_yticks(range(1, len(MODELS) + 1))
        ax[j].set_yticklabels([MLAB[m].replace("\n", " ") for m in MODELS])
        ax[j].set_xlabel("MSE skill relative to persistence")
        ax[j].set_title(f"{VNAME[v]} ({q.pixel.nunique()} pixels)")
        lo = min(np.nanpercentile(np.concatenate(data), 1), 0)
        ax[j].set_xlim(max(lo, -1.5), 1)
        for yk, d in enumerate(data, start=1):
            med = np.median(d)
            ax[j].text(med, yk + 0.47, f"{med:.2f}", ha="center", va="center", fontsize=6.5, color="black",
                       bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85), zorder=5)
        panel(ax[j], "abc"[j])
    save(fig, MAIN, "Fig7_forecast_skill")


# ============================================================================ Fig 8 & 9: joint estimation
def fig_inputs():
    inp = pd.read_csv(C.out("04_joint_estimation", "input_recovery_per_pixel.csv"))
    obs = pd.read_csv(C.out("04_joint_estimation", "observability_per_pixel.csv"))
    order = [("E1 blind", "random (submitted)", "Blind, random $\\mathbf{B}$"),
             ("E1 blind", "learned (LSS)", "Blind, learned $\\mathbf{B}$"),
             ("E2 withheld after 2012", "learned (LSS)", "Withheld 2013–2024,\nlearned $\\mathbf{B}$"),
             ("direct regression u~z", "-", "Regression on\nstates"),
             ("input climatology", "-", "Input\nclimatology")]
    cols = ["#7f7f7f", "#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]
    fig = plt.figure(figsize=(11.5, 4.3), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.8])
    for j, (nm, title) in enumerate([("precip", "Precipitation"), ("t2m", "Air temperature")]):
        a = fig.add_subplot(gs[0, j])
        data = []
        for e, b, _ in order:
            q = inp[(inp.experiment == e) & (inp.B == b) & (inp.input == nm)]
            if b != "-":
                q = q[q.gamma == 0.95]
            data.append(q.r_test.dropna().values)
        bp = a.boxplot(data, patch_artist=True, showfliers=False, widths=0.6, medianprops=dict(color="black", lw=1.5))
        for bx, c in zip(bp["boxes"], cols):
            bx.set_facecolor(c)
            bx.set_alpha(0.3)
        strip(a, data, range(1, len(order) + 1), cols, s=8, alpha=0.75)
        a.axhspan(-0.15, 0.15, color="#e0e0e0", zorder=0)
        a.axhline(0, color="#9e9e9e", lw=0.9, ls="--", zorder=0)
        a.set_xticks(range(1, len(order) + 1))
        a.set_xticklabels([o[2].replace("\n", " ") for o in order], fontsize=7.5, rotation=30, ha="right")
        a.set_ylabel("Correlation with ERA5-Land, 2013–2024")
        a.set_title(title)
        a.set_ylim(-0.6, 1.05)
        toprow(a, range(1, len(order) + 1), [np.median(d) for d in data])
        panel(a, "ab"[j])
    a = fig.add_subplot(gs[0, 2])
    g = obs[obs.gamma == 0.95]
    data = [np.log10(g[g.B == b].condition_number.replace(np.inf, np.nan).dropna().clip(upper=1e6).values)
            for b in ["random (submitted)", "OLS VARX", "learned (LSS)"]]
    bp = a.boxplot(data, patch_artist=True, showfliers=False, widths=0.6, medianprops=dict(color="black", lw=1.5))
    for bx, c in zip(bp["boxes"], ["#7f7f7f", "#8c564b", "#d62728"]):
        bx.set_facecolor(c)
        bx.set_alpha(0.3)
    strip(a, data, [1, 2, 3], ["#7f7f7f", "#8c564b", "#d62728"], s=8, alpha=0.75)
    a.set_xticks([1, 2, 3])
    a.set_xticklabels(["Random $\\mathbf{B}$", "VARX $\\mathbf{A}$, $\\mathbf{B}$", "Learned $\\mathbf{B}$"], fontsize=8)
    a.set_ylabel("log$_{10}$ condition number of $\\mathbf{O}$")
    a.set_title("Observability")
    toprow(a, [1, 2, 3], [10 ** np.median(d) for d in data], fmt="{:.0f}")
    panel(a, "c")
    save(fig, MAIN, "Fig8_input_recovery")


def fig_reconstruction():
    rec = pd.read_csv(C.out("04_joint_estimation", "reconstruction_per_pixel.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, constrained_layout=True)
    mcol = {"AKF": "#d62728", "climatology": "#2ca02c", "regression on other states": "#1f77b4",
            "linear interpolation": "#ff7f0e"}
    mlab = {"AKF": "Augmented Kalman filter", "climatology": "Climatology",
            "regression on other states": "Regression on the other states", "linear interpolation": "Linear interpolation"}
    titles = {"S1 variable withheld 2013-2024": "One variable withheld, 2013–2024",
              "S2 30% months missing": "30% of months missing, 2013–2024"}
    meds = []
    for j, sc in enumerate(titles):
        q = rec[rec.scenario == sc]
        meths = list(dict.fromkeys(q.method))
        wdt = 0.8 / len(meths)
        for i, m in enumerate(meths):
            vals = [q[(q.variable == v) & (q.method == m)].r.dropna().values for v in VARS]
            pos = np.arange(3) + (i - (len(meths) - 1) / 2) * wdt
            bp = ax[j].boxplot(vals, positions=pos, widths=wdt * 0.85, patch_artist=True, showfliers=False,
                               medianprops=dict(color="black", lw=1.5))
            for bx in bp["boxes"]:
                bx.set_facecolor(mcol[m])
                bx.set_alpha(0.3)
            strip(ax[j], vals, pos, [mcol[m]] * 3, width=wdt * 0.3, s=8, alpha=0.75)
            meds += [(j, x_, np.median(v_)) for x_, v_ in zip(pos, vals)]
        ax[j].set_xticks(range(3))
        ax[j].set_xticklabels([VNAME[v] for v in VARS])
        ax[j].set_title(titles[sc])
        ax[j].axhline(0, color="#9e9e9e", lw=0.9, ls="--", zorder=0)
        panel(ax[j], "ab"[j])
    ax[0].set_ylabel("Correlation with the withheld observations")
    lo, hi = ax[0].get_ylim()
    ax[0].set_ylim(lo, hi + 0.1 * (hi - lo))
    for j, x_, m_ in meds:
        ax[j].text(x_, hi + 0.05 * (hi - lo), f"{m_:.2f}", ha="center", va="center", fontsize=6.5)
    handles = [Patch(facecolor=mcol[m], alpha=0.6, label=mlab[m]) for m in mcol]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=4, frameon=False)
    save(fig, MAIN, "Fig9_reconstruction")


# ============================================================================ Appendix
def fig_coverage():
    cov = pd.read_csv(C.out("01_prepare_data", "monthly_coverage.csv"))
    tt = cov.year + (cov.month - 0.5) / 12
    fig, ax = plt.subplots(figsize=(10, 3), constrained_layout=True)
    for v, c in zip(VARS, ["#2ca02c", "#d62728", "#1f77b4"]):
        ax.plot(tt, 100 * cov[f"{v}_valid"], color=c, lw=0.9, marker="o", ms=2.2, label=VNAME[v])
    miss = cov[(cov.lst_valid == 0) | (cov.et_valid == 0)].reset_index(drop=True)
    for i, r in miss.iterrows():
        var = "LST" if r.lst_valid == 0 else "ET"
        x = r.year + (r.month - 0.5) / 12
        ax.annotate(f"{var} {int(r.year)}-{int(r.month):02d}", (x, 2), xytext=(x + (-0.35 if i < len(miss) - 1 else 0.35), 25),
                    fontsize=7, ha="right" if i < len(miss) - 1 else "left", arrowprops=dict(arrowstyle="-", lw=0.6))
    mtxt = ", ".join(f"{VNAME[v]} {100 * cov[f'{v}_valid'][cov[f'{v}_valid'] > 0].mean():.1f}%" for v in VARS)
    ax.text(2000.4, 78, f"Mean coverage: {mtxt}", fontsize=7.5, va="center")
    ax.set_ylabel("Domain pixels with valid data (%)")
    ax.set_ylim(-2, 105)
    ax.set_xlim(2000, 2025)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False)
    save(fig, APP, "FigA1_coverage")


def fig_sensitivity():
    s = lst_in_degc(pd.read_csv(C.out("02_node_selection", "sensitivity_rho_block.csv")))
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    for j, v in enumerate(VARS):
        m = s.pivot(index="block", columns="rho", values=f"{v}|{PER}|eps_pct")
        im = ax[j].imshow(m.values, cmap="viridis_r", aspect="auto")
        for (r, c), val in np.ndenumerate(m.values):
            ax[j].text(c, r, f"{val:.2f}" if v == "lst" else f"{val:.1f}", ha="center", va="center", fontsize=8,
                       color="white" if val > np.nanmean(m.values) else "black")
        ax[j].set_xticks(range(m.shape[1]))
        ax[j].set_xticklabels(m.columns)
        ax[j].set_yticks(range(m.shape[0]))
        ax[j].set_yticklabels([f"{b}×{b}" for b in m.index])
        ax[j].set_xlabel("Correlation threshold $\\rho$")
        ax[j].set_ylabel("Block size (pixels)")
        ax[j].set_title(f"{VNAME[v]}: " + ELAB[v][0].lower() + ELAB[v][1:])
        fig.colorbar(im, ax=ax[j], shrink=0.8)
        panel(ax[j], "abc"[j])
    save(fig, APP, "FigA2_sensitivity")


def fig_regime(dates):
    rs = pd.read_csv(C.out("03_state_space", "regime_shift_diagnostics.csv"))
    syn = pd.read_csv(C.out("03_state_space", "synthetic_detector_summary.csv"))
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.5), constrained_layout=True)
    yrs = [int(m[:4]) for s in rs.flags_months.dropna() for m in s.split(";") if m]
    cps = [int(m[:4]) for s in rs.changepoints.dropna() for m in s.split(";") if m]
    bins = np.arange(2000, 2026)
    ax[0].hist([yrs, cps], bins=bins, color=["#d62728", "#1f77b4"], alpha=0.8,
               label=["Flags of the detector", "NDVI anomaly change points"])
    ax[0].set_xlabel("Year")
    ax[0].set_ylabel("Count over 50 pixels")
    ax[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, frameon=False)
    ax[1].scatter(rs.n_flags_random_mean, rs.jaccard_between_seeds_mean, color="#9467bd", s=18)
    ax[1].set_xlabel("Mean flags per pixel, random initialization")
    ax[1].set_ylabel("Mean Jaccard similarity, 10 seeds")
    ax[1].text(0.97, 0.05, f"Mean over pixels: {rs.jaccard_between_seeds_mean.mean():.2f}", transform=ax[1].transAxes,
               ha="right", va="bottom", fontsize=7.5)
    sy = pd.read_csv(C.out("03_state_space", "synthetic_detector_test.csv"))
    groups = [("null (no break)", "n_flags", "Rule,\nno break"), ("break at month 150", "n_flags", "Rule,\nbreak"),
              ("null (no break)", "binseg_n", "Change points,\nno break"), ("break at month 150", "binseg_n", "Change points,\nbreak")]
    gcol = ["#7f7f7f", "#ff7f0e", "#bdbdbd", "#1f77b4"]
    data = [sy[sy.scenario == sc][c].values for sc, c, _ in groups]
    bp = ax[2].boxplot(data, patch_artist=True, showfliers=False, widths=0.6, medianprops=dict(color="black", lw=1.5))
    for bx, c in zip(bp["boxes"], gcol):
        bx.set_facecolor(c)
        bx.set_alpha(0.3)
    strip(ax[2], [d + np.random.default_rng(2).uniform(-0.15, 0.15, d.size) for d in data], [1, 2, 3, 4], gcol,
          s=5, alpha=0.5)
    ax[2].set_xticks([1, 2, 3, 4])
    ax[2].set_xticklabels([g[2] for g in groups], fontsize=7.5)
    ax[2].set_ylabel("Detections per synthetic series")
    toprow(ax[2], [1, 2, 3, 4], [np.mean(d) for d in data], fmt="mean {:.1f}")
    syn = syn.set_index("scenario")
    ax[2].set_title(f"Break found within 6 months: rule {int(100*syn.loc['break at month 150', 'detection_rate'] + 0.5)}%, "
                    f"change points {int(100*syn.loc['break at month 150', 'binseg_detection_rate'] + 0.5)}%", fontsize=8)
    for a, l in zip(ax, "abc"):
        panel(a, l)
    save(fig, APP, "FigA4_regime_shifts")


def fig_coupling():
    cp = pd.read_csv(C.out("03_state_space", "varx_coupling_full_record.csv"))
    cp = cp[cp["from"] != "const"]
    groups = [("diag", "Diagonal of $\\mathbf{A}$"), ("A offdiag", "Off-diagonal of $\\mathbf{A}$"),
              ("B/const", "Entries of $\\mathbf{B}$")]
    fc = {"raw": "#7f7f7f", "anomaly": "#d62728"}
    fl = {"raw": "Monthly values", "anomaly": "Monthly anomalies"}
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), constrained_layout=True)
    for i, fm in enumerate(["raw", "anomaly"]):
        q = cp[cp.form == fm]
        data = [q[q.type == g].coef.values for g, _ in groups]
        pos = np.arange(3) + (i - 0.5) * 0.36
        bp = ax[0].boxplot(data, positions=pos, widths=0.3, patch_artist=True, showfliers=False,
                           medianprops=dict(color="black", lw=1.5))
        for bx in bp["boxes"]:
            bx.set_facecolor(fc[fm])
            bx.set_alpha(0.3)
        strip(ax[0], data, pos, [fc[fm]] * 3, width=0.1, s=3, alpha=0.4)
        a4meds = (a4meds if i else []) + [(x_, np.median(d_)) for x_, d_ in zip(pos, data)]
        sig = [q[q.type == g].significant.mean() * 100 for g, _ in groups]
        ax[1].bar(pos, sig, 0.34, color=fc[fm], alpha=0.75, label=fl[fm])
        for x_, s_ in zip(pos, sig):
            ax[1].text(x_, s_ + 1.5, f"{s_:.0f}%", ha="center", fontsize=7.5)
    for a in ax:
        a.set_xticks(range(3))
        a.set_xticklabels([g[1] for g in groups])
    ax[0].axhline(0, color="#9e9e9e", lw=0.9, ls="--", zorder=0)
    ax[0].set_ylabel("Coefficient (standardized units)")
    toprow(ax[0], [x_ for x_, _ in a4meds], [m_ for _, m_ in a4meds], fontsize=6.5)
    ax[1].set_ylabel("Coefficients with 95% interval excluding 0 (%)")
    ax[1].set_ylim(0, 112)
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False)
    for a, l in zip(ax, "ab"):
        panel(a, l)
    save(fig, APP, "FigA3_coupling")


def main():
    dates = pd.read_csv(C.out("01_prepare_data", "dates.csv"))
    dom = np.load(C.out("01_prepare_data", "domain.npz"))
    sel = pd.read_csv(C.out("02_node_selection", "selected_pixels.csv"))
    ndvi = np.load(C.out("01_prepare_data", "ndvi.npy"), mmap_mode="r")
    fig_selection(dom, sel, ndvi)
    fig_series(dates)
    fig_benchmarks()
    sel2, dates2, X, U_all = load_pixels()
    p0 = fig_representative(sel2, dates2, X, U_all)
    fig_skill()
    fig_inputs()
    fig_reconstruction()
    fig_coverage()
    fig_sensitivity()
    fig_regime(dates)
    fig_coupling()
    print("figures written; representative pixel", p0)


if __name__ == "__main__":
    main()
