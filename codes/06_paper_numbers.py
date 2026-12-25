"""Step 6: every number quoted in the manuscript and the response letters, from the outputs of steps 01-04.

Writes outputs/06_paper_numbers/numbers.json (flat key -> value) and outputs/06_paper_numbers/tables/*.tex (table bodies).
"""
import json
import os

import numpy as np
import pandas as pd

import config as C

OUT = C.out("06_paper_numbers")
TAB = C.out("06_paper_numbers", "tables")
os.makedirs(TAB, exist_ok=True)
VARS = ["ndvi", "lst", "et"]
VN = {"ndvi": "NDVI", "lst": "LST", "et": "ET"}
N = {}


def put(k, v):
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    N[k] = v


def tn(x, d):
    """Signed number in LaTeX math mode."""
    return f"${x:.{d}f}$" if x < 0 else f"{x:.{d}f}"


def pct(x):
    """Share in %, with >99 for values that would round to 100 without being 1."""
    return "$>$99" if 0.995 <= x < 1 else f"{100 * x:.0f}"


def main():
    s1 = json.load(open(C.out("01_prepare_data", "summary.json")))
    for k in ["n_months", "grid_cells", "in_window", "ndvi_valid_ge_80pct", "always_water_cells", "domain_pixels",
              "domain_fraction_et_valid_ge_80pct", "domain_fraction_lst_valid_ge_80pct", "domain_mean_ndvi_area_weighted"]:
        put("01_" + k, s1[k])
    put("01_missing", s1["missing_months"])
    lc = {int(k): v for k, v in s1["lc_mode_fractions"].items()}
    put("01_lc_grass_pct", 100 * lc.get(10, 0))
    put("01_lc_barren_pct", 100 * lc.get(16, 0))
    dates = pd.read_csv(C.out("01_prepare_data", "dates.csv"))
    ym = dates.year * 100 + dates.month
    put("n_train", int((ym <= 201212).sum()))
    put("n_test", int((ym > 201212).sum()))
    clim = pd.read_csv(C.out("01_prepare_data", "climate_domain_mean.csv"))
    ann = clim.groupby("year").precip_mm.sum()
    put("precip_annual_mean_mm", ann[(ann.index >= 2001)].mean())
    put("t2m_mean_C", clim.t2m_C.mean())

    # ------------------------------------------------------------------ step 02
    info = json.load(open(C.out("02_node_selection", "run_info.json")))
    put("02_n_blocks", info["n_blocks_main"])
    put("02_n_edges", info["n_edges_main"])
    trend = []
    mv = pd.read_csv(C.out("02_node_selection", "main_design_validation.csv"))
    rows = []
    for v in VARS:
        for p, pl in [("selection_2000_2012", "2000--2012"), ("independent_2013_2024", "2013--2024")]:
            r = mv[(mv.variable == v) & (mv.period == p)].iloc[0]
            for k in ["eps_pct", "rel_rmse_pct", "r", "r_anom", "rmse", "bias", "domain_mean", "sample_mean",
                      "trend_sample_per_yr", "trend_domain_per_yr", "n_pixels_with_data"]:
                put(f"02_{v}_{p[:5]}_{k}", r[k])
            unit = {"ndvi": 4, "lst": 2, "et": 2}[v]
            eps = "--" if v == "lst" else f"{r.eps_pct:.2f}"        # a relative error of degC depends on the zero point
            rows.append(f"{VN[v]} & {pl} & {r.domain_mean:.{unit}f} & {r.sample_mean:.{unit}f} & {tn(r.bias, unit)} & {eps} & "
                        f"{r.rmse:.{unit}f} & {r.r:.3f} & {r.r_anom:.3f} & {int(r.n_pixels_with_data)} \\\\")
            tu = {"ndvi": 5, "lst": 3, "et": 3}[v]
            trend.append(f"{VN[v]} & {pl} & {tn(r.trend_domain_per_yr, tu)} & {tn(r.trend_sample_per_yr, tu)} \\\\")
    open(os.path.join(TAB, "tab_trends.tex"), "w").write("\n".join(trend))
    open(os.path.join(TAB, "tab_selection.tex"), "w").write("\n".join(rows))
    sel = pd.read_csv(C.out("02_node_selection", "selected_pixels.csv"))
    put("02_sel_mean_ndvi", sel.mean_ndvi.mean())
    put("02_sel_lc_counts", {int(k): int(v) for k, v in sel.lc_mode.value_counts().items()})
    put("02_sel_n_with_et", int((sel.valid_et >= 0.8).sum()))
    put("02_sel_n_with_lst", int((sel.valid_lst >= 0.8).sum()))
    put("02_sel_lon_range", [sel.lon.min(), sel.lon.max()])
    put("02_sel_lat_range", [sel.lat.min(), sel.lat.max()])

    bs = pd.read_csv(C.out("02_node_selection", "benchmark_summary.csv"))
    reps = pd.read_csv(C.out("02_node_selection", "benchmark_replicates.csv"))
    rows = []
    names = {"simple random": "Simple random", "spatially balanced": "Spatially balanced",
             "land-cover stratified": "Land-cover stratified", "NDVI stratified": "NDVI stratified",
             "network randomised": "Random block, random pixel", "same blocks, random pixel": "Same blocks, random pixel",
             "random block, best pixel": "Random block, best pixel"}
    for d, dn in names.items():
        cells = []
        for v in VARS:
            q = bs[(bs.design == d) & (bs.variable == v) & (bs.period == "independent_2013_2024") & (bs.metric == "eps_pct")].iloc[0]
            put(f"02_bench_{d}_{v}_eps_median", q.bench_median)
            put(f"02_bench_{d}_{v}_eps_p05", q.bench_p05)
            put(f"02_bench_{d}_{v}_eps_p95", q.bench_p95)
            put(f"02_bench_{d}_{v}_share_better", q.share_of_replicates_better_than_network)
            if v == "lst":          # absolute error in degC
                x = reps.loc[reps.design == d, "lst|independent_2013_2024|bias"].abs()
                put(f"02_bench_{d}_lst_abs_median", x.median())
                cells.append(f"{x.median():.2f} ({x.quantile(.05):.2f}--{x.quantile(.95):.2f}) & {pct(q.share_of_replicates_better_than_network)}")
            else:
                cells.append(f"{q.bench_median:.2f} ({q.bench_p05:.2f}--{q.bench_p95:.2f}) & {pct(q.share_of_replicates_better_than_network)}")
            qa = bs[(bs.design == d) & (bs.variable == v) & (bs.period == "independent_2013_2024") & (bs.metric == "r_anom")].iloc[0]
            put(f"02_bench_{d}_{v}_ranom_median", qa.bench_median)
            for mt in ["bias", "rmse"]:
                qb = bs[(bs.design == d) & (bs.variable == v) & (bs.period == "independent_2013_2024") & (bs.metric == mt)].iloc[0]
                for st in ["bench_median", "bench_p05", "bench_p95"]:
                    put(f"02_bench_{d}_{v}_{mt}_{st[6:]}", qb[st])
        rows.append(f"{dn} & " + " & ".join(cells) + " \\\\")
    net = []
    for v in VARS:
        q = bs[(bs.design == "simple random") & (bs.variable == v) & (bs.period == "independent_2013_2024") & (bs.metric == "eps_pct")].iloc[0]
        if v == "lst":
            q = bs[(bs.design == "simple random") & (bs.variable == v) & (bs.period == "independent_2013_2024") & (bs.metric == "bias")].iloc[0]
        net.append(f"{abs(q.network_value):.2f} & --")
    rows.insert(0, "Network design & " + " & ".join(net) + " \\\\ \\midrule")
    open(os.path.join(TAB, "tab_benchmarks.tex"), "w").write("\n".join(rows))

    sens = pd.read_csv(C.out("02_node_selection", "sensitivity_rho_block.csv"))
    for v in VARS:
        c = sens[f"{v}|independent_2013_2024|eps_pct"]
        put(f"02_sens_{v}_min", c.min())
        put(f"02_sens_{v}_max", c.max())
        if v == "lst":
            c = sens[f"{v}|independent_2013_2024|bias"].abs()
            put("02_sens_lst_abs_min", c.min())
            put("02_sens_lst_abs_max", c.max())
    put("02_sens_ndvi_n_below5", int((sens["ndvi|independent_2013_2024|eps_pct"] < 5).sum()))
    curve = pd.read_csv(C.out("02_node_selection", "sample_size_curve.csv"))
    col = "ndvi|independent_2013_2024|eps_pct"
    for n in [10, 25, 50, 100, 200]:
        put(f"02_curve_network_n{n}", curve[(curve.design == "network") & (curve.n == n)][col].iloc[0])
        put(f"02_curve_srs_median_n{n}", curve[(curve.design == "simple random") & (curve.n == n)][col].median())
        put(f"02_curve_ndvistrat_median_n{n}", curve[(curve.design == "NDVI stratified") & (curve.n == n)][col].median())
        put(f"02_curve_srs_p90_n{n}", curve[(curve.design == "simple random") & (curve.n == n)][col].quantile(0.9))

    # ------------------------------------------------------------------ step 03
    s3 = json.load(open(C.out("03_state_space", "summary.json")))
    for k, v in s3.items():
        if not isinstance(v, dict):
            put("03_" + k, v)
        else:
            for kk, vv in v.items():
                put(f"03_{k}_{kk}", vv)
    fs = pd.read_csv(C.out("03_state_space", "forecast_summary.csv"))
    fp = pd.read_csv(C.out("03_state_space", "forecast_scores_per_pixel.csv"))
    models = [("persistence", "Persistence"), ("climatology", "Monthly climatology"), ("seasonal naive", "Seasonal naive"),
              ("AR(1)", "AR(1)"), ("climatology + AR(1) anomaly", "Climatology + AR(1) anomaly"),
              ("static VARX (OLS)", "Static VARX"), ("static VARX on anomalies", "Static VARX, anomalies"),
              ("LSS frozen after 2012", "LSS, frozen after 2012"), ("LSS adaptive (online)", "LSS, adaptive"),
              ("LSS adaptive on anomalies", "LSS, adaptive, anomalies")]
    rows = []
    for m, ml in models:
        cells = []
        for v in VARS:
            q = fs[(fs.variable == v) & (fs.model == m)].iloc[0]
            key = m.replace(" ", "_")
            put(f"03_{v}_{key}_rmse", q.rmse_median)
            put(f"03_{v}_{key}_skill", q.skill_median)
            put(f"03_{v}_{key}_share_beats_pers", q.share_beats_persistence)
            put(f"03_{v}_{key}_r_change", q.r_change_median)
            put(f"03_{v}_{key}_mae", q.mae_median)
            dig = {"ndvi": 4, "lst": 2, "et": 2}[v]
            cells.append(f"{q.rmse_median:.{dig}f} & {q.skill_median:.2f}")
        rows.append(f"{ml} & " + " & ".join(cells) + " \\\\")
    open(os.path.join(TAB, "tab_forecast.tex"), "w").write("\n".join(rows))
    piv = fp.pivot_table(index=["pixel", "variable"], columns="model", values="rmse")
    for v in VARS:
        g = piv.xs(v, level="variable")
        put(f"03_{v}_lssanom_beats_climar1_share", float((g["LSS adaptive on anomalies"] < g["climatology + AR(1) anomaly"]).mean()))
        put(f"03_{v}_lss_beats_pers_share", float((g["LSS adaptive (online)"] < g["persistence"]).mean()))
        put(f"03_{v}_lss_beats_frozen_share", float((g["LSS adaptive (online)"] < g["LSS frozen after 2012"]).mean()))
        put(f"03_{v}_lssanom_beats_varxanom_share", float((g["LSS adaptive on anomalies"] < g["static VARX on anomalies"]).mean()))
    sp = pd.read_csv(C.out("03_state_space", "forecast_scored_pairs.csv")).groupby("variable")
    for k in ["test_months", "target_missing", "origin_incomplete", "scored"]:
        for v, x in sp[k].sum().items():
            put(f"03_pairs_{v}_{k}", x)
    syn = pd.read_csv(C.out("03_state_space", "synthetic_detector_summary.csv")).set_index("scenario")
    put("03_syn_detection_rate", syn.loc["break at month 150", "detection_rate"])
    put("03_syn_false_flags_break", syn.loc["break at month 150", "false_flags_per_series"])
    put("03_syn_false_flags_null", syn.loc["null (no break)", "false_flags_per_series"])
    put("03_syn_binseg_detection", syn.loc["break at month 150", "binseg_detection_rate"])
    put("03_syn_binseg_null_n", syn.loc["null (no break)", "binseg_mean_n"])
    rs = pd.read_csv(C.out("03_state_space", "regime_shift_diagnostics.csv"))
    put("03_rs_lc_change_pixels", int((rs.n_lc_changes > 0).sum()))
    put("03_rs_flagyears_matching_lc", int(rs.flag_years_matching_lc_change_pm1.sum()))
    put("03_rs_flagyears_total", int(rs.n_flag_years.sum()))
    put("03_rs_cp_total", int(rs.n_ndvi_changepoints.sum()))
    cp = pd.read_csv(C.out("03_state_space", "varx_coupling_full_record.csv"))
    cpn = cp[cp["from"] != "const"]
    for fm in ["raw", "anomaly"]:
        q = cpn[cpn.form == fm]
        g = q[q.type != "diag"].groupby(["to", "from"]).agg(med=("coef", "median"), sig=("significant", "mean"))
        put(f"03_coupling_{fm}_table", {f"{a}<-{b}": [round(r.med, 3), round(r.sig, 2)] for (a, b), r in g.iterrows()})

    # ------------------------------------------------------------------ step 04
    inp = pd.read_csv(C.out("04_joint_estimation", "input_recovery_summary.csv"))
    for _, r in inp.iterrows():
        key = f"04_{r.experiment.split()[0]}_{str(r.B).split()[0]}_{r.gamma}_{r.input}"
        put(key + "_r", r.r_median)
        put(key + "_share_lt015", r.share_abs_r_lt_015)
        put(key + "_rmse_sd", r.rmse_over_sd_median)
        put(key + "_r_anom", r.r_anom_median)
        put(key + "_skill_clim", r.skill_clim_median)
        put(key + "_share_beats_clim", r.share_beats_clim)
    ob = pd.read_csv(C.out("04_joint_estimation", "observability_summary.csv"))
    for _, r in ob.iterrows():
        key = f"04_obs_{r.B.split()[0]}_{r.gamma}"
        for k in ["full_rank_share", "rank_equals_d_plus_rankB", "sv_min_median", "cond_median", "share_precip_dominates_weak", "share_t2m_dominates_weak"]:
            put(f"{key}_{k}", r[k])
    cal = pd.read_csv(C.out("04_joint_estimation", "calibration_summary.csv"))
    for _, r in cal.iterrows():
        key = f"04_cal_{r.experiment.split()[0]}"
        for k in ["mean_NIS", "mean_dim", "share_NIS_in_95", "max_weight"]:
            put(f"{key}_{k}", r[k])
    rec = pd.read_csv(C.out("04_joint_estimation", "reconstruction_summary.csv"))
    for _, r in rec.iterrows():
        key = f"04_rec_{r.scenario.split()[0]}_{r.variable}_{r.method.split()[0]}"
        put(key + "_r", r.r_median)
        put(key + "_rmse_sd", r.rmse_over_sd_median)
        for k in ["rmse_phys_median", "bias_phys_median", "gain_vs_clim_median", "share_better_than_clim", "n_scored"]:
            put(f"{key}_{k}", r[k])
    # heterogeneity: does blind temperature recovery depend on vegetation or on B?
    ip = pd.read_csv(C.out("04_joint_estimation", "input_recovery_per_pixel.csv"))
    q = ip[(ip.experiment == "E1 blind") & (ip.B == "learned (LSS)") & (ip.gamma == 0.95) & (ip.input == "t2m")].set_index("pixel")
    put("04_blind_t2m_vs_meanNDVI_spearman", q.r_test.corr(sel.mean_ndvi, method="spearman"))
    models3 = np.load(C.out("03_state_space", "models.npy"), allow_pickle=True).item()
    bn = pd.Series({p: np.abs(m["B_end_train"][:, 1]).max() for p, m in models3.items()})
    put("04_blind_t2m_vs_Bt2m_spearman", q.r_test.corr(bn, method="spearman"))

    extra_tables(fp, inp, ob, rec)

    # trace pixel table (appendix)
    tr = pd.read_csv(C.out("01_prepare_data", "trace_pixels.csv"))
    put("trace_old_pixel0_in_domain", bool(tr[(tr.row == 1258) & (tr.col == 1003)].in_domain.iloc[0]))
    t2 = tr[(tr.row != 1258)]
    put("trace_pixel_rowcol", [int(t2.row.iloc[0]), int(t2.col.iloc[0])])
    put("trace_pixel_lonlat", [float(t2.lon.iloc[0]), float(t2.lat.iloc[0])])
    pick = [(2000, 2), (2000, 7), (2012, 1), (2012, 7), (2019, 2), (2019, 3), (2024, 7)]
    rows = []
    for y, m in pick:
        r = t2[(t2.year == y) & (t2.month == m)].iloc[0]

        def f(x, d=2):
            try:
                if float(x) == C.FILL:
                    return "NoData"
                return f"{float(x):.{d}f}"
            except ValueError:
                return "no file"

        def g(x, d=2):
            return "NaN" if pd.isna(x) else f"{x:.{d}f}"
        rows.append(f"{y}-{m:02d} & {f(r.raw_ndvi, 4)} & {g(r.ndvi, 4)} & {f(r.raw_lst)} & {g(r.lst)} & "
                    f"{f(r.raw_et_month)} & {g(r.et_month)} & {r.raw_precip_mm:.1f} & {r.raw_t2m_C:.1f} \\\\")
    open(os.path.join(TAB, "tab_trace.tex"), "w").write("\n".join(rows))

    with open(os.path.join(OUT, "numbers.json"), "w") as fh:
        json.dump(N, fh, indent=1, default=float)
    print(f"{len(N)} numbers written")


def write(name, rows):
    open(os.path.join(TAB, name), "w").write("\n".join(rows))


def extra_tables(fp, inp, ob, rec):
    """Tables added in revision 2."""
    # MAE and correlation of the month-to-month changes
    keep = [("persistence", "Persistence"), ("climatology", "Monthly climatology"),
            ("climatology + AR(1) anomaly", "Climatology + AR(1) anomaly"), ("static VARX on anomalies", "Static VARX, anomalies"),
            ("LSS frozen after 2012", "LSS, frozen after 2012"), ("LSS adaptive (online)", "LSS, adaptive"),
            ("LSS adaptive on anomalies", "LSS, adaptive, anomalies")]
    rows = []
    for m, ml in keep:
        c = []
        for v in VARS:
            q = fp[(fp.model == m) & (fp.variable == v)]
            c.append(f"{q.mae.median():.{ {'ndvi': 4, 'lst': 2, 'et': 2}[v]}f} & " + ("--" if m == "persistence" else f"{q.r_change.median():.2f}"))
        rows.append(f"{ml} & " + " & ".join(c) + " \\\\")
    write("tab_mae.tex", rows)
    # scored pairs
    sp = pd.read_csv(C.out("03_state_space", "forecast_scored_pairs.csv")).groupby("variable").sum()
    npx = fp.groupby("variable").pixel.nunique()
    write("tab_pairs.tex", [f"{VN[v]} & {npx[v]} & {sp.test_months[v]:,} & {sp.target_missing[v]} & {sp.origin_incomplete[v]} & {sp.scored[v]:,} \\\\" for v in VARS])
    # input recovery
    runs = [("E1 blind", "learned (LSS)", "Blind, learned $\\bm{B}$"), ("E2 withheld after 2012", "learned (LSS)", "Withheld after 2012, learned $\\bm{B}$"),
            ("E1 blind", "random (submitted)", "Blind, random $\\bm{B}$"), ("direct regression u~z", "-", "Regression on the states"),
            ("input climatology", "-", "Input climatology")]
    rows = []
    for e, b, l in runs:
        c = []
        for nm in ["precip", "t2m"]:
            q = inp[(inp.experiment == e) & (inp.B == b) & (inp.input == nm)]
            q = (q if b == "-" else q[q.gamma == 0.95]).iloc[0]
            clim = e == "input climatology"
            c.append(f"{tn(q.r_median, 2)} & {100 * q.share_abs_r_lt_015:.0f}\\% & {q.rmse_over_sd_median:.2f} & "
                     + ("--" if clim else tn(q.r_anom_median, 2)) + " & " + ("0" if clim else tn(q.skill_clim_median, 1 if abs(q.skill_clim_median) > 10 else 2)))
        rows.append(f"{l} & " + " & ".join(c) + " \\\\")
    write("tab_inputs.tex", rows)
    # observability: A fixed or changed
    rows = []
    for b, a_, b_ in [("learned (LSS)", "learned", "learned"), ("VARX-B, learned A", "learned", "VARX"),
                      ("random (submitted)", "learned", "random"), ("OLS VARX", "VARX", "VARX")]:
        o = ob[(ob.B == b) & (ob.gamma == 0.95)].iloc[0]
        q = inp[(inp.experiment == "E1 blind") & (inp.B == b) & (inp.gamma == 0.95)].set_index("input")
        rows.append(f"{a_} & {b_} & {o.cond_median:.0f} & {o.sv_min_median:.2f} & {100 * o.share_precip_dominates_weak:.0f}\\% & "
                    f"{100 * o.share_t2m_dominates_weak:.0f}\\% & {tn(q.r_median['precip'], 2)} & {tn(q.r_median['t2m'], 2)} \\\\")
    write("tab_obs.tex", rows)
    # reconstruction in physical units
    rows = []
    lab = {"AKF": "Filter", "climatology": "Climatology", "regression on other states": "Regression", "linear interpolation": "Interpolation"}
    for sc in rec.scenario.unique():
        for v in VARS:
            q = rec[(rec.scenario == sc) & (rec.variable == v)].set_index("method")
            d = {"ndvi": 4, "lst": 2, "et": 2}[v]
            for i, m in enumerate([m for m in lab if m in q.index]):
                w = q.loc[m]
                gain = "--" if m == "climatology" else tn(w.gain_vs_clim_median, d)
                sh = "--" if m == "climatology" else f"{100 * w.share_better_than_clim:.0f}\\%"
                rows.append(f"{sc[:2] if i == 0 else ''} & {VN[v] if i == 0 else ''} & {lab[m]} & {w.r_median:.2f} & {w.rmse_phys_median:.{d}f} & {gain} & {sh} \\\\")
        rows[-1] += " \\midrule" if sc != rec.scenario.unique()[-1] else ""
    write("tab_recon.tex", rows)
    # robustness of the sampling result
    st = pd.read_csv(C.out("10_selection_stability", "stability.csv"))
    for k in ["ndvi_eps_pct", "ndvi_bias", "common_pixels"]:
        for q_ in (0, 0.05, 0.5, 0.95, 1):
            put(f"10_{k}_q{q_}", st[k].quantile(q_))
    put("10_share_bias_positive", (st.ndvi_bias > 0).mean())
    put("10_share_eps_below5", (st.ndvi_eps_pct < 5).mean())
    alt = os.path.join(C.REV_DIR, "outputs_domain2012", "02_node_selection")
    a = pd.read_csv(os.path.join(alt, "benchmark_summary.csv"))
    b = pd.read_csv(C.out("02_node_selection", "benchmark_summary.csv"))
    n2 = {"simple random": "Simple random", "spatially balanced": "Spatially balanced", "land-cover stratified": "Land-cover stratified",
          "NDVI stratified": "NDVI stratified", "network randomised": "Random block, random pixel",
          "random block, best pixel": "Random block, best pixel", "same blocks, random pixel": "Same blocks, random pixel"}

    def g(t, d, k):
        return t[(t.design == d) & (t.variable == "ndvi") & (t.period == "independent_2013_2024") & (t.metric == k)].iloc[0]
    rows = ["Network design" + "".join(f" & {tn(1e3 * g(t, 'simple random', 'bias').network_value, 1)} & {g(t, 'simple random', 'eps_pct').network_value:.1f} & --" for t in (b, a)) + " \\\\ \\midrule"]
    for d, l in n2.items():
        rows.append(l + "".join(f" & {tn(1e3 * g(t, d, 'bias').bench_median + 0.0, 1)} & {g(t, d, 'eps_pct').bench_median:.1f} & {pct(g(t, d, 'eps_pct').share_of_replicates_better_than_network)}" for t in (b, a)) + " \\\\")
    write("tab_domain.tex", [x.replace("$-0.0$", "0.0") for x in rows])
    for d in n2:
        put(f"d2012_{d}_eps", g(a, d, "eps_pct").bench_median)
        put(f"d2012_{d}_share_better", g(a, d, "eps_pct").share_of_replicates_better_than_network)
    put("d2012_network_eps", g(a, "simple random", "eps_pct").network_value)
    # ET definition
    e = pd.read_csv(C.out("07_et_definition", "et_definition.csv"))
    rows = []
    for d, l in [("calendar", "Calendar-month total"), ("median", "Median $\\times$ days/8")]:
        fo = pd.read_csv(os.path.join(C.OUT_DIR if d == "calendar" else os.path.join(C.REV_DIR, "outputs_et_median"), "03_state_space", "forecast_summary.csv")).set_index(["variable", "model"]).skill_median["et"]
        re_ = pd.read_csv(os.path.join(C.OUT_DIR if d == "calendar" else os.path.join(C.REV_DIR, "outputs_et_median"), "04_joint_estimation", "reconstruction_summary.csv"))
        re_ = re_[re_.scenario.str.startswith("S1") & (re_.variable == "et")].set_index("method").r_median
        q = e[(e.definition == d) & (e.period == "2013-2024")].iloc[0]
        rows.append(f"{l} & {q.domain_mean:.2f} & {q.sample_mean:.2f} & {q.eps_pct:.2f} & {q.r_anom:.3f} & {q.trend_domain_per_yr:.3f} & {q.trend_sample_per_yr:.3f} & "
                    f"{fo['climatology']:.2f} & {fo['climatology + AR(1) anomaly']:.2f} & {fo['LSS adaptive on anomalies']:.2f} & {re_['AKF']:.2f} & {re_['climatology']:.2f} \\\\")
    write("tab_etdef.tex", rows)
    z = pd.read_csv(C.out("09_check_valid_zeros", "valid_zeros.csv")).groupby("variable")[["zero", "valid"]].sum()
    for v in z.index:
        put(f"09_zero_pct_{v}", 100 * z.zero[v] / z.valid[v])
    for v, r in json.load(open(C.out("08_check_alignment", "alignment.json"))).items():
        put(f"08_{v}_values", r["values_compared"])


if __name__ == "__main__":
    main()
