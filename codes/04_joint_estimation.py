"""Step 4: joint state-input estimation with an augmented Kalman filter (revision).

Consistent model: the state block of the augmented transition matrix is exactly the fitted
discrete-time model of step 3,  z(k+1) = A z(k) + B u(k),  with A and B LEARNED in step 3
(values at the end of the training period, Dec 2012). The submitted version used I + A for
fitting but A in the filter, and a random, never-updated B.

Augmented system   X = [z; u],   X(k+1) = [[A, B], [0, gamma I]] X(k) + w,   y = H X + v
    blind mode      H = [I 0]   (inputs never measured)
    informed mode   H = I       (ERA5-Land enters as a measurement)
Noise (standardised units; all values below are VARIANCES / covariance matrices)
    Q_z  = covariance of the one-step residuals of the step-3 model in the training period minus R
           (floored at 0.01 I)
    Q_u  = (1 - gamma^2) I for gamma < 1, so that the standardised input is a unit-variance AR(1);
           0.05 I for gamma = 1 (random walk)
    R_z  = 0.1^2 I (state measurement),  R_u = 0.15^2 I (input measurement, informed mode)
    ensemble J = 10: model j multiplies Q and R by factors drawn log-uniformly from [0.5, 2]
    (centred on the nominal values); weights = softmax of the training-period log-likelihood

Experiments (evaluation always on the independent period Jan 2013 - Dec 2024)
    E1 blind           inputs never measured
    E2 withheld        inputs measured Feb 2000 - Dec 2012, withheld Jan 2013 - Dec 2024
    E3 assimilation    inputs measured throughout (data assimilation; NOT a recovery test)
    baselines for the input: training climatology of the input; direct regression u ~ z (OLS on
    2000-2012, applied to 2013-2024)
Sensitivity: B in {learned (LSS), OLS VARX, random N(0, 0.05^2) as submitted}; gamma in {0.8, 0.95, 1}
Diagnostics: rank, singular values and condition number of the observability matrix, input loading of
the two weakest right singular vectors, NIS calibration (mean NIS vs dimension, share inside the
95 % chi-square interval)
Missing-state reconstruction (pixels with NDVI, LST and ET):
    S1 one state variable withheld for the whole test period (observed in training)
    S2 30 % of test months missing for all state variables at random
    baselines: training climatology; OLS regression on the other two variables (S1); linear
    interpolation in time (S2)

Outputs: outputs/04_joint_estimation/
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as C
_ss = C.load_step("03_state_space")
load_pixels, prepare, VARS, UNITS = _ss.load_pixels, _ss.prepare, _ss.VARS, _ss.UNITS

warnings.filterwarnings("ignore", category=RuntimeWarning)
STEP = "04_joint_estimation"
J = 10
R_Z = 0.1 ** 2
R_U = 0.15 ** 2
P0 = 10.0
GAMMAS = [0.8, 0.95, 1.0]
INPUTS = ["precip", "t2m"]


# ============================================================================ filter
def augmented(A, B, gamma):
    d = A.shape[0]
    Aa = np.zeros((d + 2, d + 2))
    Aa[:d, :d], Aa[:d, d:] = A, B
    Aa[d:, d:] = gamma * np.eye(2)
    return Aa


def kalman(Aa, Q, Rdiag, Y, obs_mask, x0, P0_):
    """Linear KF with per-step observation subsets. Y (T, n), obs_mask (T, n) bool.
    Returns filtered means (T, n), variances (T, n), log-lik per step, NIS per step, dims."""
    T, n = Y.shape
    x, P = x0.copy(), P0_.copy()
    xs, vs = np.zeros((T, n)), np.zeros((T, n))
    ll, nis, dims = np.zeros(T), np.full(T, np.nan), np.zeros(T, int)
    for k in range(T):
        if k > 0:
            x = Aa @ x
            P = Aa @ P @ Aa.T + Q
        o = obs_mask[k] & np.isfinite(Y[k])
        if o.any():
            H = np.eye(n)[o]
            S = H @ P @ H.T + np.diag(Rdiag[o])
            nu = Y[k, o] - H @ x
            Si = np.linalg.inv(S)
            K = P @ H.T @ Si
            x = x + K @ nu
            P = (np.eye(n) - K @ H) @ P
            P = 0.5 * (P + P.T)
            q = float(nu @ Si @ nu)
            sign, logdet = np.linalg.slogdet(S)
            ll[k] = -0.5 * (q + logdet + o.sum() * np.log(2 * np.pi))
            nis[k], dims[k] = q, o.sum()
        xs[k], vs[k] = x, np.diag(P)
    return xs, vs, ll, nis, dims


def member_rng(p):
    """Same ten noise factors in every experiment of a pixel, so experiments differ only in their design."""
    return np.random.default_rng([C.SEED, p])


def ensemble(Aa, Qn, Rn, Y, obs, train, rng):
    n = Y.shape[1]
    x0 = np.where(np.isfinite(Y[0]) & obs[0], Y[0], 0.0)
    runs = []
    for j in range(J):
        fq, fr = np.exp(rng.uniform(np.log(0.5), np.log(2), 2))
        xs, vs, ll, nis, dims = kalman(Aa, Qn * fq, Rn * fr, Y, obs, x0, P0 * np.eye(n))
        runs.append((xs, vs, ll[train].sum(), nis, dims))
    lls = np.array([r[2] for r in runs])
    w = np.exp(lls - lls.max())
    w /= w.sum()
    xs = sum(wi * r[0] for wi, r in zip(w, runs))
    vs = sum(wi * (r[1] + (r[0] - xs) ** 2) for wi, r in zip(w, runs))
    best = int(np.argmax(w))
    return xs, vs, w, runs[best][3], runs[best][4]


def observability(Aa, d):
    n = Aa.shape[0]
    H = np.eye(n)[:d]
    O = np.vstack([H @ np.linalg.matrix_power(Aa, i) for i in range(n)])
    U_, s, Vt = np.linalg.svd(O)
    rank = int((s > s[0] * 1e-10).sum())
    load_p = np.abs(Vt[-2:, d]).max()     # loading of precipitation on the two weakest directions
    load_t = np.abs(Vt[-2:, d + 1]).max()
    rank_B = int(np.linalg.matrix_rank(Aa[:d, d:], tol=1e-10))      # theory: rank(O) = d + rank(B) for C = gamma I
    return {"rank": rank, "n": n, "rank_B": rank_B, "sv_min": s[-1], "sv_2nd_min": s[-2], "sv_max": s[0],
            "condition_number": s[0] / s[-1] if s[-1] > 0 else np.inf,
            "precip_loading_weak2": load_p, "t2m_loading_weak2": load_t}


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1] if ok.sum() > 3 and np.std(a[ok]) > 0 else np.nan


def rmse(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return np.sqrt(np.mean((a[ok] - b[ok]) ** 2))


def anomaly_scores(est, u, clim):
    """Skill beyond the training climatology: correlation of the anomalies and 1 - MSE / MSE(climatology)."""
    ok = np.isfinite(est) & np.isfinite(u)
    return {"r_anom": corr(est - clim, u - clim),
            "skill_vs_climatology": 1 - np.mean((est[ok] - u[ok]) ** 2) / np.mean((clim[ok] - u[ok]) ** 2)}


def recon_scores(ests, truth, scored, sd):
    """Scores of all methods on the same months; truth holds observed values only (gaps are NaN)."""
    ok = scored & np.isfinite(truth) & np.all([np.isfinite(e) for e in ests.values()], axis=0)
    return [{"method": k, "n_scored": int(ok.sum()), "r": corr(e[ok], truth[ok]), "rmse_phys": rmse(e[ok], truth[ok]) * sd,
             "bias_phys": np.mean(e[ok] - truth[ok]) * sd, "sd_phys": np.std(truth[ok]) * sd} for k, e in ests.items()]


# ============================================================================ main
def main():
    t0 = time.time()
    sel, dates, X, U_all = load_pixels()
    models = np.load(C.out("03_state_space", "models.npy"), allow_pickle=True).item()
    months = dates.month.values
    ym = dates.year.values * 100 + months
    train = ym <= C.TRAIN_END[0] * 100 + C.TRAIN_END[1]
    test = ~train
    T = len(dates)
    Pn = len(sel)

    rows, obs_rows, cal_rows, recon_rows = [], [], [], []
    for p in range(Pn):
        use, Z, U, mu, sd = prepare(X[p], U_all[p], train)
        m = models[p]
        d = len(use)
        u_sd = m["u_sd"]
        # nominal Q_z from training residuals of the consistent model
        res = []
        for k in range(T - 1):
            if train[k + 1] and np.all(np.isfinite(Z[k])) and np.all(np.isfinite(Z[k + 1])):
                res.append(Z[k + 1] - m["A_end_train"] @ Z[k] - m["B_end_train"] @ U[k])
        Qz = np.cov(np.array(res).T) - R_Z * np.eye(d)
        w_, V_ = np.linalg.eigh(Qz)
        Qz = V_ @ np.diag(np.maximum(w_, 0.01)) @ V_.T

        rB = np.random.default_rng(C.SEED + p)
        Bset = {"learned (LSS)": (m["A_end_train"], m["B_end_train"]),
                "OLS VARX": (m["A_varx"], m["B_varx"]),
                "VARX-B, learned A": (m["A_end_train"], m["B_varx"]),      # isolates B (A held fixed)
                "random (submitted)": (m["A_end_train"], rB.normal(0, 0.05, (d, 2)))}
        Y = np.hstack([Z, U])
        clim_u = np.zeros_like(U)
        for mo in range(1, 13):
            clim_u[months == mo] = U[(months == mo) & train].mean(0)
        okr = train & np.all(np.isfinite(Z), 1)
        Xr = np.c_[Z[okr], np.ones(okr.sum())]
        coef = np.linalg.lstsq(Xr, U[okr], rcond=None)[0]
        okz = np.all(np.isfinite(Z), 1)
        u_reg = np.full_like(U, np.nan)
        u_reg[okz] = np.c_[Z[okz], np.ones(okz.sum())] @ coef
        for j, nm in enumerate(INPUTS):
            for bname, ub in [("input climatology", clim_u), ("direct regression u~z", u_reg)]:
                rows.append({"pixel": p, "B": "-", "gamma": np.nan, "experiment": bname, "input": nm,
                             "r_test": corr(ub[test, j], U[test, j]),
                             **anomaly_scores(ub[test, j], U[test, j], clim_u[test, j]),
                             "rmse_test_phys": rmse(ub[test, j], U[test, j]) * u_sd[j],
                             "sd_test_phys": np.std(U[test, j]) * u_sd[j]})

        for bname, (A, B) in Bset.items():
            for g in GAMMAS:
                Aa = augmented(A, B, g)
                qu = (1 - g ** 2) if g < 1 else 0.05
                Qn = np.zeros((d + 2, d + 2))
                Qn[:d, :d], Qn[d:, d:] = Qz, qu * np.eye(2)
                Rn = np.r_[np.full(d, R_Z), np.full(2, R_U)]
                ob = observability(Aa, d)
                obs_rows.append({"pixel": p, "B": bname, "gamma": g, "d": d, **ob})
                exps = {"E1 blind": np.c_[np.ones((T, d), bool), np.zeros((T, 2), bool)],
                        "E2 withheld after 2012": np.c_[np.ones((T, d), bool), np.repeat(train[:, None], 2, 1)],
                        "E3 assimilation (inputs observed)": np.ones((T, d + 2), bool)}
                for ename, obs in exps.items():
                    xs, vs, wts, nis, dims = ensemble(Aa, Qn, Rn, Y, obs, train, member_rng(p))
                    for j, nm in enumerate(INPUTS):
                        rows.append({"pixel": p, "B": bname, "gamma": g, "experiment": ename, "input": nm,
                                     "r_test": corr(xs[test, d + j], U[test, j]),
                                     **anomaly_scores(xs[test, d + j], U[test, j], clim_u[test, j]),
                                     "rmse_test_phys": rmse(xs[test, d + j], U[test, j]) * u_sd[j],
                                     "sd_test_phys": np.std(U[test, j]) * u_sd[j]})
                    if bname == "learned (LSS)" and g == 0.95:
                        st_rmse = [rmse(xs[test, i], Z[test, i]) * sd[i] for i in range(d)]
                        ok = np.isfinite(nis) & test
                        lo, hi = stats.chi2.ppf(0.025, dims[ok]), stats.chi2.ppf(0.975, dims[ok])
                        cal_rows.append({"pixel": p, "experiment": ename,
                                         "mean_NIS": np.mean(nis[ok]), "mean_dim": np.mean(dims[ok]),
                                         "share_NIS_in_95": np.mean((nis[ok] >= lo) & (nis[ok] <= hi)),
                                         "max_weight": wts.max(),
                                         **{f"state_rmse_{VARS[use[i]]}": st_rmse[i] for i in range(d)}})

        # ------------------------------------------------ missing-state reconstruction (consistent model)
        if d == 3:
            A, B = m["A_end_train"], m["B_end_train"]
            Aa = augmented(A, B, 0.95)
            Qn = np.zeros((5, 5))
            Qn[:3, :3], Qn[3:, 3:] = Qz, (1 - 0.95 ** 2) * np.eye(2)
            Rn = np.r_[np.full(3, R_Z), np.full(2, R_U)]
            zclim = np.zeros_like(Z)
            for mo in range(1, 13):
                zclim[months == mo] = np.nanmean(Z[(months == mo) & train], 0)
            for i in range(3):
                obs = np.ones((T, 5), bool)          # climate observed (ERA5 available operationally)
                obs[test, i] = False
                xs, _, _, _, _ = ensemble(Aa, Qn, Rn, Y, obs, train, member_rng(p))
                others = [o for o in range(3) if o != i]
                okr = train & np.all(np.isfinite(Z), 1)
                cf = np.linalg.lstsq(np.c_[Z[okr][:, others], np.ones(okr.sum())], Z[okr, i], rcond=None)[0]
                reg = np.c_[Z[:, others], np.ones(T)] @ cf
                for sc in recon_scores({"AKF": xs[:, i], "climatology": zclim[:, i], "regression on other states": reg},
                                       Z[:, i], test, sd[i]):
                    recon_rows.append({"pixel": p, "scenario": "S1 variable withheld 2013-2024", "variable": VARS[i], **sc})
            # the mask is drawn on the observed series, before any interpolation
            miss = test & (np.random.default_rng([C.SEED, p, 1]).random(T) < 0.3)
            obs = np.ones((T, 5), bool)
            obs[miss, :3] = False
            xs, _, _, _, _ = ensemble(Aa, Qn, Rn, Y, obs, train, member_rng(p))
            for i in range(3):
                zi = Z[:, i].copy()
                zi[miss] = np.nan
                lin = pd.Series(zi).interpolate(limit_direction="both").values
                for sc in recon_scores({"AKF": xs[:, i], "climatology": zclim[:, i], "linear interpolation": lin},
                                       Z[:, i], miss, sd[i]):
                    recon_rows.append({"pixel": p, "scenario": "S2 30% months missing", "variable": VARS[i], **sc})
        if p % 10 == 0:
            print(f"  pixel {p} done {time.time()-t0:.0f}s", flush=True)

    inp = pd.DataFrame(rows)
    obsd = pd.DataFrame(obs_rows)
    cal = pd.DataFrame(cal_rows)
    rec = pd.DataFrame(recon_rows)
    inp.to_csv(C.out(STEP, "input_recovery_per_pixel.csv"), index=False)
    obsd.to_csv(C.out(STEP, "observability_per_pixel.csv"), index=False)
    cal.to_csv(C.out(STEP, "calibration_per_pixel.csv"), index=False)

    inp["rmse_over_sd"] = inp.rmse_test_phys / inp.sd_test_phys
    s_inp = inp.groupby(["experiment", "B", "gamma", "input"], dropna=False).agg(
        r_anom_median=("r_anom", "median"), skill_clim_median=("skill_vs_climatology", "median"),
        share_beats_clim=("skill_vs_climatology", lambda x: (x > 0).mean()), r_mean=("r_test", "mean"), r_median=("r_test", "median"), r_sd=("r_test", "std"),
        share_abs_r_lt_015=("r_test", lambda x: (x.abs() < 0.15).mean()),
        rmse_over_sd_median=("rmse_over_sd", "median"), n=("pixel", "nunique")).reset_index()
    s_inp.to_csv(C.out(STEP, "input_recovery_summary.csv"), index=False)
    s_obs = obsd.groupby(["B", "gamma"]).agg(
        rank_equals_d_plus_rankB=("rank", lambda x: (x == obsd.loc[x.index, "d"] + obsd.loc[x.index, "rank_B"]).mean()),
        full_rank_share=("rank", lambda x: (x == obsd.loc[x.index, "n"]).mean()),
        sv_min_median=("sv_min", "median"), cond_median=("condition_number", "median"),
        cond_max=("condition_number", "max"),
        share_precip_dominates_weak=("precip_loading_weak2", lambda x: (x > 0.5).mean()),
        share_t2m_dominates_weak=("t2m_loading_weak2", lambda x: (x > 0.5).mean())).reset_index()
    s_obs.to_csv(C.out(STEP, "observability_summary.csv"), index=False)
    s_cal = cal.groupby("experiment").agg(mean_NIS=("mean_NIS", "median"), mean_dim=("mean_dim", "median"),
                                          share_NIS_in_95=("share_NIS_in_95", "median"),
                                          max_weight=("max_weight", "median")).reset_index()
    s_cal.to_csv(C.out(STEP, "calibration_summary.csv"), index=False)
    rec["rmse_over_sd"] = rec.rmse_phys / rec.sd_phys
    cl = rec[rec.method == "climatology"].set_index(["pixel", "scenario", "variable"]).rmse_phys
    rec["rmse_gain_vs_clim"] = cl.reindex(pd.MultiIndex.from_frame(rec[["pixel", "scenario", "variable"]])).values - rec.rmse_phys
    rec.to_csv(C.out(STEP, "reconstruction_per_pixel.csv"), index=False)
    s_rec = rec.groupby(["scenario", "variable", "method"]).agg(
        r_median=("r", "median"), rmse_over_sd_median=("rmse_over_sd", "median"),
        rmse_phys_median=("rmse_phys", "median"), bias_phys_median=("bias_phys", "median"),
        gain_vs_clim_median=("rmse_gain_vs_clim", "median"), share_better_than_clim=("rmse_gain_vs_clim", lambda x: (x > 0).mean()),
        n_scored=("n_scored", "sum"), n=("pixel", "nunique")).reset_index()
    s_rec.to_csv(C.out(STEP, "reconstruction_summary.csv"), index=False)

    pd.set_option("display.width", 200)
    print(s_inp[(s_inp.gamma.isna()) | ((s_inp.B == "learned (LSS)") & (s_inp.gamma == 0.95))].round(3))
    print(s_obs.round(3))
    print(s_cal.round(3))
    print(s_rec.round(3))
    make_figures(inp, obsd, rec)
    with open(C.out(STEP, "run_info.json"), "w") as f:
        json.dump({"seed": C.SEED, "J": J, "R_z": R_Z, "R_u": R_U, "gammas": GAMMAS,
                   "runtime_s": time.time() - t0}, f, indent=2)


def make_figures(inp, obsd, rec):
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    order = [("E1 blind", "learned (LSS)"), ("E1 blind", "random (submitted)"),
             ("E2 withheld after 2012", "learned (LSS)"), ("direct regression u~z", "-"),
             ("input climatology", "-"), ("E3 assimilation (inputs observed)", "learned (LSS)")]
    labels = ["blind\nlearned B", "blind\nrandom B", "withheld 2013-24\nlearned B", "direct\nregression",
              "input\nclimatology", "assimilation\n(reference)"]
    for j, nm in enumerate(INPUTS):
        data = []
        for e, b in order:
            q = inp[(inp.experiment == e) & (inp.B == b) & (inp.input == nm)]
            if b != "-":
                q = q[q.gamma == 0.95]
            data.append(q.r_test.dropna().values)
        bp = ax[j].boxplot(data, patch_artist=True, showfliers=False)
        for i, bx in enumerate(bp["boxes"]):
            bx.set_facecolor(cmap(i))
            bx.set_alpha(0.6)
        ax[j].set_xticks(range(1, len(order) + 1))
        ax[j].set_xticklabels(labels, fontsize=7)
        ax[j].axhline(0, color="k", lw=0.8)
        ax[j].axhspan(-0.15, 0.15, color="grey", alpha=0.15)
        ax[j].set_ylabel("correlation with ERA5-Land, 2013-2024")
        ax[j].set_title({"precip": "Precipitation", "t2m": "Air temperature"}[nm])
    fig.savefig(C.out(STEP, "fig_input_recovery.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for j, sc in enumerate(rec.scenario.unique()):
        q = rec[rec.scenario == sc]
        meths = list(q.method.unique())
        width = 0.8 / len(meths)
        for i, mth in enumerate(meths):
            vals = [q[(q.variable == v) & (q.method == mth)].r.dropna().values for v in VARS]
            pos = np.arange(3) + i * width
            bp = ax[j].boxplot(vals, positions=pos, widths=width * 0.9, patch_artist=True, showfliers=False)
            for bx in bp["boxes"]:
                bx.set_facecolor(cmap(i))
                bx.set_alpha(0.6)
            ax[j].plot([], [], "s", color=cmap(i), label=mth)
        ax[j].set_xticks(np.arange(3) + 0.4 - width / 2)
        ax[j].set_xticklabels([v.upper() for v in VARS])
        ax[j].set_ylabel("correlation with withheld observations")
        ax[j].set_title(sc)
        ax[j].legend(fontsize=7)
        ax[j].axhline(0, color="k", lw=0.8)
    fig.savefig(C.out(STEP, "fig_reconstruction.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
