"""Step 10: how much does the network design change when the domain changes a little?

The mask built from 2000-2012 data has 353 pixels fewer than the full-record mask. Here 353 randomly chosen
pixels (0.007 % of the domain) are removed 200 times, the network design is repeated and its error in 2013-2024
is compared with the domain mean. For comparison NDVI-stratified samples are in 02_node_selection.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import json
from multiprocessing import Pool

import numpy as np
import pandas as pd

import config as C

_s2 = C.load_step("02_node_selection")
STEP = "10_selection_stability"
R, N_DROP, B, RHO, N_SEL = 200, 353, 32, 0.7, 50
G = {}


def one(r):
    drop = np.random.default_rng([C.SEED, 10, r]).choice(G["inv"].size, N_DROP, replace=False)
    sums, nval, cnt = G["sums"].copy(), G["nval"].copy(), G["cnt"].copy()
    x = G["x"][drop].astype(float)
    ok = np.isfinite(x)
    np.subtract.at(sums, G["inv"][drop], np.where(ok, x, 0))
    np.subtract.at(nval, G["inv"][drop], ok)
    np.subtract.at(cnt, G["inv"][drop], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ts = sums / nval
    keep = np.nonzero(cnt >= _s2.MIN_BLOCK_FILL * B * B)[0]
    ts = pd.DataFrame(ts[keep].T).interpolate(limit_direction="both").values.T
    cent, _ = _s2.eigen_centrality(ts, RHO)
    lab = _s2.quantile_intervals(cent, N_SEL)
    gone, sel = set(drop.tolist()), []
    for k in range(N_SEL):
        m = np.nonzero(lab == k)[0]
        if m.size:
            j = m[np.argmin(np.abs(cent[m] - cent[m].mean()))]
            pix = np.array([p for p in G["pix"][keep[j]] if p not in gone])
            sel.append(_s2.representative_pixel(pix, G["x"], ts[j]))
    sel = np.array(sel)
    out = {"rep": r, "common_pixels": len(set(sel.tolist()) & G["main"])}
    for v in _s2.VARS:
        m = _s2.metrics(_s2.sample_mean(G["cubes"][v], sel, G["w"]), G["D"][v], G["months"], G["test"])
        out.update({f"{v}_eps_pct": m["eps_pct"], f"{v}_bias": m["bias"], f"{v}_r_anom": m["r_anom"]})
    return out


def main():
    dom = dict(np.load(C.out("01_prepare_data", "domain.npz")))
    dates = pd.read_csv(C.out("01_prepare_data", "dates.csv"))
    G["cubes"] = {v: np.load(C.out("01_prepare_data", f"{v}.npy"), mmap_mode="r") for v in _s2.VARS}
    ntr = int((dates.year <= C.TRAIN_END[0]).sum())
    G["x"] = np.asarray(G["cubes"]["ndvi"][:, :ntr])
    bidx, _ = _s2.block_index(dom, B)
    ids, G["inv"], G["cnt"] = np.unique(bidx, return_inverse=True, return_counts=True)
    G["sums"], G["nval"] = np.zeros((ids.size, ntr)), np.zeros((ids.size, ntr))
    for t in range(ntr):
        ok = np.isfinite(G["x"][:, t])
        G["sums"][:, t] = np.bincount(G["inv"][ok], G["x"][ok, t], ids.size)
        G["nval"][:, t] = np.bincount(G["inv"][ok], minlength=ids.size)
    G["pix"] = np.split(np.argsort(G["inv"], kind="stable"), np.cumsum(G["cnt"])[:-1])
    G["w"], G["months"], G["test"] = dom["w_area"], dates.month.values, (dates.year > C.TRAIN_END[0]).values
    ser = pd.read_csv(C.out("02_node_selection", "domain_mean_series.csv"))
    G["D"] = {v: ser[f"domain_{v}"].values for v in _s2.VARS}
    G["main"] = set(pd.read_csv(C.out("02_node_selection", "selected_pixels.csv")).domain_idx.tolist())
    with Pool(8) as p:
        d = pd.DataFrame(p.map(one, range(R), chunksize=1))
    d.to_csv(C.out(STEP, "stability.csv"), index=False)
    q = d.drop(columns="rep").quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    print(q.T.round(4).to_string())
    s = {"replicates": R, "dropped_pixels": N_DROP, "share_ndvi_bias_positive": float((d.ndvi_bias > 0).mean()),
         "share_ndvi_eps_below_5": float((d.ndvi_eps_pct < 5).mean()), "ndvi_eps_min": d.ndvi_eps_pct.min(),
         "ndvi_eps_max": d.ndvi_eps_pct.max()}
    json.dump(s, open(C.out(STEP, "summary.json"), "w"), indent=2)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
