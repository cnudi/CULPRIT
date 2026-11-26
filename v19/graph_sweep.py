"""v19: incomplete graphs. Share of missing edges 0-30% on the synthetic linear-Gaussian systems of synth.py's graph
experiment (same seeds, systems and training/calibration data), and a tolerant alibi that ignores the h weakest
alibis outside a candidate: T^(h)_{-i} = (h+1)-th smallest stage-1 score outside i, calibrated jointly on normal
windows exactly like T_{-i} (h = 0 is CULPRIT). With a complete graph the tolerant statistic is as valid as T_{-i}
(it is another fixed function of the restored scores); with missing edges nothing is guaranteed, and this run
measures what it buys. Each missing-edge share draws its graph from its own seed, and every graph sees the same
incidents.
Usage: python3 -I graph_sweep.py CODE_DIR OUT.json [n_seeds]
"""
import json
import os
import sys
import time

import numpy as np

CODE, OUT = sys.argv[1], sys.argv[2]
N_SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
sys.path.insert(0, CODE)
os.environ.setdefault("CULPRIT_OFFICIAL", "0")
import synth  # noqa: E402

D, L, ALPHA = 30, 10, 0.1
FRACS = (0.0, 0.05, 0.1, 0.2, 0.3)
HS = (0, 1, 2)


def t_tol(P, h):
    """(n, d) -> (n, d): the (h+1)-th smallest of P[:, j], j != i."""
    P = np.atleast_2d(P)
    o = np.sort(P, axis=1)
    rank = np.argsort(np.argsort(P, axis=1), axis=1)          # 0 = smallest
    return np.where(rank <= h, o[:, [h + 1]], o[:, [h]])


def pvals(P_cal, p_w, h):
    Tc = np.sort(t_tol(P_cal, h), axis=0)
    Tw = t_tol(p_w[None, :], h)[0]
    cnt = np.array([np.searchsorted(Tc[:, i], Tw[i], side="right") for i in range(len(Tw))])
    return (1 + cnt) / (P_cal.shape[0] + 1)


acc = {(f, h): dict(cov=[], size=[], a2=[]) for f in FRACS for h in HS}
t0 = time.time()
for seed in range(N_SEEDS):
    rng = np.random.default_rng(700 + seed)
    sysm = synth.make_system(D, rng)
    X = synth.simulate_lin_fast(sysm, 200 + 3000 + 1000 + 4000, rng)[200:]
    X_tr, X_cal = X[:3000], X[4000:]
    P_true = sysm["parents"]
    graphs, scorers = {}, {}
    for f in FRACS:
        g = P_true if f == 0 else synth.perturb_graph(P_true, np.random.default_rng(7700 + 100 * seed + int(100 * f)),
                                                      frac_missing=f)[0]
        graphs[f] = g
        scorers[f] = synth.Scorer(sysm, X_tr, X_cal, g, "lin", L)
    erng = np.random.default_rng(17000 + seed)
    for _ in range(200):
        ivs = synth.random_incident(sysm, erng, L)
        pre, win = synth.run_incident(sysm, erng, L, "lin", "gauss", 0.0, ivs)
        r = ivs[0]["root"]
        for f in FRACS:
            pc, _ = scorers[f].window(pre, win)
            a2 = synth.a2_holds(P_true, graphs[f], [r])
            for h in HS:
                C = pvals(scorers[f].P_cal, pc, h) > ALPHA
                a = acc[(f, h)]
                a["cov"].append(bool(C[r]))
                a["size"].append(int(C.sum()))
                a["a2"].append(bool(a2))
    print("seed %d done %.0fs" % (seed, time.time() - t0), flush=True)

res = {}
for (f, h), a in acc.items():
    cov, sz, a2 = np.array(a["cov"]), np.array(a["size"]), np.array(a["a2"])
    res.setdefault(str(f), {})[str(h)] = dict(
        cov=float(cov.mean()), size=float(sz[sz > 0].mean()) if (sz > 0).any() else None, Esize=float(sz.mean()),
        empty=float((sz == 0).mean()), gamma=float(1 - a2.mean()),
        cov_a2_holds=float(cov[a2].mean()) if a2.any() else None,
        cov_a2_fails=float(cov[~a2].mean()) if (~a2).any() else None)
json.dump(res, open(OUT, "w"), indent=1)
for f in FRACS:
    for h in HS:
        v = res[str(f)][str(h)]
        print("missing %.2f h=%d  gamma %.2f cov %.3f (holds %s, fails %s) |C| %s empty %.3f" % (
            f, h, v["gamma"], v["cov"], "%.3f" % v["cov_a2_holds"] if v["cov_a2_holds"] is not None else "-",
            "%.3f" % v["cov_a2_fails"] if v["cov_a2_fails"] is not None else "-",
            "%.1f" % v["size"] if v["size"] else "-", v["empty"]))
print("wrote", OUT)
