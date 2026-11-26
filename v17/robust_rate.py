"""E3a (v17): how coverage with fitted models depends on the training length N and the window length L, with
and without the support rule, for well-specified (linear) and misspecified (saturating, fit linear) mechanisms.

Theory (v17, Theorem 2): with the support rule, the excess miscoverage is at most sqrt(L * sum_j eta_j^2) where eta_j
is component j's in-box model error in innovation units; without the rule no in-box accuracy suffices (Prop. 3).
For each run we also report the measured in-box error eta_j (max and RMS over the calibration steps, fitted mean
minus true conditional mean, divided by the innovation scale) so the bound can be put next to the coverage.

Calibration size is held at about N_CAL windows for every L (calibration span = N_CAL * (L + gap)).
Usage: python3 -I robust_rate.py CODE_DIR OUT.json [seeds] [n_test]
"""
import json
import math
import sys
import time

import numpy as np

CODE, OUT = sys.argv[1], sys.argv[2]
SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
N_TEST = int(sys.argv[4]) if len(sys.argv) > 4 else 200
sys.path.insert(0, CODE)
import synth                                                    # noqa: E402
from culprit_core import alibi_pvalues_singletons, design, lagged  # noqa: E402

ALPHA, D, GAP, N_CAL = 0.1, 30, 10, 200


def inbox_error(sysm, X, models, gkind):
    """Per component: max and RMS of |fitted mean - true mean| / s_j over the steps of X (normal data)."""
    prev = lagged(X)
    X1, P1 = X[1:], prev[1:]
    emax, erms = [], []
    for j in range(sysm["d"]):
        beta, s, _ = models[j]
        fit = design(X1, P1, j, sysm["parents"], "lin") @ beta
        true = sysm["a"][j] * P1[:, j] + sum(sysm["W"][j, p] * (X1[:, p] if gkind == "lin" else 2 * np.tanh(X1[:, p] / 2))
                                              for p in sysm["parents"][j])
        dlt = np.abs(fit - true) / sysm["s"][j]
        emax.append(float(dlt.max()))
        erms.append(float(np.sqrt(np.mean(dlt ** 2))))
    return np.array(emax), np.array(erms)


def run(seed, N, L, gkind, support):
    rng = np.random.default_rng(seed)
    sysm = synth.make_system(D, rng)
    T_cal = N_CAL * (L + GAP) + L + 1
    if gkind == "lin":
        X = synth.simulate_lin_fast(sysm, 200 + N + T_cal, rng)[200:]
    else:
        X = synth.simulate(sysm, 200 + N + T_cal, rng, gkind, "gauss", 0.0)[200:]
    X_tr, X_cal = X[:N], X[N:]
    sc = synth.Scorer(sysm, X_tr, X_cal, sysm["parents"], "lin", L, gap=GAP, support=support)
    emax, erms = inbox_error(sysm, X_cal, sc.models, gkind)
    trng = np.random.default_rng(5000 + seed)
    cov, size, kinds = [], [], []
    for _ in range(N_TEST):
        ivs = synth.random_incident(sysm, trng, L)
        pre, win = synth.run_incident(sysm, trng, L, gkind, "gauss", 0.0, ivs)
        pc, _ = sc.window(pre, win)
        p = alibi_pvalues_singletons(sc.P_cal, pc)
        C = np.where(p > ALPHA)[0]
        cov.append(ivs[0]["root"] in C)
        size.append(len(C))
        kinds.append(ivs[0]["kind"])
    return dict(cov=cov, size=size, kinds=kinds, n_cal=int(sc.P_cal.shape[0]),
                eta_max_sum2=float((emax ** 2).sum()), eta_rms_sum2=float((erms ** 2).sum()),
                eta_max_mean=float(emax.mean()), eta_rms_mean=float(erms.mean()))


def summarize(runs, L):
    cov = np.concatenate([r["cov"] for r in runs]).astype(float)
    size = np.concatenate([r["size"] for r in runs]).astype(float)
    kinds = np.concatenate([r["kinds"] for r in runs])
    e2 = float(np.mean([r["eta_max_sum2"] for r in runs]))
    e2r = float(np.mean([r["eta_rms_sum2"] for r in runs]))
    return dict(cov=float(cov.mean()), se=float(cov.std() / math.sqrt(len(cov))), size=float(size.mean()),
                empty=float((size == 0).mean()), n=int(len(cov)),
                cov_by_kind={k: float(cov[kinds == k].mean()) for k in sorted(set(kinds))},
                eta_max_sum2=e2, eta_rms_sum2=e2r, bound_max=float(math.sqrt(L * e2)), bound_rms=float(math.sqrt(L * e2r)),
                eta_max_mean=float(np.mean([r["eta_max_mean"] for r in runs])),
                n_cal=int(np.mean([r["n_cal"] for r in runs])))


grid = [("N", N, 20) for N in (250, 500, 1000, 2000, 4000, 8000)] + [("L", 3000, L) for L in (5, 10, 20, 40, 80)]
res = dict(alpha=ALPHA, d=D, seeds=SEEDS, n_test=N_TEST, n_cal_target=N_CAL, rows=[])
t0 = time.time()
for sweep, N, L in grid:
    for gkind in ("lin", "sat"):
        for support in (True, False):
            runs = [run(s, N, L, gkind, support) for s in range(SEEDS)]
            row = dict(sweep=sweep, N=N, L=L, mech=gkind, support=support, **summarize(runs, L))
            res["rows"].append(row)
            print(sweep, N, L, gkind, "rule" if support else "norule", round(row["cov"], 3), round(row["size"], 2),
                  "eta2=%.3g" % row["eta_max_sum2"], "%.0fs" % (time.time() - t0), flush=True)
            json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
