"""E3c (v17): the support rule is necessary (separation) and sufficient (Theorem 2) for coverage with fitted models.

Mechanisms are linear inside each parent's normal operating range and flatten beyond it (slope 0.2 past b_p, a
valve or queue at capacity): g_p(x) = x for |x| <= b_p, sign(x) (b_p + 0.2 (|x| - b_p)) beyond. b_p is 1.05 times
the largest |x_p| in 10^6 steps of normal operation, so normal data never reach the kink and a linear model is exact
on the training box for every N (in-box error -> 0 as N grows). Incidents push parents past b_p, where the linear
model is wrong. Theorem 2: with the rule, excess miscoverage <= sqrt(L sum_j eta_j^2) -> 0; Proposition 3: without
it, coverage stays below 1 - alpha however large N is.

Reported per (N, rule): coverage, set size, the share of incidents in which some parent passed its kink, and the
measured model error eta (RMS over unmasked steps of the test windows, in innovation units) with sqrt(L sum eta^2).

Usage: python3 -I robust_sep.py CODE_DIR OUT.json [seeds] [n_test]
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
import synth                                                                   # noqa: E402
from culprit_core import alibi_pvalues_singletons, design, lagged, support_mask  # noqa: E402

ALPHA, D, GAP, N_CAL, SLOPE = 0.1, 30, 10, 200, 0.2


def kink(x, b):
    ax = abs(x)
    return x if ax <= b else math.copysign(b + SLOPE * (ax - b), x)


def simulate_kink(sysm, T, rng, b, x0=None, ivs=()):
    """synth.simulate with g_p = kink(., b_p) (Gaussian innovations)."""
    d, P, W, a, s = sysm["d"], sysm["parents"], sysm["W"], sysm["a"], sysm["s"]
    X = np.zeros((T, d))
    prev = np.zeros(d) if x0 is None else x0.copy()
    for t in range(T):
        e = rng.standard_normal(d)
        x = np.zeros(d)
        for j in range(d):
            sj, add, stuck = s[j], 0.0, None
            for iv in ivs:
                if iv["root"] == j and t >= iv["start"]:
                    k = t - iv["start"]
                    if iv["kind"] == "var":
                        sj = s[j] * iv["size"]
                    elif iv["kind"] == "shift":
                        add += iv["size"] * s[j]
                    elif iv["kind"] == "drift":
                        add += iv["size"] * s[j] * min(1.0, (k + 1) / iv["ramp"])
                    elif iv["kind"] == "stuck":
                        stuck = iv["value"]
            v = a[j] * prev[j] + sum(W[j, p] * kink(x[p], b[p]) for p in P[j]) + sj * e[j] + add
            x[j] = v if stuck is None else stuck
        X[t] = x
        prev = x
    return X


def run_incident(sysm, rng, L, b, ivs):
    pre = simulate_kink(sysm, 100, rng, b)
    for iv in ivs:
        iv["start"] = 0
        if iv["kind"] == "stuck":
            iv["value"] = pre[-1, iv["root"]]
    win = simulate_kink(sysm, L, rng, b, x0=pre[-1], ivs=ivs)
    return pre, win


def model_error(sysm, Xw, x_init, models, b, mask):
    """Squared standardized error of the fitted mean at each step of a window: (fit - true mean) / s_j; masked steps
    (support rule) excluded. Returns the per-component sum over steps."""
    prev = np.vstack([x_init[None], Xw[:-1]])
    out = np.zeros(sysm["d"])
    for j in range(sysm["d"]):
        beta, s_hat, _ = models[j]
        fit = design(Xw, prev, j, sysm["parents"], "lin") @ beta
        true = sysm["a"][j] * prev[:, j] + np.array([sum(sysm["W"][j, p] * kink(Xw[t, p], b[p])
                                                         for p in sysm["parents"][j]) for t in range(len(Xw))])
        e2 = ((fit - true) / sysm["s"][j]) ** 2
        if mask is not None:
            e2 = np.where(mask[:, j], 0.0, e2)
        out[j] = e2.sum()
    return out


def main():
    res = dict(alpha=ALPHA, d=D, slope=SLOPE, seeds=SEEDS, n_test=N_TEST, rows=[])
    t0 = time.time()
    systems = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(1300 + seed)
        sysm = synth.make_system(D, rng)
        Xlong = synth.simulate_lin_fast(sysm, 10 ** 6, rng)
        b = 1.05 * np.abs(Xlong).max(axis=0)
        systems.append((sysm, b))
    print("systems ready %.0fs" % (time.time() - t0), flush=True)
    for L in (20,):
        for N in (250, 500, 1000, 2000, 4000, 8000):
            for support in (True, False):
                cov, size, hit, eta2, n_cal = [], [], [], [], []
                for seed, (sysm, b) in enumerate(systems):
                    rng = np.random.default_rng(seed * 7919 + N)
                    T_cal = N_CAL * (L + GAP) + L + 1
                    X = simulate_kink(sysm, 200 + N + T_cal, rng, b)[200:]
                    X_tr, X_cal = X[:N], X[N:]
                    sc = synth.Scorer(sysm, X_tr, X_cal, sysm["parents"], "lin", L, gap=GAP, support=support)
                    n_cal.append(sc.P_cal.shape[0])
                    trng = np.random.default_rng(5000 + seed)
                    for _ in range(N_TEST):
                        ivs = synth.random_incident(sysm, trng, L)
                        pre, win = run_incident(sysm, trng, L, b, ivs)
                        pc, _ = sc.window(pre, win)
                        p = alibi_pvalues_singletons(sc.P_cal, pc)
                        C = np.where(p > ALPHA)[0]
                        r = ivs[0]["root"]
                        cov.append(r in C)
                        size.append(len(C))
                        hit.append(bool((np.abs(win) > b[None, :]).any()))
                        M = support_mask(win, sysm["parents"], sc.lo, sc.hi) if support else None
                        e = model_error(sysm, win, pre[-1], sc.models, b, M)
                        e[r] = 0.0
                        eta2.append(float(e.sum()))
                cov, size, hit, eta2 = map(np.array, (cov, size, hit, eta2))
                row = dict(L=L, N=N, support=support, cov=float(cov.mean()),
                           se=float(cov.std() / math.sqrt(len(cov))), size=float(size.mean()),
                           kink_share=float(hit.mean()), cov_kink=float(cov[hit].mean()) if hit.any() else None,
                           cov_nokink=float(cov[~hit].mean()) if (~hit).any() else None,
                           sum_eta2=float(eta2.mean()), bound=float(math.sqrt(eta2.mean())),
                           n_cal=int(np.mean(n_cal)))
                res["rows"].append(row)
                print(L, N, "rule" if support else "norule", "cov %.3f size %.2f kink %.2f cov|kink %s bound %.3f %.0fs"
                      % (row["cov"], row["size"], row["kink_share"], row["cov_kink"], row["bound"],
                         time.time() - t0), flush=True)
                json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT)


main()
