"""E3b (v17): calibration-conditional (PAC) coverage.

Theory (v17): with known mechanisms, for a fixed culprit footprint S, the miscoverage conditional on the calibration
windows, P(p_{-S}(W) <= alpha | D_cal), is stochastically at most Beta(k0, n + 1 - k0), k0 = floor(alpha (n + 1)),
with equality when T_{-S} is continuous and no step is masked; uniformly over the d singleton footprints, DKW and a
union bound give sup_r miscov_r(D_cal) <= alpha + eps with probability >= 1 - 2 d exp(-2 n eps^2).

For each system we score a large pool of normal windows once, then redraw R calibration sets of size n from the pool
and compute the conditional coverage on fixed test sets: one per fixed culprit (three culprits) and one with random
culprits. Model variants: oracle (Theorem 3.1) with the rule off (exact Beta) and on (dominates), and fitted (N=2000)
with the rule on (the default).

Usage: python3 -I pac_calibration.py CODE_DIR OUT.json [seeds] [redraws]
"""
import json
import math
import sys
import time

import numpy as np
from scipy.stats import beta as beta_dist

CODE, OUT = sys.argv[1], sys.argv[2]
SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
R = int(sys.argv[4]) if len(sys.argv) > 4 else 200
sys.path.insert(0, CODE)
import synth                         # noqa: E402

ALPHA, D, L, GAP, N_TR = 0.1, 30, 10, 10, 2000
N_POOL = 12000                       # pool of normal calibration windows per system
N_FIX, N_RAND = 1000, 2000           # test incidents per fixed culprit / with random culprits
NS = (50, 100, 200, 500, 1000)


def t_minus_singletons(P):
    """(m, d) stage-1 p-values -> (m, d) with entry [l, i] = min_{j != i} P[l, j]."""
    o = np.argsort(P, axis=1)
    m1 = np.take_along_axis(P, o[:, :1], 1)[:, 0]
    m2 = np.take_along_axis(P, o[:, 1:2], 1)[:, 0]
    T = np.repeat(m1[:, None], P.shape[1], 1)
    T[np.arange(P.shape[0]), o[:, 0]] = m2
    return T


def test_pvalues(sc, sysm, rng, roots, n):
    """Score n incidents (random type) at the given roots (None: random root with children)."""
    out_p, out_r = [], []
    for _ in range(n):
        ivs = synth.random_incident(sysm, rng, L, roots=roots)
        pre, win = synth.run_incident(sysm, rng, L, "lin", "gauss", 0.0, ivs)
        pc, _ = sc.window(pre, win)
        out_p.append(pc)
        out_r.append(ivs[0]["root"])
    return np.array(out_p), np.array(out_r)


def cond_coverage(Tc_sorted, T_test, roots, n):
    """Coverage of the culprit given one calibration draw: (1 + #{T_cal <= T_test}) / (n + 1) > alpha."""
    K = np.array([np.searchsorted(Tc_sorted[:, r], t, side="right") for t, r in zip(T_test, roots)])
    return float(((1 + K) / (n + 1) > ALPHA).mean())


def main():
    res = dict(alpha=ALPHA, d=D, L=L, n_tr=N_TR, n_pool=N_POOL, redraws=R, ns=NS, systems=[])
    t0 = time.time()
    for seed in range(SEEDS):
        rng = np.random.default_rng(700 + seed)
        sysm = synth.make_system(D, rng)
        T_pool = N_POOL * (L + GAP) + L + 1
        X = synth.simulate_lin_fast(sysm, 200 + N_TR + T_pool, rng)[200:]
        X_tr, X_pool = X[:N_TR], X[N_TR:]
        has_child = [j for j in range(D) if synth.descendants(sysm["parents"], j)]
        fixed = sorted(rng.choice(has_child, size=3, replace=False).tolist())
        sysres = dict(seed=seed, fixed_roots=fixed, variants={})
        for variant in ("oracle_norule", "oracle_rule", "fitted_rule"):
            models = synth.oracle_models(sysm) if variant.startswith("oracle") else None
            sc = synth.Scorer(sysm, X_tr, X_pool, sysm["parents"], "lin", L, gap=GAP, models=models,
                              support=variant.endswith("_rule"))
            T_pool_all = t_minus_singletons(sc.P_cal)
            trng = np.random.default_rng(9000 + seed)          # same incidents for every variant
            tests = {f"root{r}": test_pvalues(sc, sysm, trng, [r], N_FIX) for r in fixed}
            tests["random"] = test_pvalues(sc, sysm, trng, None, N_RAND)
            Ttest = {k: (t_minus_singletons(P)[np.arange(len(r)), r], r) for k, (P, r) in tests.items()}
            vres = {}
            drng = np.random.default_rng(42 + seed)
            for n in NS:
                covs = {k: [] for k in tests}
                for _ in range(R):
                    idx = drng.choice(sc.P_cal.shape[0], size=n, replace=False)
                    Tc = np.sort(T_pool_all[idx], axis=0)
                    for k, (Tt, rr) in Ttest.items():
                        covs[k].append(cond_coverage(Tc, Tt, rr, n))
                vres[str(n)] = {k: v for k, v in covs.items()}
            sysres["variants"][variant] = vres
            print(seed, variant, " ".join(f"n={n}:{np.mean(vres[str(n)]['random']):.3f}/"
                                          f"{np.std(vres[str(n)]['random']):.3f}" for n in NS),
                  "%.0fs" % (time.time() - t0), flush=True)
        res["systems"].append(sysres)
        json.dump(res, open(OUT, "w"))
    # Beta reference: conditional coverage ~ Beta(n + 1 - k0, k0) for a fixed culprit (exact case)
    ref = {}
    for n in NS:
        k0 = math.floor(ALPHA * (n + 1))
        a, b = n + 1 - k0, k0
        ref[str(n)] = dict(k0=k0, mean=a / (a + b), sd=math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1))),
                           q05=float(beta_dist.ppf(0.05, a, b)), q50=float(beta_dist.ppf(0.5, a, b)),
                           q95=float(beta_dist.ppf(0.95, a, b)),
                           p_below_088=float(beta_dist.cdf(0.88, a, b)), p_below_085=float(beta_dist.cdf(0.85, a, b)))
    res["beta_reference"] = ref
    json.dump(res, open(OUT, "w"))
    print("wrote", OUT)


main()
