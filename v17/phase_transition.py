"""E4a (v17): singleton phase transition in the setting of Theorem 3 (known mechanisms, Gaussian innovations).

Residual space: with known mechanisms the residuals of intact components are innovations, so a window gives each
component an i.i.d. N(0,1) mean statistic z_j (two-sided mean test as stage 1, pi_j = 2 Phi(-|z_j|)); the culprit's
is N(lambda, 1), lambda = sqrt(L)|mu_bar|. "both" also runs the method's stage 1 (mean and quadratic tests, L steps).
Calibration uses n normal windows. For each d and lambda / sqrt(2 log d) on a grid we record coverage, E|C| and
P(C = {r*}), and the oracle limit for ANY procedure valid for every incident type (type-agnostic validity):
P(C = {r*}) <= power of the most powerful level-alpha test of N(0, I_{d-1}) against the uniform mixture of
N(lambda e_k, I_{d-1}) (Neyman-Pearson: the mixture likelihood-ratio test), estimated by simulation.

Usage: python3 -I phase_transition.py OUT.json [n_test] [n_cal]
"""
import json
import math
import sys

import numpy as np
from scipy.stats import chi2, norm

OUT = sys.argv[1]
N_TEST = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
N_CAL = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
ALPHA = 0.1
DS = (10, 30, 100, 300, 1000)
XS = np.round(np.arange(0.0, 2.51, 0.125), 3)        # lambda / sqrt(2 log d)
L = 10


def pi_mean(z):
    return 2 * norm.sf(np.abs(z))


def pi_both(E):
    """E: (..., L, d) standardized residuals -> pi = min(1, 2 min(p_mean, p_quad)) as in the method."""
    Lw = E.shape[-2]
    pm = 2 * norm.sf(np.abs(E.sum(axis=-2) / math.sqrt(Lw)))
    pq = chi2.sf((E ** 2).sum(axis=-2), Lw)
    return np.minimum(1.0, 2 * np.minimum(pm, pq))


def t_minus_singletons(P):
    order = np.argsort(P, axis=1)
    m1 = np.take_along_axis(P, order[:, :1], axis=1)[:, 0]
    m2 = np.take_along_axis(P, order[:, 1:2], axis=1)[:, 0]
    T = np.repeat(m1[:, None], P.shape[1], axis=1)
    T[np.arange(P.shape[0]), order[:, 0]] = m2
    return T


def culprit_sets(T_cal_sorted_by_col, P_test):
    """p_{-i} for every test window and component; T_cal sorted column-wise (each column = T_{-i} over cal)."""
    n = T_cal_sorted_by_col.shape[0]
    T_w = t_minus_singletons(P_test)
    cnt = np.empty_like(T_w)
    for i in range(T_w.shape[1]):
        cnt[:, i] = np.searchsorted(T_cal_sorted_by_col[:, i], T_w[:, i], side="right")
    return (1 + cnt) / (n + 1) > ALPHA


def oracle_power(d, lam, rng, n_null=20000, n_alt=4000):
    """Most powerful level-alpha test of 'd-1 intact components' vs 'one of them shifted by lam (uniform)'."""
    m = d - 1
    if lam == 0:
        return ALPHA

    def lr(Z):
        a = lam * Z - lam ** 2 / 2
        mx = a.max(axis=1, keepdims=True)
        return (mx[:, 0] + np.log(np.exp(a - mx).sum(axis=1))) - math.log(m)
    s0 = np.concatenate([lr(rng.standard_normal((4000, m))) for _ in range(n_null // 4000)])
    thr = np.quantile(s0, 1 - ALPHA)
    Z1 = rng.standard_normal((n_alt, m))
    Z1[np.arange(n_alt), rng.integers(0, m, n_alt)] += lam
    return float(np.mean(lr(Z1) > thr))


def run(stage):
    rng = np.random.default_rng(2027)
    out = {}
    for d in DS:
        if stage == "mean":
            P_cal = pi_mean(rng.standard_normal((N_CAL, d)))
        else:
            P_cal = np.concatenate([pi_both(rng.standard_normal((200, L, d))) for _ in range(N_CAL // 200)])
        T_cal = np.sort(t_minus_singletons(P_cal), axis=0)
        base = math.sqrt(2 * math.log(d))
        c = norm.isf(ALPHA / (2 * d - 2))
        rows = []
        for x in XS:
            lam = float(x * base)
            r = np.zeros(N_TEST, int)            # culprit index 0 (exchangeable components)
            if stage == "mean":
                Z = rng.standard_normal((N_TEST, d))
                Z[:, 0] += lam
                P = pi_mean(Z)
            else:
                P = []
                for b in range(N_TEST // 200):
                    E = rng.standard_normal((200, L, d))
                    E[:, :, 0] += lam / math.sqrt(L)          # mean shift with sqrt(L) |mu_bar| = lam
                    P.append(pi_both(E))
                P = np.concatenate(P)
            inC = culprit_sets(T_cal, P)
            size = inC.sum(axis=1)
            cov = inC[np.arange(N_TEST), r]
            single = cov & (size == 1)
            bound = (1 - ALPHA) + (d - 1) * norm.cdf(c - lam)
            rows.append(dict(x=float(x), lam=lam, cov=float(cov.mean()), size=float(size.mean()),
                             singleton=float(single.mean()), empty=float((size == 0).mean()),
                             thm3_bound=float(min(bound, d)), thm3_singleton_lb=float(max(0.0, 1 - ALPHA - norm.cdf(c - lam))),
                             oracle_singleton_ub=oracle_power(d, lam, rng) if stage == "mean" else None))
        out[str(d)] = dict(c=float(c), sqrt2logd=base, rows=rows)
        print(stage, d, "done", flush=True)
    return out


res = dict(alpha=ALPHA, n_test=N_TEST, n_cal=N_CAL, L=L, mean=run("mean"), both=run("both"))
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
