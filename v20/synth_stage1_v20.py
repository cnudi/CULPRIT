"""v20 (synthetic only, the frozen real-data protocol is unchanged): two stage-1 blind spots.

E1  Loss-of-variability and parent-slope tests. The paper's stage 1 combines a two-sided mean test and an upper-tail
    chi^2 test of the window residuals, which barely react to a stuck-at culprit. Two further tests of the same
    residuals: (low) the lower tail of the same quadratic form (residual energy too small), and (slope) the window
    residuals regressed on the window's centred parent features, S = r'P r / s^2 against chi^2 with rank(P) degrees
    of freedom: an intact mechanism's residuals are innovations, independent of its parents whatever they do, while a
    component that stops responding to its parents (stuck-at) leaves a residual that tracks them. With known
    mechanisms both are pivotal, so Theorem 1 holds unchanged; like the mean test, both are switched off (p = 1) for a
    component the support rule masks, so masking still only raises pi_j. Variants combine the tests by Bonferroni,
    pi_j = min(1, m min_k p_k), m = 2 (paper), 3 or 4. Same systems, seeds, calibration windows and incident draws as
    the paper's main experiment (synth.py exp_main / v19/synth_v19.py: 4 settings x 10 seeds x 200 test incidents).
    (rep) an exact-repeat check, p_j = 0 if x_j(t) = x_j(t-1) at some step of the window and 1 otherwise: with
    continuous innovations an intact mechanism never repeats a value, whatever its parents do, so it is valid too
    (it is not for quantized or discrete signals, which repeat in normal operation and would need rank calibration).
E2  Own lags outside the training range. Mechanisms linear in the parents but kinked in the own lag,
    x_j(t) = a_j k_j(x_j(t-1)) + sum_p w_jp x_p(t) + s_j e_j(t), k_j(x) = x for |x| <= b_j and sign(x)(b_j + 0.2(|x| - b_j))
    beyond, with b_j 1.05 times the largest |x_j| in 10^6 normal steps (normal data never reach the kink, so a linear
    model is exact on the training box). Rules: none; the paper's (a parent leaves its range); the paper's plus the
    own lag (x_j(t-1) leaves its range). Linear models fit on N = 4000 steps, L = 10, 200 calibration windows.

Usage: CULPRIT_OFFICIAL=0 python3 -I synth_stage1_v20.py CODE_DIR OUT.json [E1 seeds] [E2 seeds]
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import chi2, norm

CODE, OUT = sys.argv[1], sys.argv[2]
SEEDS1 = int(sys.argv[3]) if len(sys.argv) > 3 else 10
SEEDS2 = int(sys.argv[4]) if len(sys.argv) > 4 else 5
sys.path.insert(0, CODE)
os.environ.setdefault("CULPRIT_OFFICIAL", "0")
import synth  # noqa: E402
from culprit_core import (alibi_pvalues_singletons, design, lagged, support_mask,  # noqa: E402
                          window_pvalues_pred)

ALPHA, L, GAP = 0.10, 10, 10
VARIANTS = {"paper": ("m", "q"), "+low": ("m", "q", "low"), "+slope": ("m", "q", "slope"),
            "+low+slope": ("m", "q", "low", "slope"), "+repeat": ("m", "q", "rep")}


def components(X, parents, models, kind, x_init, mask=None, rob=None):
    """Per-component p-values of the window tests: dict name -> (d,). 'm' and 'q' are the paper's (as in
    culprit_core.window_pvalues_pred, mahal variant); 'low' and 'slope' are the v20 additions."""
    prev = lagged(X, x_init)
    d = X.shape[1]
    out = {k: np.ones(d) for k in ("m", "q", "low", "slope", "rep")}
    # exact repeats: x_j(t) == x_j(t-1) has probability 0 for an intact mechanism with continuous innovations,
    # whatever its parents do, so p = 0 if the window repeats a value and 1 otherwise (raw values; kept under masking)
    out["rep"] = np.where((X == prev).any(axis=0), 0.0, 1.0)
    for j, (beta, s, G) in enumerate(models):
        A = design(X, prev, j, parents, kind)
        r = X[:, j] - A @ beta
        masked = mask is not None and mask[:, j].any()
        if masked:
            keep = ~mask[:, j]
            A, r = A * keep[:, None], r * keep
        h = np.einsum("ti,ij,tj->t", A, G, A)
        Fp = A[:, 2:]                                       # parent features (columns after intercept and own lag)
        if rob is not None:
            c, m_psi2, m_q, v_q = rob[j]
            e = r / (s * np.sqrt(1.0 + h))
            z_m = np.clip(e, -c, c).sum() / math.sqrt(L * m_psi2)
            z_v = (np.minimum(e ** 2, c * c).sum() - L * m_q) / math.sqrt(L * v_q + 1e-12)
            out["m"][j] = 1.0 if masked else 2 * norm.sf(abs(z_m))
            out["q"][j] = norm.sf(z_v)
            if not masked:
                out["low"][j] = norm.cdf(z_v)
                y = np.clip(e, -c, c)
            else:
                y = None
        else:
            one = A.sum(axis=0)
            z_mean = r.sum() / (s * math.sqrt(L + one @ G @ one))
            if not G.any():
                Q = (r @ r) / s ** 2
            else:
                K = np.linalg.solve(np.linalg.inv(G) + A.T @ A, A.T @ r)
                Q = (r @ r - (A.T @ r) @ K) / s ** 2
            out["m"][j] = 1.0 if masked else 2 * norm.sf(abs(z_mean))
            out["q"][j] = chi2.sf(Q, L)
            if not masked:
                out["low"][j] = chi2.cdf(Q, L)
                y = r / s
            else:
                y = None
        if y is not None and Fp.shape[1] > 0:
            Fc = Fp - Fp.mean(axis=0)
            U, sv, _ = np.linalg.svd(Fc, full_matrices=False)
            rank = int((sv > 1e-8 * max(1.0, sv.max() if sv.size else 1.0)).sum())
            if rank > 0:
                proj = U[:, :rank].T @ (y - y.mean())
                out["slope"][j] = chi2.sf(float(proj @ proj), rank)
    return out


def combine(comp, names):
    m = len(names)
    return np.minimum(1.0, m * np.min(np.stack([comp[k] for k in names]), axis=0))


def sets_for(P_cal_by_v, pc_by_v):
    return {v: set(np.where(alibi_pvalues_singletons(P_cal_by_v[v], pc_by_v[v]) > ALPHA)[0].tolist())
            for v in VARIANTS}


# ----------------------------------------------------------------------------- E1
def exp1():
    settings = [("well-specified", "lin", "gauss", 0.0), ("saturating", "sat", "gauss", 0.0),
                ("heavy tails t(3)", "lin", "t3", 0.0), ("autocorrelated noise", "lin", "gauss", 0.5)]
    rows = []
    t0 = time.time()
    checked = False
    for name, gk, nz, rho in settings:
        for seed in range(SEEDS1):
            rng = np.random.default_rng(100 + seed)
            sysm = synth.make_system(30, rng)
            X = synth.simulate(sysm, 200 + 3000 + 4000, rng, gk, nz, rho)[200:]
            X_tr, X_cal = X[:3000], X[3000:]
            pick = synth.pick_model_class(X_tr, sysm["parents"])
            robust = name == "heavy tails t(3)" and synth.pick_statistic(X_tr, sysm["parents"], pick)[0] == "robust"
            sc = synth.Scorer(sysm, X_tr, X_cal, sysm["parents"], pick, L, robust=robust)
            starts = list(range(1, X_cal.shape[0] - L + 1, L + GAP))
            Cc = [components(X_cal[s0:s0 + L], sysm["parents"], sc.models, pick, X_cal[s0 - 1], rob=sc.rob)
                  for s0 in starts]
            P_cal = {v: np.stack([combine(c, names) for c in Cc]) for v, names in VARIANTS.items()}
            if not checked:     # the paper's variant must reproduce the frozen scorer's calibration p-values
                assert np.allclose(P_cal["paper"], sc.P_cal, rtol=1e-9, atol=1e-12), "paper variant differs"
                checked = True
            erng = np.random.default_rng(5000 + seed)
            for _ in range(200):                 # the labeled incidents evaluate() draws first (keep the draw order)
                ivs = synth.random_incident(sysm, erng, L)
                synth.run_incident(sysm, erng, L, gk, nz, rho, ivs)
            for _ in range(200):
                ivs = synth.random_incident(sysm, erng, L)
                r, kind = ivs[0]["root"], ivs[0]["kind"]
                pre, win = synth.run_incident(sysm, erng, L, gk, nz, rho, ivs)
                M = support_mask(win, sysm["parents"], sc.lo, sc.hi)
                comp = components(win, sysm["parents"], sc.models, pick, pre[-1], mask=M if M.any() else None,
                                  rob=sc.rob)
                pc = {v: combine(comp, names) for v, names in VARIANTS.items()}
                if not M.any():
                    ref, _ = sc.window(pre, win)
                    assert np.allclose(pc["paper"], ref, rtol=1e-9, atol=1e-12)
                S = sets_for(P_cal, pc)
                rows.append(dict(setting=name, seed=seed, kind=kind, root=int(r),
                                 **{v: sorted(S[v]) for v in VARIANTS}))
            print("E1 %-22s seed %d  %.0fs" % (name, seed, time.time() - t0), flush=True)
    return rows


def summarize1(rows):
    out = {}
    for v in VARIANTS:
        cell = {}
        for r in rows:
            cell.setdefault((r["setting"], r["kind"]), []).append(r)
        by_kind = {}
        for k in synth.KINDS:
            rr = [r for r in rows if r["kind"] == k]
            sz = np.array([len(r[v]) for r in rr])
            by_kind[k] = dict(n=len(rr), cov=float(np.mean([r["root"] in r[v] for r in rr])),
                              size=float(sz[sz > 0].mean()) if (sz > 0).any() else 0.0,
                              empty=float((sz == 0).mean()), single=float((sz == 1).mean()),
                              half=float((sz >= 15).mean()))
        sz = np.array([len(r[v]) for r in rows])
        covs = {"%s|%s" % key: float(np.mean([r["root"] in r[v] for r in rr])) for key, rr in cell.items()}
        out[v] = dict(n=len(rows), cov=float(np.mean([r["root"] in r[v] for r in rows])),
                      min_cell=float(min(covs.values())), min_cell_name=min(covs, key=covs.get),
                      size=float(sz[sz > 0].mean()), empty=float((sz == 0).mean()), single=float((sz == 1).mean()),
                      by_kind=by_kind)
    return out


# ----------------------------------------------------------------------------- E2
SLOPE_K = 0.2


def kink(x, b):
    ax = abs(x)
    return x if ax <= b else math.copysign(b + SLOPE_K * (ax - b), x)


def simulate_ownkink(sysm, T, rng, b, x0=None, ivs=()):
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
            v = a[j] * kink(prev[j], b[j]) + sum(W[j, p] * x[p] for p in P[j]) + sj * e[j] + add
            x[j] = v if stuck is None else stuck
        X[t] = x
        prev = x
    return X


def own_mask(win, x_init, lo, hi):
    """(L, d): x_j(t-1) outside j's training range (the own lag the model reads at step t)."""
    prev = np.vstack([x_init[None], win[:-1]])
    return (prev < lo) | (prev > hi)


def exp2():
    N, N_CAL, N_TEST = 4000, 200, 200
    res = []
    t0 = time.time()
    for seed in range(SEEDS2):
        rng = np.random.default_rng(2600 + seed)
        sysm = synth.make_system(30, rng)
        b = 1.05 * np.abs(synth.simulate_lin_fast(sysm, 10 ** 6, rng)).max(axis=0)
        T_cal = N_CAL * (L + GAP) + L + 1
        X = simulate_ownkink(sysm, 200 + N + T_cal, rng, b)[200:]
        X_tr, X_cal = X[:N], X[N:]
        sc = synth.Scorer(sysm, X_tr, X_cal, sysm["parents"], "lin", L, gap=GAP, support=True)
        trng = np.random.default_rng(6000 + seed)
        for _ in range(N_TEST):
            ivs = synth.random_incident(sysm, trng, L)
            r = ivs[0]["root"]
            pre = simulate_ownkink(sysm, 100, trng, b)
            for iv in ivs:
                iv["start"] = 0
                if iv["kind"] == "stuck":
                    iv["value"] = pre[-1, iv["root"]]
            win = simulate_ownkink(sysm, L, trng, b, x0=pre[-1], ivs=ivs)
            Mp = support_mask(win, sysm["parents"], sc.lo, sc.hi)
            Mo = own_mask(win, pre[-1], sc.lo, sc.hi)
            prev = np.vstack([pre[-1][None], win[:-1]])
            passed = np.abs(prev) > b[None, :]           # own lag beyond the kink (the model is wrong there)
            passed[:, r] = False
            sets = {}
            for rule, M in (("none", None), ("parents", Mp), ("parents+own", Mp | Mo)):
                pc = window_pvalues_pred(win, sysm["parents"], sc.models, "lin", x_init=pre[-1], stat="both",
                                         var="mahal", mask=M if (M is not None and M.any()) else None)
                sets[rule] = sorted(np.where(alibi_pvalues_singletons(sc.P_cal, pc) > ALPHA)[0].tolist())
            res.append(dict(seed=seed, kind=ivs[0]["kind"], root=int(r), own_kink=bool(passed.any()),
                            culprit_masked_own=bool(Mo[:, r].any()), **sets))
        print("E2 seed %d %.0fs" % (seed, time.time() - t0), flush=True)
    return res


def summarize2(rows):
    out = {}
    hit = np.array([r["own_kink"] for r in rows])
    for rule in ("none", "parents", "parents+own"):
        cov = np.array([r["root"] in r[rule] for r in rows])
        sz = np.array([len(r[rule]) for r in rows])
        out[rule] = dict(n=len(rows), cov=float(cov.mean()), own_kink_share=float(hit.mean()),
                         cov_own_kink=float(cov[hit].mean()) if hit.any() else None,
                         cov_other=float(cov[~hit].mean()) if (~hit).any() else None,
                         size=float(sz[sz > 0].mean()), empty=float((sz == 0).mean()),
                         single=float((sz == 1).mean()),
                         by_kind={k: dict(cov=float(np.mean([r["root"] in r[rule] for r in rows if r["kind"] == k])),
                                          size=float(np.mean([len(r[rule]) for r in rows if r["kind"] == k
                                                              and len(r[rule]) > 0] or [0])))
                                  for k in synth.KINDS})
    out["culprit_masked_own"] = float(np.mean([r["culprit_masked_own"] for r in rows]))
    return out


if __name__ == "__main__":
    t0 = time.time()
    rows1 = exp1()
    res = dict(E1=summarize1(rows1))
    json.dump(dict(res, E1_rows=rows1), open(OUT, "w"), indent=1)
    rows2 = exp2()
    res["E2"] = summarize2(rows2)
    json.dump(dict(res, E1_rows=rows1, E2_rows=rows2), open(OUT, "w"), indent=1)
    print(json.dumps(res, indent=1))
    print("done %.0fs" % (time.time() - t0))
