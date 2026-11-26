"""CULPRIT reference implementation (numpy only).

Pieces
------
* fit_models / std_residuals : per-component regression of X_j(t) on its graph parents at t and
  its own lag, with Gaussian residual scale estimated on training data.
* window_pvalues             : fixed (data-independent) map from a window of standardized
  residuals to a per-component p-value pi_j (mean-shift and variance-shift tests, Bonferroni).
* alibi_pvalues_singletons   : p_{-i}(W) for every singleton footprint, calibrated jointly on
  normal windows (label-free mode) or on past incidents (incident-calibrated mode).
* alibi_pvalues_sets         : the same for arbitrary footprints (component groups, pairs).
"""
import itertools
import math

import numpy as np
from scipy.stats import chi2, norm


# ----------------------------------------------------------------------------- models
def design(X, prev, j, parents, kind):
    """Features for component j: [1, own lag, parents at t (+ nonlinear terms)]."""
    cols = [np.ones(len(X)), prev[:, j]]
    for p in parents[j]:
        cols.append(X[:, p])
        if kind == "flex":
            cols.append(np.tanh(X[:, p] / 2.0))
            cols.append(np.tanh(X[:, p]))
    return np.column_stack(cols)


def lagged(X, x_init=None):
    prev = np.vstack([X[:1] * 0 if x_init is None else x_init[None, :], X[:-1]])
    return prev


def fit_models(X_tr, parents, kind="lin", ridge=1e-3):
    prev = lagged(X_tr)
    X_tr, prev = X_tr[1:], prev[1:]
    models = []
    for j in range(X_tr.shape[1]):
        A = design(X_tr, prev, j, parents, kind)
        y = X_tr[:, j]
        G = np.linalg.inv(A.T @ A + ridge * np.eye(A.shape[1]))
        beta = G @ A.T @ y
        res = y - A @ beta
        models.append((beta, res.std() + 1e-12, G))
    return models


def std_residuals(X, parents, models, kind="lin", x_init=None):
    """Standardized one-step residuals (fixed scale from training data)."""
    prev = lagged(X, x_init)
    E = np.empty_like(X)
    for j, (beta, s, _) in enumerate(models):
        E[:, j] = (X[:, j] - design(X, prev, j, parents, kind) @ beta) / s
    return E


def robust_moments(X_tr, parents, models, kind="lin", c=2.5):
    """Training-residual moments for the clipped (bounded-influence) window statistics, per component."""
    prev = lagged(X_tr)
    out = []
    for j, (beta, s, G) in enumerate(models):
        e = (X_tr[1:, j] - design(X_tr[1:], prev[1:], j, parents, kind) @ beta) / s
        psi = np.clip(e, -c, c)
        q = np.minimum(e ** 2, c * c)
        out.append((c, float(np.mean(psi ** 2)), float(np.mean(q)), float(np.var(q))))
    return out


def support_mask(X, parents, lo, hi):
    """(L, d) bool: some graph parent of component j lies outside the range [lo, hi] seen in training at step t.
    A function of the parents only (the support rule): such a step cannot vouch for j's mechanism."""
    out = (X < lo) | (X > hi)
    M = np.zeros(X.shape, bool)
    for j, ps in enumerate(parents):
        for p in ps:
            M[:, j] |= out[:, p]
    return M


def window_pvalues_pred(X, parents, models, kind="lin", x_init=None, stat="both", var="mahal", rob=None,
                        mask=None):
    """Window p-values with prediction-variance (leverage) standardization.

    For a linear-Gaussian mechanism, sum_t (x_t - a_t' beta_hat) has variance
    s^2 (L + 1' A_W G A_W' 1), where G = (A'A)^{-1} from training: the standardized window sum is
    pivotal whatever values the parents take, which is exactly what propagation changes.
    Works on one window X (L, d) -> (d,) p-values.
    mask (L, d), test windows only: steps whose parents left the training range are dropped from j's residual
    vector while the null law keeps all L steps, and the mean test is not used for such a j. A dropped step thus
    takes the value most favourable to j's alibi (zero residual for the quadratic tests, any value for the sum), so
    pi_j can only grow pointwise, whatever the dropped residuals were (support rule).
    """
    L = X.shape[0]
    prev = lagged(X, x_init)
    p = np.empty(X.shape[1])
    for j, (beta, s, G) in enumerate(models):
        A = design(X, prev, j, parents, kind)
        r = X[:, j] - A @ beta
        masked = mask is not None and mask[:, j].any()
        if masked:
            keep = ~mask[:, j]
            A, r = A * keep[:, None], r * keep
        h = np.einsum("ti,ij,tj->t", A, G, A)
        if rob is not None:
            # bounded-influence statistics for heavy tails: clipped mean and clipped second moment
            c, m_psi2, m_q, v_q = rob[j]
            e = r / (s * np.sqrt(1.0 + h))
            z_m = np.clip(e, -c, c).sum() / math.sqrt(L * m_psi2)
            z_v = (np.minimum(e ** 2, c * c).sum() - L * m_q) / math.sqrt(L * v_q + 1e-12)
            p[j] = min(1.0, 2 * min(1.0 if masked else 2 * norm.sf(abs(z_m)), norm.sf(z_v)))
            continue
        one = A.sum(axis=0)
        z_mean = r.sum() / (s * math.sqrt(L + one @ G @ one))
        e2 = (r / (s * np.sqrt(1.0 + h))) ** 2
        z_var = (e2.sum() - L) / math.sqrt(2 * L)
        pm = 1.0 if masked else 2 * norm.sf(abs(z_mean))
        if stat == "mean":
            p[j] = pm
            continue
        if var == "mahal":
            # exact law of the residual vector: r ~ N(0, s^2 (I + A G A')) -> r'(I + A G A')^{-1} r / s^2 ~ chi2_L
            # (Woodbury: (I + A G A')^{-1} = I - A (G^{-1} + A'A)^{-1} A')
            if not G.any():   # known mechanism (Theorem 3.1): no estimation error, so Sigma = I
                Q = (r @ r) / s ** 2
            else:
                K = np.linalg.solve(np.linalg.inv(G) + A.T @ A, A.T @ r)
                Q = (r @ r - (A.T @ r) @ K) / s ** 2
            pv = chi2.sf(Q, L)
        else:
            pv = norm.sf(z_var)
        p[j] = min(1.0, 2 * min(pm, pv))
    return p


def step_residuals_pred(X, parents, models, kind="lin", x_init=None):
    """Per-step leverage-standardized residuals u_j(t) = r_j(t) / (s_j sqrt(1 + h_j(t))), shape (T, d)."""
    prev = lagged(X, x_init)
    U = np.empty_like(X)
    for j, (beta, s, G) in enumerate(models):
        A = design(X, prev, j, parents, kind)
        h = np.einsum("ti,ij,tj->t", A, G, A)
        U[:, j] = (X[:, j] - A @ beta) / (s * np.sqrt(1.0 + h))
    return U


# ----------------------------------------------------------------------------- window p-values
def window_pvalues(E):
    """E: (..., L, d) standardized residuals -> (..., d) p-values.

    Mean-shift test: z = sum(e)/sqrt(L); variance-increase test: (sum(e^2)-L)/sqrt(2L).
    Both are fixed functions of the window, so conformal calibration on top stays exact.
    """
    L = E.shape[-2]
    z_mean = E.sum(axis=-2) / math.sqrt(L)
    z_var = ((E ** 2).sum(axis=-2) - L) / math.sqrt(2 * L)
    p_mean = 2 * norm.sf(np.abs(z_mean))
    p_var = norm.sf(z_var)
    return np.minimum(1.0, 2 * np.minimum(p_mean, p_var))


def windows_from_series(E, L, gap):
    """Non-overlapping windows of length L separated by `gap` steps -> (n, L, d)."""
    starts = range(0, E.shape[0] - L + 1, L + gap)
    return np.stack([E[s:s + L] for s in starts])


# ----------------------------------------------------------------------------- alibi tests
def _t_minus_singletons(P):
    """P: (n, d) per-component p-values -> (n, d) with T_{-i} = min_{j != i} P[:, j]."""
    order = np.argsort(P, axis=1)
    m1 = np.take_along_axis(P, order[:, :1], axis=1)[:, 0]
    m2 = np.take_along_axis(P, order[:, 1:2], axis=1)[:, 0]
    idx1 = order[:, 0]
    T = np.repeat(m1[:, None], P.shape[1], axis=1)
    T[np.arange(P.shape[0]), idx1] = m2
    return T


def alibi_pvalues_singletons(P_cal, p_w):
    """Label-free mode. P_cal: (n, d) calibration windows; p_w: (d,) test window -> p_{-i} (d,)."""
    T_cal = _t_minus_singletons(P_cal)
    T_w = _t_minus_singletons(p_w[None, :])[0]
    n = P_cal.shape[0]
    return (1 + (T_cal <= T_w[None, :]).sum(axis=0)) / (n + 1)


def t_minus_set(p, S):
    mask = np.ones(p.shape[-1], bool)
    mask[list(S)] = False
    return p[..., mask].min(axis=-1)


def alibi_pvalues_sets(P_cal, p_w, sets):
    n = P_cal.shape[0]
    out = []
    for S in sets:
        t_cal = t_minus_set(P_cal, S)
        t_w = t_minus_set(p_w, S)
        out.append((1 + (t_cal <= t_w).sum()) / (n + 1))
    return np.array(out)


def incident_calibrated_pvalues(T_ref, T_w):
    """Incident-calibrated mode. T_ref: (m,) alibi statistics T_{-A*} of past incidents with known
    footprints; T_w: (h,) statistics T_{-S}(W) of candidate footprints -> p-values (h,)."""
    m = len(T_ref)
    return (1 + (T_ref[None, :] <= T_w[:, None]).sum(axis=1)) / (m + 1)


def must_include(p_w, P_cal, alpha):
    """Exact pruning: T_{-S} >= T_{-empty} on every calibration window, so if a component j outside
    S already makes (1 + #{k: T_{-empty}(W_k) <= pi_j(W)})/(n+1) <= alpha, S is rejected.
    Every accepted footprint must therefore contain these components."""
    t_empty = P_cal.min(axis=1)
    n = len(t_empty)
    p_bound = (1 + (t_empty[None, :] <= p_w[:, None]).sum(axis=1)) / (n + 1)
    return np.where(p_bound <= alpha)[0]


def pairs(d):
    return list(itertools.combinations(range(d), 2))


def _top3(P):
    idx = np.argsort(P, axis=1)[:, :3]
    return idx, np.take_along_axis(P, idx, axis=1)


def _t_minus_pairs(idx, val, ab):
    """T_{-{a,b}} from the three smallest p-values of each window: (m pairs, n windows)."""
    a, b = ab[:, :1], ab[:, 1:2]
    in0 = (idx[None, :, 0] == a) | (idx[None, :, 0] == b)
    in1 = (idx[None, :, 1] == a) | (idx[None, :, 1] == b)
    return np.where(~in0, val[None, :, 0], np.where(~in1, val[None, :, 1], val[None, :, 2]))


def alibi_pvalues_pairs(P_cal, p_w, pair_arr):
    """Alibi p-values of all pair footprints in O(n m): T_{-S} only involves the 3 smallest p-values."""
    if len(pair_arr) == 0:
        return np.zeros(0)
    pair_arr = np.asarray(pair_arr)
    ic, vc = _top3(P_cal)
    iw, vw = _top3(p_w[None, :])
    Tc = _t_minus_pairs(ic, vc, pair_arr)
    Tw = _t_minus_pairs(iw, vw, pair_arr)[:, 0]
    return (1 + (Tc <= Tw[:, None]).sum(axis=1)) / (P_cal.shape[0] + 1)
