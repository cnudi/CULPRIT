"""PAST-ONLY CALIBRATION VARIANT (v14 analysis; the frozen evaluator is wadi_eval.py, untouched).
Usage: python3 -I wadi_eval_past.py NORMAL.npz ATTACK.npz OUT.json L [ignored] [ALARM: onset|det]

CULPRIT on WADI (A2, 19 Nov 2019) with the settings frozen on HAI, run once: units from the documentation.

Same code as swat_eval.py (itself HAI's held-out configuration: rank stage 1, lag-one linear models, support rule
"step", calibration on attack-free windows of the attack file at least 10 minutes from any attack, alpha = 0.1,
k <= 2, windows of L seconds).  WADI-specific choices, fixed before any method was run on the attack data:
  fitting data   the 14-day normal file of the A2 release (unstable periods already removed; its two segments are
                 fit as separate series), empty columns dropped, a few missing analyser values carried forward;
  units          P1, P2 supply (elevated reservoir, booster, distribution line), P2 consumers, P2A, P2B, P3;
  truth          the attacked units of table_WADI.pdf (wadi_spec.ATTACKS); attacks on one unit are the
                 single-root incidents.  Windows open at the labeled onset; attack 13, labeled twelve hours early,
                 opens at its table time, and its table interval also keeps calibration windows away.
  CIRCA          tau_max picked by top-1 over the single-unit attacks (uses the labels).

Usage: python3 -I wadi_eval.py NORMAL.npz ATTACK.npz OUT.json L [CAL: test] [ALARM: onset|det]
"""
import datetime as dt
import itertools
import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import chi2, norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from wadi_spec import ATTACKS, DROP, EDGES, TABLE_END, UNITS, attack_targets, unit_of  # noqa: E402

NORMAL, ATTACK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
L = int(sys.argv[4]) if len(sys.argv) > 4 else 60
CAL = sys.argv[5] if len(sys.argv) > 5 else "test"
ALARM = sys.argv[6] if len(sys.argv) > 6 else "onset"
STAGE1, LAGP, QUAD, K0, ENV, MARGIN = "rank", 1, False, 2, "step", 0.0      # HAI's frozen configuration
ALPHA, GAP, RIDGE, CLIP = 0.10, 60, 1e-3, 2.5
OFFICIAL = False
HIST = 600
EPOCH = dt.datetime(1970, 1, 1)

t0 = time.time()
nz, az = np.load(NORMAL), np.load(ATTACK)
cols_all = [str(c) for c in nz["columns"]]
assert cols_all == [str(c) for c in az["columns"]]
keep = [j for j, c in enumerate(cols_all) if c not in DROP]
cols = [cols_all[j] for j in keep]


def ffill(X):
    X = X.copy()
    for j in range(X.shape[1]):
        bad = np.isnan(X[:, j])
        if bad.any():
            idx = np.where(~bad, np.arange(len(X)), 0)
            np.maximum.accumulate(idx, out=idx)
            X[:, j] = X[idx, j]
            X[np.isnan(X[:, j]), j] = np.nanmean(X[:, j])
    return X


Xn_all = ffill(nz["X"][:, keep])
tn = nz["t"]
cuts = np.where(np.diff(tn) != 1)[0] + 1
segs = np.split(np.arange(len(tn)), cuts)
train = {"normal%d" % i: Xn_all[sg] for i, sg in enumerate(segs)}
assert CAL == "test"
tests = {"attack": dict(X=ffill(az["X"][:, keep]), t=az["t"], attack=az["label"].astype(int))}
START = dt.datetime(2017, 10, 9, 18, 0, 0)            # the A2 attack file's first sample
COMPONENTS = {u: [c for c in cols if unit_of(c) == u] for u in UNITS}
comp_of = {p: g for g, ps in COMPONENTS.items() for p in ps}
assert not [c for c in cols if c not in comp_of]
gnames = list(COMPONENTS)
gidx = {g: [cols.index(p) for p in COMPONENTS[g]] for g in gnames}
parents = {c: [] for c in cols}
for a, b in EDGES:
    parents[b].append(a)
d = len(cols)
print("loaded %.0fs, %d points, %d units, %d edges, fitting rows %d" % (
    time.time() - t0, d, len(gnames), len(EDGES), sum(len(v) for v in train.values())), flush=True)

fit_raw = np.vstack(list(train.values()))
mu = fit_raw.mean(axis=0)
sd = fit_raw.std(axis=0)
sd[sd < 1e-9] = 1.0
zlo, zhi = (fit_raw.min(axis=0) - mu) / sd, (fit_raw.max(axis=0) - mu) / sd
dmax = np.max([np.abs(np.diff(v, axis=0)).max(0) for v in train.values()], axis=0) / sd


def std(X):
    return (X - mu) / sd


C_DET = float(np.quantile(np.abs(std(fit_raw)).max(axis=1), 0.999))


def lag(Z, k, c):
    return Z[K0 - k:len(Z) - k, c]


def design(Z, j):
    feats = [np.ones(len(Z) - K0), lag(Z, 1, j), lag(Z, 2, j)]
    for p in parents[cols[j]]:
        feats += [lag(Z, k, cols.index(p)) for k in range(1, LAGP + 1)]
    return np.column_stack(feats)


Ztr = {k: std(v) for k, v in train.items()}           # standardized once (the normal file is large)
del Xn_all
models = []
for j in range(d):
    As, ys = [], []
    for k in train:
        Z = Ztr[k]
        As.append(design(Z, j))
        ys.append(Z[K0:, j])
    A, y = np.vstack(As), np.concatenate(ys)
    G = np.linalg.inv(A.T @ A + RIDGE * np.eye(A.shape[1]))
    beta = G @ A.T @ y
    r = y - A @ beta
    s = max(r.std(), 1e-6)
    e = r / s
    kurt = float(np.mean((e - e.mean()) ** 4) / max(np.var(e), 1e-12) - 3) if r.std() > 1e-9 else 0.0
    psi = np.clip(e, -CLIP, CLIP)
    q = np.minimum(e ** 2, CLIP ** 2)
    models.append(dict(beta=beta, G=G, Ginv=np.linalg.inv(G), s=s, robust=kurt > 1,
                       m_psi2=max(float(np.mean(psi ** 2)), 1e-6), m_q=float(np.mean(q)),
                       v_q=max(float(np.var(q)), 1e-6)))
print("fit %.0fs; robust statistics for %d of %d points" % (time.time() - t0, sum(m["robust"] for m in models), d),
      flush=True)

par_idx = [[cols.index(p) for p in parents[c]] for c in cols]
if OFFICIAL:
    sys.path.insert(0, os.path.dirname(HERE))
    from official_baselines import CircaRanker, baro_rank  # noqa: E402
    CIRCA = {t: CircaRanker(par_idx, tau_max=t) for t in (0, 1, 2, 3)}


def step_mask(Z):
    o = (Z < zlo - MARGIN) | (Z > zhi + MARGIN)
    M = np.zeros((len(Z) - K0, d), bool)
    for j in range(d):
        for p in par_idx[j]:
            for k in range(0, LAGP + 1):
                M[:, j] |= o[K0 - k:len(Z) - k, p]
    return M


def window_pvalues(Z, starts, support=False):
    starts = np.asarray(starts)
    P = np.empty((len(starts), d))
    idx = starts[:, None] - K0 + np.arange(L)[None, :]
    SM = step_mask(Z) if support else None
    for j in range(d):
        m = models[j]
        A = design(Z, j)
        r = Z[K0:, j] - A @ m["beta"]
        mw = SM[:, j][idx] if SM is not None else None
        if m["robust"]:
            h = np.einsum("ti,ij,tj->t", A, m["G"], A)
            e = (r / (m["s"] * np.sqrt(1 + h)))[idx]
            if mw is not None:
                e = np.where(mw, 0.0, e)
            zm = np.clip(e, -CLIP, CLIP).sum(1) / math.sqrt(L * m["m_psi2"])
            zv = (np.minimum(e ** 2, CLIP ** 2).sum(1) - L * m["m_q"]) / math.sqrt(L * m["v_q"])
            pmean = 2 * norm.sf(np.abs(zm))
            if mw is not None:
                pmean = np.where(mw.any(1), 1.0, pmean)
            P[:, j] = np.minimum(1, 2 * np.minimum(pmean, norm.sf(zv)))
        else:
            Aw = A[idx]
            rw = r[idx]
            if mw is not None:
                Aw = np.where(mw[..., None], 0.0, Aw)
                rw = np.where(mw, 0.0, rw)
            one = Aw.sum(1)
            zm = rw.sum(1) / (m["s"] * np.sqrt(L + np.einsum("ni,ij,nj->n", one, m["G"], one)))
            Atr = np.einsum("nlp,nl->np", Aw, rw)
            K = np.linalg.solve(m["Ginv"][None] + np.einsum("nlp,nlq->npq", Aw, Aw), Atr[..., None])[..., 0]
            Q = ((rw ** 2).sum(1) - (Atr * K).sum(1)) / m["s"] ** 2
            pmean = 2 * norm.sf(np.abs(zm))
            if mw is not None:
                pmean = np.where(mw.any(1), 1.0, pmean)
            P[:, j] = np.minimum(1, 2 * np.minimum(pmean, chi2.sf(Q, L)))
    return P


def marginal_pvalues(Z, starts, wm_sd):
    starts = np.asarray(starts)
    idx = starts[:, None] + np.arange(L)[None, :]
    m = Z[idx].mean(1) / wm_sd
    return 2 * norm.sf(np.abs(m))


def normal_starts(lab, n, step):
    near = np.convolve(lab, np.ones(1201), mode="same") > 0
    return np.array([s_ for s_ in range(K0 + 1, n - L, step) if not near[s_:s_ + L].any()], dtype=int)



# ----------------------------------------------------------------------------- PAST-ONLY CALIBRATION (v14 analysis)
# Every incident and every normal check window is scored against stage-1 reference windows and calibrated on
# calibration windows of the attack file that end before its onset (the same attack-free windows, >= 10 minutes from
# any attack, L + GAP apart and split into reference / calibration / check thirds as in the frozen evaluator).
CAL = "past"
Za = std(tests["attack"]["X"])
lab_a = tests["attack"]["attack"].copy()
ta = tests["attack"]["t"]


def row_of(stamp):
    return int((dt.datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S") - START).total_seconds())


lab_near = lab_a.copy()                                      # as in wadi_eval.py: the table-corrected interval
for aid_, end_ in TABLE_END.items():
    st_ = [a for a in ATTACKS if a[0] == aid_][0][1]
    lab_near[row_of(st_):row_of(end_) + 1] = 1
st_all = normal_starts(lab_near, len(Za), L + GAP)
P_RAW = window_pvalues(Za, st_all)
P_RAW_MASKED = window_pvalues(Za, st_all, support=True)
ROLE = np.arange(len(st_all)) % 3
print("normal windows %d, %.0fs" % (len(st_all), time.time() - t0), flush=True)


def past(s):
    return st_all + L <= s


def stage1_against(ref_raw, Praw):
    ref_sorted = np.sort(-np.log(np.maximum(ref_raw, 1e-300)), axis=0)
    s_ = -np.log(np.maximum(Praw, 1e-300))
    ge = len(ref_sorted) - np.stack([np.searchsorted(ref_sorted[:, j], s_[:, j], side="left") for j in range(d)], axis=1)
    return (1 + ge) / (len(ref_sorted) + 1)


def pval(t_cal, t):
    return (1 + (t_cal <= t).sum()) / (len(t_cal) + 1)


masks = {g: np.isin(np.arange(d), gidx[g], invert=True) for g in gnames}
# ----------------------------------------------------------------------------- attacks
onsets = np.where(np.diff(np.r_[0, lab_a]) == 1)[0]
ATT_ITER = []
for a in ATTACKS:
    aid, start, _ = a
    r = row_of(start)
    near_on = onsets[np.abs(onsets - r) < 90]
    if aid in TABLE_END:                                   # label misplaced: the table time and interval
        s_, dur_ = r, row_of(TABLE_END[aid]) - r + 1
    else:
        assert len(near_on) == 1, (aid, near_on)
        s_ = int(near_on[0])
        dur_ = int(np.argmin(lab_a[s_:] == 1))
    ATT_ITER.append(("W%02d" % aid, s_, dur_, sorted(attack_targets(a)[0]), sorted(attack_targets(a)[1])))
assert len({x[1] for x in ATT_ITER}) == len(ATT_ITER) == 14

recs, undetected = [], []
ZMAX = np.abs(Za).max(axis=1)
for aid, s0, dur, units_, pts in ATT_ITER:
    s_on = s0
    if ALARM == "det":
        hits = np.where(ZMAX[s0:s0 + dur] > C_DET)[0]
        if len(hits) == 0:
            undetected.append(aid)
            continue
        s0 = s0 + int(hits[0]) + 1
    ctrls = set(units_)
    pm = past(s_on)
    ref_m, cal_m = pm & (ROLE == 0), pm & (ROLE == 1)
    w0 = max(s0 - 16, 0)
    Zs, s0s = Za[w0:s0 + L + 1], s0 - w0
    raw = window_pvalues(Zs, [s0s], support=True)
    if ref_m.sum() >= 1 and cal_m.sum() >= 1:
        P_cal = stage1_against(P_RAW[ref_m], P_RAW[cal_m])
        pc = stage1_against(P_RAW[ref_m], raw)[0]
        T = {g: float(pc[masks[g]].min()) for g in gnames}
        C = [g for g in gnames if pval(P_cal[:, masks[g]].min(1), T[g]) > ALPHA]
        p0 = pval(P_cal.min(1), float(pc.min()))
    else:
        T, C, p0 = {}, list(gnames), 1.0
    recs.append(dict(id=aid, window_start=int(s0 - s_on), ctrls=sorted(ctrls), n_roots=len(ctrls),
                     n_ref=int(ref_m.sum()), n_cal=int(cal_m.sum()), T=T, C=C, p0=float(p0)))
print("attacks scored %.0fs" % (time.time() - t0), flush=True)
null_p0, null_ncal = [], []
for k in np.where(ROLE == 2)[0]:
    pm = past(st_all[k])
    ref_m, cal_m = pm & (ROLE == 0), pm & (ROLE == 1)
    if ref_m.sum() < 1 or cal_m.sum() < 1:
        continue
    P_cal = stage1_against(P_RAW[ref_m], P_RAW[cal_m])
    pc = stage1_against(P_RAW[ref_m], P_RAW_MASKED[k:k + 1])[0]
    null_p0.append(pval(P_cal.min(1), float(pc.min())))
    null_ncal.append(int(cal_m.sum()))


def cp(k, m):
    lo = 0.0 if k == 0 else beta_dist.ppf(0.025, k, m - k + 1)
    hi = 1.0 if k == m else beta_dist.ppf(0.975, k + 1, m - k)
    return [float(lo), float(hi)]


one = [r for r in recs if r["n_roots"] == 1]
cov1 = [r["ctrls"][0] in r["C"] for r in one]
np0, nnc = np.array(null_p0), np.array(null_ncal)
res = dict(L=L, cal=CAL, alarm=ALARM, components=gnames, n_single=len(one),
           culprit_single=dict(cov=float(np.mean(cov1)), ci=cp(sum(cov1), len(cov1)),
                               size=float(np.mean([len(r["C"]) for r in one])),
                               empty=float(np.mean([len(r["C"]) == 0 for r in one])),
                               singleton=float(np.mean([len(r["C"]) == 1 for r in one])),
                               all_units=float(np.mean([len(r["C"]) == len(gnames) for r in one]))),
           n_cal_single=dict(min=int(min(r["n_cal"] for r in one)), median=float(np.median([r["n_cal"] for r in one]))),
           normal_test_windows=dict(n=len(null_p0), reject_empty_rate=float(np.mean(np0 <= ALPHA)),
                                    ci=cp(int(np.sum(np0 <= ALPHA)), len(null_p0)),
                                    n_19=int(np.sum(nnc >= 19)),
                                    reject_empty_rate_19=float(np.mean(np0[nnc >= 19] <= ALPHA)) if (nnc >= 19).any() else None,
                                    p0=[float(x) for x in null_p0], n_cal=null_ncal),
           alarm_info=dict(n_events=len(ATT_ITER), n_undetected=len(undetected), undetected=undetected),
           by_attack=recs)
json.dump(res, open(OUT, "w"), indent=1, default=float)
for k, v in res.items():
    if k != "by_attack":
        print(k, v if k != "normal_test_windows" else {kk: vv for kk, vv in v.items() if kk not in ("p0", "n_cal")})
print("done %.0fs" % (time.time() - t0))
