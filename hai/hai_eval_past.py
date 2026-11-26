"""PAST-ONLY CALIBRATION VARIANT (v14 analysis; the frozen evaluator is hai_eval.py).

Every incident and every normal check window is scored against stage-1 reference windows and calibrated on
calibration windows that end before its onset: the attack-free windows of the attack files (>= 10 minutes from any
attack, L + GAP apart, interleaved into reference / calibration / check thirds exactly as in hai_eval.py), restricted
to the past. Models are fit on the normal files as in hai_eval.py. Only CULPRIT (label-free) is scored.

Usage: python3 -I hai_eval_past.py <hai repo dir> <out json> L 20.07|21.03 [onset|det]

Original docstring of hai_eval.py follows.

CULPRIT on HAI 21.03: 50 attacks (28 on one control loop, 22 on two), components = control loops.

Models: every point is regressed (least squares, standardized units) on its own two lags and its documented parents
at lag one (hai_spec.EDGES); fit on train1 + train2, calibrated on non-overlapping windows of train3. The alarm
window starts at the labeled attack onset (an oracle detector) and lasts L seconds (1 Hz).
Stage-1 p-values use the exact Gaussian window statistics, or clipped statistics for points whose training residuals
are heavy-tailed (excess kurtosis > 1), chosen from training data only.

Stage 1 can also rank each point's window statistic against a first half of the calibration windows (mode "rank"),
which makes every point's p-value uniform under normal operation whatever its residual law; stage 2 then calibrates
the alibi statistic on the second half.

Usage: python3 -I hai_eval.py <hai repo dir> <out json> [L] [stage1: param|rank]
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import chi2, norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hai_spec import ATTACKS, COMPONENTS, CONVERSIONS, EDGES, attack_targets  # noqa: E402

ROOT, OUT = sys.argv[1], sys.argv[2]
L = int(sys.argv[3])
STAGE1 = "rank"
MODEL = "lin1"          # lin1 | lin3 | quad1 | quad3
LAGP = 3 if MODEL.endswith("3") else 1                        # parent lags
QUAD = MODEL.startswith("quad")                               # squares and pairwise products at lag one
K0 = max(2, LAGP)                                             # first usable row
LEVEL = "unit"         # loop | process (P1, P2, P3, P4)
# support-restricted alibis: a point whose documented parents leave the range seen in the fitting data during the
# window cannot vouch for itself (its p-value is set to 1); "none" keeps every point
ENV = "step"           # none | range
MARGIN = 0.0    # slack beyond the fitted range, in parent sd units
# model specification read from the documentation: "base" = first-pass graph, every point an ARX model;
# "doc2" = second pass: three documented edges added and documented conversions modeled as static functions
SPEC = "copy"
ALPHA, GAP, RIDGE, CLIP = 0.10, 60, 1e-3, 2.5
# CULPRIT_OFFICIAL=1: also rank units with the authors' CIRCA (RHT + DA, every tau_max in 0..3) and BARO
# (RobustScorer) on the same windows; their normal pattern is learned on the HIST seconds before the onset (cut at
# the end of any earlier attack). CULPRIT_CIRCA_TAU fixes tau_max (held-out runs use the one picked on 21.03).
OFFICIAL = False
HIST = 600
LABELS = ("time", "attack", "attack_P1", "attack_P2", "attack_P3")


VERSION = sys.argv[4]   # 21.03 (development) | 20.07 (held out)
# where the window opens: "onset" = the labeled attack onset (fixed by the attack schedule, an oracle alarm);
# "det" = right after the first alarm of a detector at or after the onset (same rule as synth.py exp_alarm: some
# |z| exceeds the 99.9% quantile of max_j |z_j| on the fitting data). The window then holds no sample the
# detector used, so the alarm time is a stopping time and the window's innovations are fresh.
ALARM = sys.argv[5] if len(sys.argv) > 5 else "onset"
# HAI 20.07 names for the 21.03 points it has (point table of the technical details); the other 20 points are absent
NAME_2007 = {"P2_AutoGO": "P2_Auto", "P2_Emerg": "P2_Emgy", "P2_OnOff": "P2_On", "P2_ASD": "P2_SD01",
             "P2_VT01": "P2_VT01e", "P3_LIT01": "P3_LT01"}


def load(name):
    if VERSION == "20.07":
        df = pd.read_csv(os.path.join(ROOT, "hai-20.07", name + ".csv.gz"), sep=";")
    else:
        df = pd.read_csv(os.path.join(ROOT, "hai-21.03", name + ".csv.gz"))
    df["time"] = pd.to_datetime(df["time"])
    return df


t0 = time.time()
if VERSION == "20.07":
    train = {k: load(k) for k in ["train1", "train2"]}
    tests = {k: load(k) for k in ["test1", "test2"]}
    # rename the 21.03 graph to 20.07 points; an absent point is projected out (its parents feed its children)
    _ren = lambda p: NAME_2007.get(p, p)
    _present = set(c for c in train["train1"].columns if c not in LABELS)
    COMPONENTS = {g: [_ren(p) for p in ps if _ren(p) in _present] for g, ps in COMPONENTS.items()}
    _E = {(_ren(a), _ren(b)) for a, b in EDGES[:-3]}
    for _m in sorted({x for e in _E for x in e} - _present):
        _ins = {a for a, b in _E if b == _m}
        _outs = {b for a, b in _E if a == _m}
        _E = {(a, b) for a, b in _E if _m not in (a, b)} | {(a, c) for a in _ins for c in _outs if a != c}
    EDGES = sorted(_E) + [("__pad__", "__pad__")] * 3          # the last three slots stand for the doc2 edges
    CONVERSIONS = {_ren(c): (_ren(s), k) for c, (s, k) in CONVERSIONS.items() if _ren(c) in _present}
else:
    train = {k: load(k) for k in ["train1", "train2", "train3"]}
    tests = {k: load(k) for k in ["test1", "test2", "test3", "test4", "test5"]}
cols = [c for c in train["train1"].columns if c not in LABELS]
# physical units from the documentation: the pressure, level and flow loops share one water circuit (main tank ->
# pumps -> heat exchanger -> PCV01 -> LCV01 -> return tank -> FCV03 -> main tank, phy_boiler.json), the temperature
# loop runs the separate heating circuit, and the speed and trip loops act on one rotor
UNITS = {"P1-main": ["P1-PC", "P1-LC", "P1-FC", "P1-other"], "P1-heat": ["P1-TC"], "P2-rotor": ["P2-SC", "P2-TC"],
         "P3": ["P3-LC"], "P4-STM": ["P4-STM"], "P4-HTM": ["P4-HTM"], "P4-grid": ["P4-grid"]}
unit_of = {lp: u for u, lps in UNITS.items() for lp in lps}
if LEVEL == "process":
    COMPONENTS = {pr: [p for ps in COMPONENTS.values() for p in ps if p.startswith(pr + "_")]
                  for pr in ("P1", "P2", "P3", "P4")}
elif LEVEL == "unit":
    COMPONENTS = {u: [p for lp in lps for p in COMPONENTS[lp]] for u, lps in UNITS.items()}
# SPEC "copy": a point the documentation describes as a converted copy of another point (the HIL's steam pressure
# and temperature are the boiler's pressure and temperature re-encoded) belongs to the component of its source
if SPEC == "copy":
    _src_comp = {p: g for g, ps in COMPONENTS.items() for p in ps}
    for _c, (_s, _k) in CONVERSIONS.items():
        _from, _to = _src_comp[_c], _src_comp[_s]
        if _from != _to:
            COMPONENTS = {g: ([p for p in ps if p != _c] + ([_c] if g == _to else [])) for g, ps in COMPONENTS.items()}
            _src_comp = {p: g for g, ps in COMPONENTS.items() for p in ps}
comp_of = {p: g for g, ps in COMPONENTS.items() for p in ps}
missing = [c for c in cols if c not in comp_of]
assert not missing, missing
gnames = list(COMPONENTS)
gidx = {g: [cols.index(p) for p in COMPONENTS[g] if p in cols] for g in gnames}
parents = {c: [] for c in cols}
CONV = dict(CONVERSIONS) if SPEC == "doc2" else {}
assert not (VERSION == "20.07" and SPEC == "doc2")
for a, b in (EDGES if SPEC == "doc2" else EDGES[:-3]):
    assert a in cols and b in cols, (a, b)
    parents[b].append(a)
d = len(cols)
print("loaded %.0fs, %d points, %d components" % (time.time() - t0, d, len(gnames)), flush=True)
if VERSION == "20.07":
    print("20.07 graph: %d edges; parents of P2_SIT01 %s, P1_B2016 %s, P4_ST_PO %s, P1_FT01 %s" % (
        sum(len(v) for v in parents.values()), parents["P2_SIT01"], parents["P1_B2016"], parents["P4_ST_PO"],
        parents["P1_FT01"]), flush=True)
    print("components:", {g: len(v) for g, v in COMPONENTS.items()}, flush=True)

fit_raw = np.vstack([train["train1"][cols].values, train["train2"][cols].values])
mu = fit_raw.mean(axis=0)
sd = fit_raw.std(axis=0)
sd[sd < 1e-9] = 1.0                              # constant points keep raw units
zlo, zhi = (fit_raw.min(axis=0) - mu) / sd, (fit_raw.max(axis=0) - mu) / sd   # range seen when fitting
# largest one-second change seen when fitting (per point, standardized units), for the rate part of the support
dmax = np.maximum(np.abs(np.diff(train["train1"][cols].values, axis=0)).max(0),
                  np.abs(np.diff(train["train2"][cols].values, axis=0)).max(0)) / sd


def std(X):
    return (X - mu) / sd


C_DET = float(np.quantile(np.abs(std(fit_raw)).max(axis=1), 0.999))   # detector threshold, fitting data only


def lag(Z, k, c):
    """Column c of Z lagged by k, aligned to rows t = K0 .. T-1."""
    return Z[K0 - k:len(Z) - k, c]


def design(Z, j):
    """Rows t >= K0: [1, z_j(t-1), z_j(t-2), parents at lags 1..LAGP (+ squares and products at lag one)].
    A documented conversion is [1, g(x(t)), g(x(t-1)), g(x(t-2))] of its source x, g = sqrt of the raw value or
    the identity."""
    if cols[j] in CONV:
        src_, kind = CONV[cols[j]]
        c_ = cols.index(src_)
        if kind == "sqrt":
            g = np.sqrt(np.maximum(Z[:, c_] * sd[c_] + mu[c_], 0.0))
            G_ = np.column_stack([g])
            return np.column_stack([np.ones(len(Z) - K0)] + [lag(G_, k, 0) for k in range(3)])
        return np.column_stack([np.ones(len(Z) - K0)] + [lag(Z, k, c_) for k in range(3)])
    base = [lag(Z, 1, j)] + [lag(Z, 1, cols.index(p)) for p in parents[cols[j]]]
    feats = [np.ones(len(Z) - K0), lag(Z, 1, j), lag(Z, 2, j)]
    for p in parents[cols[j]]:
        feats += [lag(Z, k, cols.index(p)) for k in range(1, LAGP + 1)]
    if QUAD:
        for a_ in range(len(base)):
            for b_ in range(a_, len(base)):
                feats.append(base[a_] * base[b_])
    return np.column_stack(feats)


# ----------------------------------------------------------------------------- fit on train1 + train2
models = []
for j in range(d):
    As, ys = [], []
    for k in ["train1", "train2"]:
        Z = std(train[k][cols].values)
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
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from official_baselines import CircaRanker, baro_rank  # noqa: E402
    CIRCA = {t: CircaRanker(par_idx, tau_max=t) for t in (0, 1, 2, 3)}


def step_mask(Z):
    """(T - K0, d) bool on design rows: some documented parent of point j, at a lag the model reads or at the current
    step, lies outside the range seen when fitting (plus MARGIN parent-sd). A function of the parents only."""
    o = (Z < zlo - MARGIN) | (Z > zhi + MARGIN)
    if ENV == "steprate":                                       # also: a one-second change never seen when fitting
        dz = np.vstack([np.zeros((1, d)), np.abs(np.diff(Z, axis=0))])
        o = o | (dz > dmax * (1 + MARGIN) + 1e-12)
    M = np.zeros((len(Z) - K0, d), bool)
    for j in range(d):
        for p in par_idx[j]:
            for k in range(0, (2 if cols[j] in CONV else LAGP) + 1):
                M[:, j] |= o[K0 - k:len(Z) - k, p]
    return M


def window_pvalues(Z, starts, support=False):
    """Z: standardized series (T, d); starts: window starts (rows of Z, >= 2) -> (len(starts), d) stage-1 p-values.
    support=True (test windows only, ENV == "step"): residual steps whose model inputs leave the fitted range are
    dropped (zeroed together with their design rows) while the null law keeps all L steps, so each p-value can only
    grow; calibration windows are never masked."""
    starts = np.asarray(starts)
    P = np.empty((len(starts), d))
    idx = starts[:, None] - K0 + np.arange(L)[None, :]          # rows of the design (which starts at Z row K0)
    SM = step_mask(Z) if (support and ENV in ("step", "steprate")) else None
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
            if mw is not None:                                   # a window with a dropped step: no mean test
                pmean = np.where(mw.any(1), 1.0, pmean)
            P[:, j] = np.minimum(1, 2 * np.minimum(pmean, norm.sf(zv)))
        else:
            Aw = A[idx]                                          # (n, L, p)
            rw = r[idx]                                          # (n, L)
            if mw is not None:
                Aw = np.where(mw[..., None], 0.0, Aw)
                rw = np.where(mw, 0.0, rw)
            one = Aw.sum(1)                                      # (n, p)
            zm = rw.sum(1) / (m["s"] * np.sqrt(L + np.einsum("ni,ij,nj->n", one, m["G"], one)))
            Atr = np.einsum("nlp,nl->np", Aw, rw)
            K = np.linalg.solve(m["Ginv"][None] + np.einsum("nlp,nlq->npq", Aw, Aw), Atr[..., None])[..., 0]
            Q = ((rw ** 2).sum(1) - (Atr * K).sum(1)) / m["s"] ** 2
            pmean = 2 * norm.sf(np.abs(zm))
            if mw is not None:                                   # a window with a dropped step: no mean test
                pmean = np.where(mw.any(1), 1.0, pmean)
            P[:, j] = np.minimum(1, 2 * np.minimum(pmean, chi2.sf(Q, L)))
    return P


def out_of_support(Z, starts):
    """(len(starts), d) bool: a parent of point j leaves [zlo - MARGIN, zhi + MARGIN] on the rows the window's model
    reads (s - LAGP .. s + L - 2). Always False when ENV == "none"."""
    starts = np.asarray(starts)
    M = np.zeros((len(starts), d), bool)
    if ENV == "none":
        return M
    o = (Z < zlo - MARGIN) | (Z > zhi + MARGIN)
    cs = np.vstack([np.zeros((1, d)), np.cumsum(o, axis=0)])
    anyout = (cs[starts + L - 1] - cs[starts - LAGP]) > 0
    for j in range(d):
        if par_idx[j]:
            M[:, j] = anyout[:, par_idx[j]].any(1)
    return M


def marginal_pvalues(Z, starts, wm_sd):
    """Per-point marginal test on the window mean of standardized values (per-node baseline)."""
    starts = np.asarray(starts)
    idx = starts[:, None] + np.arange(L)[None, :]
    m = Z[idx].mean(1) / wm_sd
    return 2 * norm.sf(np.abs(m))



# ----------------------------------------------------------------------------- normal windows of the attack files
CAL = "past"


def normal_starts(df, step):
    near = np.convolve(df["attack"].values, np.ones(1201), mode="same") > 0
    return np.array([s_ for s_ in range(K0 + 1, len(df) - L, step) if not near[s_:s_ + L].any()], dtype=int)


FILES = list(tests)                     # chronological order of the attack files
NW, P_RAW, P_RAW_MASKED, offset = [], [], [], 0
for fi, (f_, df_) in enumerate(tests.items()):
    Zt = std(df_[cols].values)
    st = normal_starts(df_, L + GAP)
    P_RAW.append(window_pvalues(Zt, st))                          # calibration and reference windows: never masked
    P_RAW_MASKED.append(window_pvalues(Zt, st, support=True))     # the same windows as check windows: masked
    lab3 = (np.arange(len(st)) + offset) % 3
    offset += len(st)
    NW += [(fi, int(s_), int(r_)) for s_, r_ in zip(st, lab3)]
P_RAW, P_RAW_MASKED, NW = np.vstack(P_RAW), np.vstack(P_RAW_MASKED), np.array(NW)
print("normal windows %d (%s per role), %.0fs" % (len(NW), np.bincount(NW[:, 2]).tolist(), time.time() - t0), flush=True)


def past(fi, s):
    """Normal windows that end before step s of attack file fi (earlier files entirely)."""
    return (NW[:, 0] < fi) | ((NW[:, 0] == fi) & (NW[:, 1] + L <= s))


def stage1_against(ref_raw, Praw):
    ref_sorted = np.sort(-np.log(np.maximum(ref_raw, 1e-300)), axis=0)
    s_ = -np.log(np.maximum(Praw, 1e-300))
    ge = len(ref_sorted) - np.stack([np.searchsorted(ref_sorted[:, j], s_[:, j], side="left") for j in range(d)], axis=1)
    return (1 + ge) / (len(ref_sorted) + 1)


def pval(t_cal, t):
    return (1 + (t_cal <= t).sum()) / (len(t_cal) + 1)


masks = {g: np.isin(np.arange(d), gidx[g], invert=True) for g in gnames}
PROC_UNIT = {"P1": "P1-main", "P2": "P2-rotor", "P3": "P3"}
EVENTS = []
for f_, df_ in tests.items():
    lab_ = df_["attack"].values
    for s_ in np.where(np.diff(np.r_[0, lab_]) == 1)[0]:
        EVENTS.append((f_, int(s_)))
ATT_ITER = [("E%02d" % (i + 1), f_, s_) for i, (f_, s_) in enumerate(EVENTS)]
ZMAX = {f_: np.abs(std(df_[cols].values)).max(axis=1) for f_, df_ in tests.items()} if ALARM == "det" else {}
recs, undetected = [], []
for aid, f, s0 in ATT_ITER:
    df = tests[f]
    fi = FILES.index(f)
    s_on = s0
    if ALARM == "det":
        lab_ = df["attack"].values
        dur_lab = int(np.argmin(lab_[s0:] == 1)) if (lab_[s0:] == 0).any() else len(lab_) - s0
        hits = np.where(ZMAX[f][s0:s0 + dur_lab] > C_DET)[0]
        if len(hits) == 0:
            undetected.append(aid)
            continue
        s0 = s0 + int(hits[0]) + 1
    on_ = [p for p in ("P1", "P2", "P3") if df["attack_" + p].values[s0:s0 + L].any()]
    ctrls = {PROC_UNIT[p] for p in on_}
    pm = past(fi, s_on)
    ref_m, cal_m = pm & (NW[:, 2] == 0), pm & (NW[:, 2] == 1)
    Z = std(df[cols].values)
    raw = window_pvalues(Z, [s0], support=True)
    if ref_m.sum() >= 1 and cal_m.sum() >= 1:
        P_cal = stage1_against(P_RAW[ref_m], P_RAW[cal_m])
        pc = stage1_against(P_RAW[ref_m], raw)[0]
        T = {g: float(pc[masks[g]].min()) for g in gnames}
        C = [g for g in gnames if pval(P_cal[:, masks[g]].min(1), T[g]) > ALPHA]
        p0 = pval(P_cal.min(1), float(pc.min()))
    else:                                                    # nothing to calibrate on yet: no one can be cleared
        T, C, p0 = {}, list(gnames), 1.0
    recs.append(dict(id=aid, file=f, onset=str(df["time"].iloc[s_on]), window_start=int(s0 - s_on), ctrls=sorted(ctrls),
                     n_roots=len(ctrls), n_ref=int(ref_m.sum()), n_cal=int(cal_m.sum()), T=T, C=C, p0=float(p0)))
print("attacks scored %.0fs" % (time.time() - t0), flush=True)

# normal check windows, each calibrated on its own past
chk = np.where(NW[:, 2] == 2)[0]
null_p0, null_ncal = [], []
for k in chk:
    pm = past(NW[k, 0], NW[k, 1])
    ref_m, cal_m = pm & (NW[:, 2] == 0), pm & (NW[:, 2] == 1)
    if ref_m.sum() < 1 or cal_m.sum() < 1:
        continue
    P_cal = stage1_against(P_RAW[ref_m], P_RAW[cal_m])
    pc = stage1_against(P_RAW[ref_m], P_RAW_MASKED[k:k + 1])[0]
    null_p0.append(pval(P_cal.min(1), float(pc.min())))
    null_ncal.append(int(cal_m.sum()))
print("check windows scored %.0fs" % (time.time() - t0), flush=True)


def cp(k, m):
    lo = 0.0 if k == 0 else beta_dist.ppf(0.025, k, m - k + 1)
    hi = 1.0 if k == m else beta_dist.ppf(0.975, k + 1, m - k)
    return [float(lo), float(hi)]


one = [r for r in recs if r["n_roots"] == 1]
cov1 = [r["ctrls"][0] in r["C"] for r in one]
res = dict(L=L, cal=CAL, version=VERSION, alarm=ALARM, components=gnames, n_single=len(one),
           culprit_single=dict(cov=float(np.mean(cov1)), ci=cp(sum(cov1), len(cov1)),
                               size=float(np.mean([len(r["C"]) for r in one])),
                               empty=float(np.mean([len(r["C"]) == 0 for r in one])),
                               singleton=float(np.mean([len(r["C"]) == 1 for r in one])),
                               all_units=float(np.mean([len(r["C"]) == len(gnames) for r in one]))),
           n_cal_single=dict(min=int(min(r["n_cal"] for r in one)), median=float(np.median([r["n_cal"] for r in one]))),
           normal_test_windows=dict(n=len(null_p0), reject_empty_rate=float(np.mean(np.array(null_p0) <= ALPHA)),
                                    ci=cp(int(np.sum(np.array(null_p0) <= ALPHA)), len(null_p0)),
                                    n_cal_min=int(min(null_ncal)) if null_ncal else 0,
                                    # windows whose past holds >= 19 calibration windows, so that p <= alpha is reachable
                                    n_19=int(np.sum(np.array(null_ncal) >= 19)),
                                    reject_empty_rate_19=float(np.mean(np.array(null_p0)[np.array(null_ncal) >= 19] <= ALPHA)),
                                    p0=[float(x) for x in null_p0], n_cal=null_ncal),
           alarm_info=dict(n_events=len(ATT_ITER), n_undetected=len(undetected), undetected=undetected),
           by_attack=recs)
json.dump(res, open(OUT, "w"), indent=1, default=float)
for k, v in res.items():
    if k != "by_attack":
        print(k, v)
print("done %.0fs" % (time.time() - t0))
