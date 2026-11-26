"""CULPRIT on HAI 21.03: 50 attacks (28 on one control loop, 22 on two), components = control loops.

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

sys.path.insert(0, "./hai")
from hai_spec import ATTACKS, COMPONENTS, CONVERSIONS, EDGES, attack_targets  # noqa: E402

ROOT, OUT = sys.argv[1], sys.argv[2]
L = int(sys.argv[3]) if len(sys.argv) > 3 else 60
STAGE1 = sys.argv[4] if len(sys.argv) > 4 else "rank"
MODEL = sys.argv[5] if len(sys.argv) > 5 else "lin1"          # lin1 | lin3 | quad1 | quad3
LAGP = 3 if MODEL.endswith("3") else 1                        # parent lags
QUAD = MODEL.startswith("quad")                               # squares and pairwise products at lag one
K0 = max(2, LAGP)                                             # first usable row
LEVEL = sys.argv[6] if len(sys.argv) > 6 else "loop"         # loop | process (P1, P2, P3, P4)
# support-restricted alibis: a point whose documented parents leave the range seen in the fitting data during the
# window cannot vouch for itself (its p-value is set to 1); "none" keeps every point
ENV = sys.argv[7] if len(sys.argv) > 7 else "none"           # none | range
MARGIN = float(sys.argv[8]) if len(sys.argv) > 8 else 0.0    # slack beyond the fitted range, in parent sd units
# model specification read from the documentation: "base" = first-pass graph, every point an ARX model;
# "doc2" = second pass: three documented edges added and documented conversions modeled as static functions
SPEC = sys.argv[10] if len(sys.argv) > 10 else "base"
ALPHA, GAP, RIDGE, CLIP = 0.10, 60, 1e-3, 2.5
# CULPRIT_OFFICIAL=1: also rank units with the authors' CIRCA (RHT + DA, every tau_max in 0..3) and BARO
# (RobustScorer) on the same windows; their normal pattern is learned on the HIST seconds before the onset (cut at
# the end of any earlier attack). CULPRIT_CIRCA_TAU fixes tau_max (held-out runs use the one picked on 21.03).
OFFICIAL = os.environ.get("CULPRIT_OFFICIAL", "0") == "1"
HIST = 600
LABELS = ("time", "attack", "attack_P1", "attack_P2", "attack_P3")


VERSION = sys.argv[11] if len(sys.argv) > 11 else "21.03"   # 21.03 (development) | 20.07 (held out)
# where the window opens: "onset" = the labeled attack onset (fixed by the attack schedule, an oracle alarm);
# "det" = right after the first alarm of a detector at or after the onset (same rule as synth.py exp_alarm: some
# |z| exceeds the 99.9% quantile of max_j |z_j| on the fitting data). The window then holds no sample the
# detector used, so the alarm time is a stopping time and the window's innovations are fresh.
ALARM = sys.argv[12] if len(sys.argv) > 12 else "onset"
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
    sys.path.insert(0, ".")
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


# ----------------------------------------------------------------------------- calibration windows
# CAL == "train3": non-overlapping windows of train3 (odd -> stage-1 reference, even -> stage 2).
# CAL == "test": normal operation of the test period itself, every window at least 10 minutes from any attack,
# interleaved into stage-1 reference / stage-2 calibration / held-out check (A3 is then about the same weeks).
CAL = sys.argv[9] if len(sys.argv) > 9 else "train3"


def normal_starts(df, step):
    near = np.convolve(df["attack"].values, np.ones(1201), mode="same") > 0
    return np.array([s_ for s_ in range(K0 + 1, len(df) - L, step) if not near[s_:s_ + L].any()], dtype=int)


check_sets = []                                                  # (file, starts) for the normal-window check
if CAL == "train3":
    Zc = std(train["train3"][cols].values)
    cstarts = np.arange(K0, len(Zc) - L, L + GAP)
    P_raw = window_pvalues(Zc, cstarts)
    wm_sd = Zc[cstarts[:, None] + np.arange(L)[None, :]].mean(1).std(0) + 1e-9
    ref_raw, cal_raw = P_raw[1::2], P_raw[0::2]
    for f_, df_ in tests.items():
        check_sets.append((f_, normal_starts(df_, 600)))
    print("calibration windows leaving the fitted range at some parent: %.3f"
          % out_of_support(Zc, cstarts).any(1).mean(), flush=True)
else:
    Ps, labs3, wms, offset = [], [], [], 0
    for f_, df_ in tests.items():
        Zt = std(df_[cols].values)
        st = normal_starts(df_, L + GAP)
        Ps.append(window_pvalues(Zt, st))
        wms.append(Zt[st[:, None] + np.arange(L)[None, :]].mean(1))
        lab3 = (np.arange(len(st)) + offset) % 3
        offset += len(st)
        labs3.append(lab3)
        check_sets.append((f_, st[lab3 == 2]))
    P_raw, lab3 = np.vstack(Ps), np.concatenate(labs3)
    ref_raw, cal_raw = P_raw[lab3 == 0], P_raw[lab3 == 1]
    wm_sd = np.vstack(wms).std(0) + 1e-9
if STAGE1 == "rank":
    # stage 1: ranks of -log p per point against the reference windows; stage 2 on the calibration windows
    ref_sorted = np.sort(-np.log(np.maximum(ref_raw, 1e-300)), axis=0)

    def stage1(Praw):
        s_ = -np.log(np.maximum(Praw, 1e-300))
        ge = len(ref_sorted) - np.stack([np.searchsorted(ref_sorted[:, j], s_[:, j], side="left")
                                          for j in range(d)], axis=1)
        return (1 + ge) / (len(ref_sorted) + 1)

    P_cal = stage1(cal_raw)
else:
    def stage1(Praw):
        return Praw

    P_cal = cal_raw
# calibration is never masked: masking a test window can then only raise its p-values
n = len(P_cal)


def test_pvalues(Z, starts):
    """CULPRIT's alibi p-values on test windows under the chosen support rule."""
    if ENV in ("step", "steprate"):
        return stage1(window_pvalues(Z, starts, support=True))
    Pt = stage1(window_pvalues(Z, starts))
    return np.where(out_of_support(Z, starts), 1.0, Pt) if ENV == "range" else Pt
print("calibration: %d windows (stage 1 %s), %.0fs" % (n, STAGE1, time.time() - t0), flush=True)

masks = {g: np.isin(np.arange(d), gidx[g], invert=True) for g in gnames}
T_cal = {g: P_cal[:, masks[g]].min(1) for g in gnames}
pairs = list(itertools.combinations(gnames, 2))
T_cal_pair = {pr: P_cal[:, masks[pr[0]] & masks[pr[1]]].min(1) for pr in pairs}
T_cal_empty = P_cal.min(1)


def pval(t_cal, t):
    return (1 + (t_cal <= t).sum()) / (len(t_cal) + 1)


def bh(p, q):
    o = np.argsort(p)
    ok = np.where(p[o] <= q * np.arange(1, len(p) + 1) / len(p))[0]
    return set(o[: ok.max() + 1].tolist()) if len(ok) else set()


# ----------------------------------------------------------------------------- attacks
# 21.03: the documented timetable (target loops and points). 20.07: every labeled attack event. At the unit and
# process levels the culprits of a window are the processes whose own attack label is on inside that window (both
# versions), so a second attack that starts after the window closes is not counted.
PROC_UNIT = {"P1": "P1-main", "P2": "P2-rotor", "P3": "P3"}
# No attack in either release targets P1-TC: the attack timetables in hai_dataset_technical_details.pdf list only
# P1-PC/LC/FC, P2-SC/TC and P3-LC controllers (20.07 rows: P1-PC 15, P1-LC 13, P1-FC 8, P2-SC 10, P3-LC 11), so every P1
# attack lands in the water circuit unit.
EVENTS = []
for f_, df_ in tests.items():
    lab_ = df_["attack"].values
    for s_ in np.where(np.diff(np.r_[0, lab_]) == 1)[0]:
        EVENTS.append((f_, int(s_)))
if VERSION == "20.07":
    assert LEVEL in ("unit", "process") and CAL == "test"
    ATT_ITER = [("E%02d" % (i + 1), f_, s_, None, [], []) for i, (f_, s_) in enumerate(EVENTS)]
else:
    ATT_ITER = []
    for a in ATTACKS:
        aid, f_, start, dur, _ = a
        df_ = tests[f_]
        onsets = np.array([s_ for ff, s_ in EVENTS if ff == f_])
        ts = pd.Timestamp("2020-" + start)
        s_ = int(onsets[np.argmin(np.abs((df_["time"].values[onsets] - np.datetime64(ts)) / np.timedelta64(1, "s")))])
        assert abs((df_["time"].iloc[s_] - ts).total_seconds()) < 90, (aid, df_["time"].iloc[s_])
        ATT_ITER.append((aid, f_, s_, dur, sorted(attack_targets(a)[0]), sorted(attack_targets(a)[1])))
    assert len({(x[1], x[2]) for x in ATT_ITER}) == len(EVENTS) == 50
recs, undetected, delays = [], [], []
ZMAX = {f_: np.abs(std(df_[cols].values)).max(axis=1) for f_, df_ in tests.items()} if ALARM == "det" else {}
for aid, f, s0, dur, loops_, pts in ATT_ITER:
    df = tests[f]
    s_on = s0
    if ALARM == "det":
        lab_ = df["attack"].values
        dur_lab = int(np.argmin(lab_[s0:] == 1)) if (lab_[s0:] == 0).any() else len(lab_) - s0
        hits = np.where(ZMAX[f][s0:s0 + dur_lab] > C_DET)[0]
        if len(hits) == 0:                                       # no alarm while the attack runs
            undetected.append(aid)
            continue
        delays.append(int(hits[0]))
        s0 = s0 + int(hits[0]) + 1                               # the window opens right after the alarm second
    if LEVEL == "loop":
        ctrls = set(loops_)
    else:
        on_ = [p for p in ("P1", "P2", "P3") if df["attack_" + p].values[s0:s0 + L].any()]
        ctrls = {PROC_UNIT[p] for p in on_} if LEVEL == "unit" else set(on_)
        if dur is None:
            lab_ = df["attack"].values
            dur = int(np.argmin(lab_[s_on:] == 1)) if (lab_[s_on:] == 0).any() else len(lab_) - s_on
    pts = set(pts)
    Z = std(df[cols].values)
    p = stage1(window_pvalues(Z, [s0]))[0]                      # unmasked: used by the BH and ranking baselines
    pc = test_pvalues(Z, [s0])[0]                                # CULPRIT's alibi p-values
    if ENV in ("step", "steprate"):
        sm = step_mask(Z)[s0 - K0:s0 - K0 + L]
        msk = sm.any(0)
        mfrac = {cols[k]: round(float(sm[:, k].mean()), 2) for k in np.where(msk)[0]}
    else:
        msk = out_of_support(Z, [s0])[0]
        mfrac = {cols[k]: 1.0 for k in np.where(msk)[0]}
    pm = marginal_pvalues(Z, [s0], wm_sd)[0]
    T = {g: float(pc[masks[g]].min()) for g in gnames}
    C = [g for g in gnames if pval(T_cal[g], T[g]) > ALPHA]
    S2 = [pr for pr in pairs if pval(T_cal_pair[pr], float(pc[masks[pr[0]] & masks[pr[1]]].min())) > ALPHA]
    p0 = pval(T_cal_empty, float(pc.min()))
    khat = 0 if p0 > ALPHA else (1 if C else (2 if S2 else 3))
    gscore = {g: (float(p[gidx[g]].min()), -float(-np.log(np.maximum(p[gidx[g]], 1e-300)).max())) for g in gnames}
    order = sorted(gnames, key=lambda g: gscore[g])
    gm = {g: float(pm[gidx[g]].min()) for g in gnames}
    order_m = sorted(gnames, key=lambda g: gm[g])
    extra = {}
    if OFFICIAL:
        att_before = np.where(df["attack"].values[:s_on] == 1)[0]
        h0 = max(s_on - HIST, int(att_before[-1]) + 1 if len(att_before) else 0, 0)
        hist_, wnd_ = Z[h0:s_on], Z[s0:s0 + L]

        def unit_order(o):          # a unit ranks where its best point ranks
            return sorted(gnames, key=lambda g: min(o.index(k) for k in gidx[g]))
        rc = {}
        for t_, ck in CIRCA.items():
            oc = unit_order(ck.rank(hist_, wnd_))
            rc[str(t_)] = [oc.index(g) + 1 for g in sorted(ctrls)]
        ob = unit_order(baro_rank(hist_, wnd_))
        extra = dict(root_rank_circa=rc, root_rank_baro=[ob.index(g) + 1 for g in sorted(ctrls)],
                     hist_len=int(s_on - h0))
    recs.append(dict(
        id=aid, file=f, onset=str(df["time"].iloc[s_on]), window_start=int(s0 - s_on), duration=dur,
        ctrls=sorted(ctrls), points=sorted(pts),
        n_roots=len(ctrls), T=T, C=C, S2=[list(x) for x in S2], khat=khat,
        root_rank=[order.index(g) + 1 for g in sorted(ctrls)], root_rank_m=[order_m.index(g) + 1 for g in sorted(ctrls)],
        order=order, order_m=order_m,
        bh_cond=sorted({comp_of[cols[k]] for k in bh(p, ALPHA)}), bh_marg=sorted({comp_of[cols[k]] for k in bh(pm, ALPHA)}),
        top_points=[cols[k] for k in np.argsort(p)[:5]], top_p=[float(x) for x in np.sort(p)[:5]],
        # diagnostics: the point outside each true culprit that sets T, and points leaving the fitted range (sd units)
        offender={g: cols[int(np.where(masks[g])[0][np.argmin(pc[masks[g]])])] for g in sorted(ctrls)},
        masked=[cols[k] for k in np.where(msk)[0]], masked_frac=mfrac, **extra,
        out_range={cols[k]: float(v) for k, v in enumerate(np.maximum(Z[s0:s0 + L] - zhi, zlo - Z[s0:s0 + L]).max(0))
                   if v > 0}))
print("attacks scored %.0fs" % (time.time() - t0), flush=True)

# normal windows inside the test files (at least 10 minutes away from any attack): is (A3) plausible?
null_p0, null_single = [], []
for f, st in check_sets:
    if len(st) == 0:
        continue
    Z = std(tests[f][cols].values)
    Pn = test_pvalues(Z, st)
    for row in Pn:
        null_p0.append(pval(T_cal_empty, float(row.min())))

# false alarms: the detector's alarms in normal operation (>= 10 minutes from any attack, one alarm per L + GAP
# seconds); the window after each alarm should be rejected (some mechanism broken) at rate about ALPHA
fa_p0, fa_hours = [], 0.0
if ALARM == "det":
    for f, df in tests.items():
        near = np.convolve(df["attack"].values, np.ones(1201), mode="same") > 0
        fa_hours += float((~near).sum()) / 3600
        starts, nxt = [], K0 + 2
        for t in np.where(ZMAX[f] > C_DET)[0]:
            if t >= nxt and t + L + 1 < len(df) and not near[t - 2:t + L + 1].any():
                starts.append(int(t) + 1)
                nxt = t + L + GAP
        if starts:
            Pn = test_pvalues(std(df[cols].values), starts)
            fa_p0 += [pval(T_cal_empty, float(row.min())) for row in Pn]

# ----------------------------------------------------------------------------- summaries
def cp(k, m):
    lo = 0.0 if k == 0 else beta_dist.ppf(0.025, k, m - k + 1)
    hi = 1.0 if k == m else beta_dist.ppf(0.975, k + 1, m - k)
    return [float(lo), float(hi)]


one = [r for r in recs if r["n_roots"] == 1]
two = [r for r in recs if r["n_roots"] == 2]
res = dict(L=L, stage1=STAGE1, model=MODEL, level=LEVEL, env=ENV, margin=MARGIN, cal=CAL, spec=SPEC, n_cal=int(n), n_points=d, components=gnames, n_single=len(one), n_double=len(two))
# label-free CULPRIT
cov1 = [r["ctrls"][0] in r["C"] for r in one]
res["culprit_single"] = dict(cov=float(np.mean(cov1)), ci=cp(sum(cov1), len(cov1)),
                             size=float(np.mean([len(r["C"]) for r in one])),
                             empty=float(np.mean([len(r["C"]) == 0 for r in one])),
                             singleton=float(np.mean([len(r["C"]) == 1 for r in one])))
cov2 = [tuple(sorted(r["ctrls"])) in {tuple(sorted(x)) for x in r["S2"]} for r in two]
res["culprit_pair"] = dict(cov=float(np.mean(cov2)), ci=cp(sum(cov2), len(cov2)),
                           n_pairs=float(np.mean([len(r["S2"]) for r in two])),
                           union=float(np.mean([len({g for x in r["S2"] for g in x}) for r in two])),
                           C_empty=float(np.mean([len(r["C"]) == 0 for r in two])))
res["khat_single"] = {k: float(np.mean([r["khat"] == k for r in one])) for k in range(4)}
res["khat_double"] = {k: float(np.mean([r["khat"] == k for r in two])) for k in range(4)}
# baselines on single-loop attacks
for key, name in [("bh_cond", "graph_residual_bh"), ("bh_marg", "per_node_bh")]:
    cv = [r["ctrls"][0] in r[key] for r in one]
    res[name] = dict(cov=float(np.mean(cv)), ci=cp(sum(cv), len(cv)), size=float(np.mean([len(r[key]) for r in one])))
# leave-one-out calibrated rankings and CULPRIT-inc on single-loop attacks
m1 = len(one)
q_idx = math.ceil((1 - ALPHA) * m1) - 1
for key, name in [("root_rank", "rank_graph"), ("root_rank_m", "rank_marginal")]:
    ranks = np.array([r[key][0] for r in one])
    cv, sz = [], []
    for i in range(m1):
        k = int(np.sort(np.delete(ranks, i))[min(q_idx, m1 - 2)])
        cv.append(ranks[i] <= k)
        sz.append(k)
    res[name] = dict(cov=float(np.mean(cv)), ci=cp(sum(cv), m1), size=float(np.mean(sz)),
                     top1=float(np.mean(ranks == 1)))
if OFFICIAL:   # the authors' CIRCA and BARO, cut like the rankings above (leave-one-out over attacks)
    tau_env = int(os.environ.get("CULPRIT_CIRCA_TAU", "-1"))
    top1_tau = {t_: float(np.mean([r["root_rank_circa"][str(t_)][0] == 1 for r in one])) for t_ in (0, 1, 2, 3)}
    tau_ = tau_env if tau_env >= 0 else max((0, 1, 2, 3), key=lambda t_: (top1_tau[t_], -t_))
    res["circa_tau"] = dict(used=tau_, top1_by_tau=top1_tau, from_env=tau_env >= 0)
    for name, getr in [("rank_circa", lambda r: r["root_rank_circa"][str(tau_)][0]),
                       ("rank_baro", lambda r: r["root_rank_baro"][0])]:
        ranks = np.array([getr(r) for r in one])
        cv, sz = [], []
        for i in range(m1):
            k = int(np.sort(np.delete(ranks, i))[min(q_idx, m1 - 2)])
            cv.append(ranks[i] <= k)
            sz.append(k)
        res[name] = dict(cov=float(np.mean(cv)), ci=cp(sum(cv), m1), size=float(np.mean(sz)),
                         top1=float(np.mean(ranks == 1)))
    res["hist_len_median"] = float(np.median([r["hist_len"] for r in recs]))
T_root = np.array([r["T"][r["ctrls"][0]] for r in one])
cv, sz = [], []
for i, r in enumerate(one):
    ref = np.delete(T_root, i)
    Ci = [g for g in gnames if (1 + (ref <= r["T"][g]).sum()) / m1 > ALPHA]
    cv.append(r["ctrls"][0] in Ci)
    sz.append(len(Ci))
res["culprit_inc"] = dict(cov=float(np.mean(cv)), ci=cp(sum(cv), m1), size=float(np.mean(sz)))
res["normal_test_windows"] = dict(n=len(null_p0), reject_empty_rate=float(np.mean(np.array(null_p0) <= ALPHA)))
res["alarm"] = dict(mode=ALARM, threshold=C_DET, n_events=len(ATT_ITER), n_undetected=len(undetected),
                    undetected=undetected, median_delay=float(np.median(delays)) if delays else 0.0,
                    delays=delays)
if ALARM == "det":
    res["false_alarm_windows"] = dict(n=len(fa_p0), per_hour=len(fa_p0) / max(fa_hours, 1e-9),
                                      reject_empty_rate=float(np.mean(np.array(fa_p0) <= ALPHA)) if fa_p0 else None,
                                      ci=cp(int(np.sum(np.array(fa_p0) <= ALPHA)), len(fa_p0)) if fa_p0 else None)
res["by_attack"] = [{k: v for k, v in r.items() if k not in ("order", "order_m")} for r in recs]
json.dump(res, open(OUT, "w"), indent=1, default=float)
for k, v in res.items():
    if k != "by_attack":
        print(k, v)
print("done %.0fs" % (time.time() - t0))
