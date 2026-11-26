"""v20: deployment-time calibration on the plants.

The frozen evaluators (itrust/swat_eval.py, itrust/wadi_eval.py, hai/hai_eval.py; never edited, hashes checked
below) calibrate on attack-free windows of the attack files, chosen with the attack labels (at least 10 minutes from
any attack). A deployment has no such labels. This script runs each evaluator's own code for loading, fitting, the
window statistics, the support rule and the attack list (its text before its calibration choice, and its attack
list), and replaces the calibration by one that a deployment can run. All choices were fixed before any run:

  MODE buffer  CULPRIT is recalibrated at the top of every hour of each monitored series (hour boundaries counted
               from the series' first second, which are whole clock hours on all three plants) on the B hours that
               end GAP = 60 s before the boundary, or on all of the series up to then if it is shorter. Nothing in the
               buffer is excluded: earlier attacks stay in it. The older half of the buffer gives the stage-1
               reference windows, overlapping and R_STEP = 1 s apart (as on RE1-OB); the newer half the stage-2
               calibration windows, L + GAP s apart on a fixed grid (the grid of the frozen evaluators, without their
               label filter). A window that opens at second s uses the calibration made at the last boundary at or
               before s, so its buffer ends at least 60 s before it opens; a window in a series' first hour has no
               calibration windows and gets every unit. Models stay fit on the normal files, as in the frozen runs.
  MODE frozen  the evaluator's own calibration, run through this script's readouts, to check that they reproduce
               the stored runs.

CULPRIT_TAIL=ext (environment; buffer mode only) replaces the frozen stage-1 floor by v18's tail extension
(rcaeval/rcaeval_eval_v18.py, TAIL = ext, defined 2026-11-12 for rank-floor ties): window p-values in log space and,
beyond the most extreme reference window, pi_j = 1 / ((n_ref + 1)(1 + s_j - s_max,j)) with s = -log p. Stage 1 stays
one fixed monotone map per buffer, applied alike to calibration and test windows. Added after the floor runs showed
calibration windows tied at the floor (a post hoc variant; the floor runs are the registered protocol).

Readouts are the frozen ones (C, S2, p0, k_hat, and M = units confirmed as culprits, as in v17/itrust_M.py).
Labels are read only to score: the culprit units of each incident, and which windows are attack-free normal
windows for the flag rate (the frozen rule: at least 600 s from any attack label; WADI also blanks attack 13's table
interval, as its frozen evaluator does). With ALARM = det, windows open at the second after the frozen detector's
first alarm, and false-alarm windows are found exactly as in the frozen evaluators.

Usage: python3 -I plant_buffer.py CODE_DIR WHICH OUT.json L MODE B_HOURS ALARM DATA...
  WHICH in {swat, wadi, hai}; MODE in {buffer, frozen}; B_HOURS e.g. 12 (ignored by frozen); ALARM in {onset, det}
  DATA: swat and wadi: NORMAL.npz ATTACK.npz; hai: the HAI root directory (holding hai-20.07/).
"""
import hashlib
import itertools
import json
import os
import sys
import time

import numpy as np

CODE, WHICH, OUT, L_ARG, MODE, B_ARG, ALARM_ARG = sys.argv[1:8]
DATA = sys.argv[8:]
assert WHICH in ("swat", "wadi", "hai") and MODE in ("buffer", "frozen") and ALARM_ARG in ("onset", "det")
B = int(round(float(B_ARG) * 3600))
R_STEP, HOUR = 1, 3600
TAIL = os.environ.get("CULPRIT_TAIL", "floor")
assert TAIL in ("floor", "ext") and not (TAIL == "ext" and MODE == "frozen")
# v21 (2026-11-17): which graph G the models use. doc = the frozen documented graph (default, unchanged runs);
# learned = parents picked from the normal training files only (no documentation, no calibration or attack data):
# for each signal, its own lags 1-2 are partialled out and LassoLarsIC (BIC) picks other signals at lags 1..LAGP;
# the KMAX largest standardized coefficients are kept; HAI's documented conversions (CONV) are switched off;
# union = the documented parents plus the learned ones; empty = own lags only (no graph). Models are refit by the evaluator's own formula (checked on the doc graph).
GRAPH = os.environ.get("CULPRIT_GRAPH", "doc")
KMAX = int(os.environ.get("CULPRIT_KMAX", "4"))
assert GRAPH in ("doc", "learned", "empty", "union")


def _train_z(ns_):
    cols_, std_ = ns_["cols"], ns_["std"]
    if WHICH == "hai":
        return [std_(ns_["train"][k][cols_].values) for k in ("train1", "train2")]
    if WHICH == "wadi":
        return [ns_["Ztr"][k] for k in ns_["train"]]
    return [std_(v) for v in ns_["train"].values()]


def _fit_all(ns_, TZ):
    design_, d_, K0_, RIDGE_, CLIP_ = ns_["design"], ns_["d"], ns_["K0"], ns_["RIDGE"], ns_["CLIP"]
    out = []
    for j in range(d_):
        A = np.vstack([design_(Z_, j) for Z_ in TZ])
        y = np.concatenate([Z_[K0_:, j] for Z_ in TZ])
        G_ = np.linalg.inv(A.T @ A + RIDGE_ * np.eye(A.shape[1]))
        beta = G_ @ A.T @ y
        r_ = y - A @ beta
        s_ = max(r_.std(), 1e-6)
        e = r_ / s_
        kurt = float(np.mean((e - e.mean()) ** 4) / max(np.var(e), 1e-12) - 3) if r_.std() > 1e-9 else 0.0
        psi = np.clip(e, -CLIP_, CLIP_)
        q = np.minimum(e ** 2, CLIP_ ** 2)
        out.append(dict(beta=beta, G=G_, Ginv=np.linalg.inv(G_), s=s_, robust=kurt > 1,
                        m_psi2=max(float(np.mean(psi ** 2)), 1e-6), m_q=float(np.mean(q)),
                        v_q=max(float(np.var(q)), 1e-6)))
    return out


def _learn_parents(ns_, TZ, kmax, max_rows=150000):
    from sklearn.linear_model import LassoLarsIC
    cols_, d_, K0_, LAGP_ = ns_["cols"], ns_["d"], ns_["K0"], ns_["LAGP"]
    n_all = sum(len(Z_) - K0_ for Z_ in TZ)
    step = max(1, int(np.ceil(n_all / max_rows)))
    blocks = []
    for Z_ in TZ:
        rows = np.arange(K0_, len(Z_), step)
        blocks.append((Z_, rows))
    learned = {}
    for j in range(d_):
        y = np.concatenate([Z_[rows, j] for Z_, rows in blocks])
        own = np.column_stack([np.ones(len(y)), np.concatenate([Z_[rows - 1, j] for Z_, rows in blocks]),
                               np.concatenate([Z_[rows - 2, j] for Z_, rows in blocks])])
        cand = [(c, k) for c in range(d_) if c != j for k in range(1, LAGP_ + 1)]
        X = np.column_stack([np.concatenate([Z_[rows - k, c] for Z_, rows in blocks]) for c, k in cand])
        coef_own = np.linalg.lstsq(own, np.column_stack([y, X]), rcond=None)[0]
        R = np.column_stack([y, X]) - own @ coef_own
        yr, Xr = R[:, 0], R[:, 1:]
        sdx = Xr.std(0)
        ok = sdx > 1e-6
        if yr.std() < 1e-9 or not ok.any():
            learned[cols_[j]] = []
            continue
        Xs = Xr[:, ok] / sdx[ok]
        m = LassoLarsIC(criterion="bic", fit_intercept=False).fit(Xs, yr)
        idx_ok = np.where(ok)[0]
        score = {}
        for a_, b_ in zip(idx_ok, m.coef_):
            if b_ != 0:
                c, _k = cand[a_]
                score[c] = max(score.get(c, 0.0), abs(float(b_)))
        top = sorted(score, key=lambda c: -score[c])[:kmax]
        learned[cols_[j]] = [cols_[c] for c in sorted(top)]
    return learned, step


def swap_graph(ns_):
    TZ = _train_z(ns_)
    cols_, parents_ = ns_["cols"], ns_["parents"]
    ref = _fit_all(ns_, TZ)                               # the evaluator's own fit on the doc graph, reproduced
    assert all(np.allclose(a["beta"], b["beta"], atol=1e-8) and abs(a["s"] - b["s"]) < 1e-8
               for a, b in zip(ref, ns_["models"])), "refit does not reproduce the frozen models"
    doc_edges = {(p, c) for c in cols_ for p in parents_[c]}
    n_conv = len(ns_.get("CONV", {}))
    if "CONV" in ns_ and GRAPH != "union":
        ns_["CONV"].clear()
    if GRAPH in ("learned", "union"):
        new, step = _learn_parents(ns_, TZ, KMAX)
        if GRAPH == "union":
            new = {c: sorted(set(parents_[c]) | set(new[c]), key=cols_.index) for c in cols_}
    else:
        new, step = {c: [] for c in cols_}, 0
    for c in cols_:
        parents_[c] = list(new[c])
    ns_["par_idx"] = [[cols_.index(p) for p in parents_[c]] for c in cols_]
    ns_["models"] = _fit_all(ns_, TZ)
    new_edges = {(p, c) for c in cols_ for p in parents_[c]}
    info = dict(graph=GRAPH, kmax=KMAX, row_step=step, n_doc_edges=len(doc_edges), n_edges=len(new_edges),
                n_doc_conv_dropped=n_conv, shared_with_doc=len(new_edges & doc_edges),
                parents={c: parents_[c] for c in cols_})
    print("graph %s: %d edges (doc %d, shared %d), %d documented conversions dropped" % (
        GRAPH, len(new_edges), len(doc_edges), len(new_edges & doc_edges), n_conv), flush=True)
    return info
FROZEN_SHA = {"swat": "c569c5ea7ba99e5a15a59be52ca8982b282a2809f7218916cbf5c490fa047725",
              "wadi": "ed11e67a00f618e2b50fcdd00f1d4e19a0af11a74f5ffb0d94945cf608a97fd1",
              "hai": "40291c466dc31f0b2997a00474732d25a969352d83f373edb73d747f8693e571"}
SPEC_SHA = {"swat": ("itrust/swat_spec.py", "6f57aa4cfa3696cecb1e005133c7efb5da2735a9ad00b9b763ffb4da08863a07"),
            "wadi": ("itrust/wadi_spec.py", "820a23c1e04ebe7c6a7f8d17c725f248a89ac52f0f6ab99b8e7e65786144d008"),
            "hai": ("hai/hai_spec.py", "56a638134474d5bf862f878b0e94b561f207f312259e34bccb9a3bdf698d5212")}
CODE = os.path.abspath(CODE)
path = os.path.join(CODE, "hai/hai_eval.py" if WHICH == "hai" else "itrust/%s_eval.py" % WHICH)
src = open(path).read()
assert hashlib.sha256(src.encode()).hexdigest() == FROZEN_SHA[WHICH], "frozen evaluator changed"
sp, sh = SPEC_SHA[WHICH]
assert hashlib.sha256(open(os.path.join(CODE, sp), "rb").read()).hexdigest() == sh, "frozen spec changed"

CAL_MARK = "# ----------------------------------------------------------------------------- calibration windows\n"
ATT_MARK = "# ----------------------------------------------------------------------------- attacks\n"
REC_LINE = "recs, undetected, delays = [], [], []\n"
assert src.count(CAL_MARK) == 1 and src.count(REC_LINE) == 1
i_cal = src.index(CAL_MARK)
i_if = src.index("\nif CAL == ", i_cal) + 1            # the evaluator's calibration choice starts here
i_att = src.index(ATT_MARK, i_if)
i_rec = src.index(REC_LINE, i_att)
part_load, part_calib, part_att = src[:i_if], src[i_if:i_att], src[i_att:i_rec]
if TAIL == "ext":
    def _sub(a, b, count=1):
        global part_load
        assert part_load.count(a) == count, a
        part_load = part_load.replace(a, b)
    _sub("\ndef window_pvalues(Z, starts, support=False):", '''
_LOG2 = math.log(2.0)


def _chi2_logsf(Q, k):
    out = np.asarray(chi2.logsf(Q, k), dtype=float).copy()
    bad = ~np.isfinite(out)
    if bad.any():
        a, y = k / 2.0, np.minimum(np.asarray(Q, dtype=float)[bad], 1e300) / 2.0
        out[bad] = (a - 1) * np.log(y) - y - math.lgamma(a) + np.log1p((a - 1) / y + (a - 1) * (a - 2) / y ** 2)
    return out


def window_pvalues(Z, starts, support=False):''')
    _sub("pmean = 2 * norm.sf(np.abs(zm))", "pmean = _LOG2 + norm.logsf(np.minimum(np.abs(zm), 1e150))", count=2)
    _sub("pmean = np.where(mw.any(1), 1.0, pmean)", "pmean = np.where(mw.any(1), 0.0, pmean)", count=2)
    _sub("P[:, j] = np.minimum(1, 2 * np.minimum(pmean, norm.sf(zv)))",
         "P[:, j] = np.minimum(0.0, _LOG2 + np.minimum(pmean, norm.logsf(zv)))")
    _sub("P[:, j] = np.minimum(1, 2 * np.minimum(pmean, chi2.sf(Q, L)))",
         "P[:, j] = np.minimum(0.0, _LOG2 + np.minimum(pmean, _chi2_logsf(Q, L)))")

if WHICH == "hai":
    argv = [path, DATA[0], "/dev/null", L_ARG, "rank", "lin1", "unit", "step", "0", "test", "copy", "20.07", ALARM_ARG]
else:
    argv = [path, DATA[0], DATA[1], "/dev/null", L_ARG, "test", ALARM_ARG]
os.environ["CULPRIT_OFFICIAL"] = "0"
sys.argv = argv
sys.path.insert(0, os.path.dirname(path))
ns = {"__name__": "__frozen__", "__file__": path}
t0 = time.time()
exec(compile(part_load, path, "exec"), ns)
GRAPH_INFO = swap_graph(ns) if GRAPH != "doc" else None
# v24 (2026-11-25): scope of the support rule. parents = the frozen rule (steps drop when a parent of j leaves its
# training range); anc2 / anc = also parents of parents / every ancestor of j in G; all = every other signal.
# Masking only removes evidence against an alibi, so a wider scope can only add units to a set.
SUPPORT = os.environ.get("CULPRIT_SUPPORT", "parents")
assert SUPPORT in ("parents", "anc2", "anc", "all")
if SUPPORT != "parents":
    _pi = [set(x) for x in ns["par_idx"]]
    _d = ns["d"]
    if SUPPORT == "all":
        _sup = [[c for c in range(_d) if c != j] for j in range(_d)]
    else:
        _sup = []
        for j in range(_d):
            seen, front, hop = set(_pi[j]), set(_pi[j]), 1
            while front and (SUPPORT == "anc" or hop < 2):
                front = set().union(*[_pi[c] for c in front]) - seen - {j}
                seen |= front
                hop += 1
            _sup.append(sorted(seen - {j}))
    ns["_sup_idx"] = _sup
    exec("""
def step_mask(Z):
    o = (Z < zlo - MARGIN) | (Z > zhi + MARGIN)
    M = np.zeros((len(Z) - K0, d), bool)
    for j in range(d):
        for p in _sup_idx[j]:
            for k in range(0, LAGP + 1):
                M[:, j] |= o[K0 - k:len(Z) - k, p]
    return M
""", ns)
    print("support scope %s: mean signals checked %.1f (parents %.1f)" % (SUPPORT, np.mean([len(x) for x in _sup]), np.mean([len(x) for x in _pi])), flush=True)
# v31 (2026-11-26): shape of the support box. CULPRIT_BOX=q<x> replaces the training [min, max] of every signal by its
# training quantiles x and 1 - x (a tighter box: more steps dropped); CULPRIT_BOX=m<x> widens [min, max] by x
# training standard deviations on each side (a looser box: fewer steps dropped). Default: the frozen [min, max].
BOX = os.environ.get("CULPRIT_BOX", "")
if BOX:
    _x = float(BOX[1:])
    if BOX[0] == "q":
        _f = (ns["fit_raw"] - ns["mu"]) / ns["sd"]
        ns["zlo"], ns["zhi"] = np.quantile(_f, _x, axis=0), np.quantile(_f, 1 - _x, axis=0)
    else:
        assert BOX[0] == "m"
        ns["MARGIN"] = _x
    print("support box %s" % BOX, flush=True)
# v25 (2026-11-26): the stage-1 statistics of Theorem 2 (H_j = 0): residuals standardized by the fitted scale alone,
# without the correction F_j H_j F_j^T for the estimation error of the coefficients.
H0 = os.environ.get("CULPRIT_H0", "0") == "1"
if H0:
    for _m in ns["models"]:
        _k = _m["G"].shape[0]
        _m["G"] = 1e-12 * np.eye(_k)
        _m["Ginv"] = 1e12 * np.eye(_k)
    print("H_j = 0: stage-1 statistics without the coefficient-error correction", flush=True)
# v26 (2026-11-26): two variants of stage 1.
# CULPRIT_MEAN=kept: when the support rule drops steps, the mean test runs on the kept steps (frozen rule: it is
#   switched off for that window). CULPRIT_MODEL=gbm: gradient-boosted trees (HistGradientBoostingRegressor on the
#   same inputs: own lags and parents at the lags the linear model reads, at most 60,000 training rows) replace
#   the least-squares fit; statistics are the clipped ones with H_j = 0.
MEANV = os.environ.get("CULPRIT_MEAN", "off")
MODELV = os.environ.get("CULPRIT_MODEL", "linear")
assert MEANV in ("off", "kept") and MODELV in ("linear", "gbm")
if MODELV == "gbm":
    from sklearn.ensemble import HistGradientBoostingRegressor
    _TZ = _train_z(ns)
    _rng = np.random.default_rng(0)
    _t0 = time.time()
    for _j in range(ns["d"]):
        _A = np.vstack([ns["design"](Z_, _j) for Z_ in _TZ])
        _y = np.concatenate([Z_[ns["K0"]:, _j] for Z_ in _TZ])
        _n = len(_y)
        _cut = int(0.8 * _n)                                   # fit on the first 80%, residual moments on the last 20%
        _idx = np.sort(_rng.choice(_cut, size=min(_cut, 60000), replace=False))
        if _y[_idx].std() < 1e-9:
            _f = None
            _pred = (lambda c: (lambda A_: np.full(len(A_), c)))(float(_y[_idx].mean()))
        else:
            _f = HistGradientBoostingRegressor(max_iter=60, max_depth=4, learning_rate=0.15, random_state=0).fit(_A[_idx], _y[_idx])
            _pred = _f.predict
        _r = _y[_cut:] - _pred(_A[_cut:])
        _s = max(_r.std(), 1e-6)
        _e = _r / _s
        _psi, _q = np.clip(_e, -ns["CLIP"], ns["CLIP"]), np.minimum(_e ** 2, ns["CLIP"] ** 2)
        _m = ns["models"][_j]
        _m.update(pred=_pred, s=_s, robust=True, m_psi2=max(float(np.mean(_psi ** 2)), 1e-6), m_q=float(np.mean(_q)),
                  v_q=max(float(np.var(_q)), 1e-6))
    print("gbm models fit in %.0fs" % (time.time() - _t0), flush=True)
if MEANV == "kept" or MODELV == "gbm" or os.environ.get("CULPRIT_OVERRIDE") == "1":   # OVERRIDE: self-check of the copy
    ns["_MEAN_KEPT"] = MEANV == "kept"
    exec("""
_frozen_wp = window_pvalues
_RC = {}


def _resid(Z, j, A):
    # residual of signal j on Z; with tree models the residuals of a whole array are computed once and slices reuse them
    m = models[j]
    if "pred" not in m:
        return Z[K0:, j] - A @ m["beta"]
    base = Z
    while base.base is not None:
        base = base.base
    if base.ndim != 2 or base.shape[1] != Z.shape[1] or base.strides != Z.strides:
        return Z[K0:, j] - m["pred"](A)
    key = id(base)
    if key not in _RC:
        R = np.empty((len(base) - K0, d), dtype=np.float32)
        for c in range(d):
            R[:, c] = base[K0:, c] - models[c]["pred"](design(base, c))
        _RC[key] = (base, R)
    off = (Z.__array_interface__["data"][0] - base.__array_interface__["data"][0]) // base.strides[0]
    return _RC[key][1][off:off + len(Z) - K0, j].astype(float)


def window_pvalues(Z, starts, support=False):
    starts = np.asarray(starts)
    P = np.empty((len(starts), d))
    idx = starts[:, None] - K0 + np.arange(L)[None, :]
    SM = step_mask(Z) if support else None
    for j in range(d):
        m = models[j]
        A = None if "pred" in m else design(Z, j)
        r = _resid(Z, j, A)
        mw = SM[:, j][idx] if SM is not None else None
        Lk = (~mw).sum(1) if mw is not None else np.full(len(starts), L)
        if m["robust"]:
            h = 0.0 if "pred" in m else np.einsum("ti,ij,tj->t", A, m["G"], A)
            e = (r / (m["s"] * np.sqrt(1 + h)))[idx]
            if mw is not None:
                e = np.where(mw, 0.0, e)
            Lm = np.maximum(Lk, 1) if _MEAN_KEPT else L
            zm = np.clip(e, -CLIP, CLIP).sum(1) / np.sqrt(Lm * m["m_psi2"])
            zv = (np.minimum(e ** 2, CLIP ** 2).sum(1) - L * m["m_q"]) / math.sqrt(L * m["v_q"])
            pmean = 2 * norm.sf(np.abs(zm))
            if mw is not None:
                pmean = np.where(Lk == 0, 1.0, pmean) if _MEAN_KEPT else np.where(mw.any(1), 1.0, pmean)
            P[:, j] = np.minimum(1, 2 * np.minimum(pmean, norm.sf(zv)))
        else:
            Aw = A[idx]
            rw = r[idx]
            if mw is not None:
                Aw = np.where(mw[..., None], 0.0, Aw)
                rw = np.where(mw, 0.0, rw)
            one = Aw.sum(1)
            Lm = np.maximum(Lk, 1) if _MEAN_KEPT else L
            zm = rw.sum(1) / (m["s"] * np.sqrt(Lm + np.einsum("ni,ij,nj->n", one, m["G"], one)))
            Atr = np.einsum("nlp,nl->np", Aw, rw)
            K = np.linalg.solve(m["Ginv"][None] + np.einsum("nlp,nlq->npq", Aw, Aw), Atr[..., None])[..., 0]
            Q = ((rw ** 2).sum(1) - (Atr * K).sum(1)) / m["s"] ** 2
            pmean = 2 * norm.sf(np.abs(zm))
            if mw is not None:
                pmean = np.where(Lk == 0, 1.0, pmean) if _MEAN_KEPT else np.where(mw.any(1), 1.0, pmean)
            P[:, j] = np.minimum(1, 2 * np.minimum(pmean, chi2.sf(Q, L)))
    return P
""", ns)
    print("stage-1 variant: mean test %s, model %s" % (MEANV, MODELV), flush=True)
# v22 (2026-11-25): sensitivity runs. CULPRIT_RIDGE / CULPRIT_CLIP replace the frozen ridge (1e-3) and clipping
# point (2.5) and refit the models with the evaluator's own formula; unset = the frozen values (unchanged runs).
SENS = {k: float(os.environ[e]) for k, e in (("RIDGE", "CULPRIT_RIDGE"), ("CLIP", "CULPRIT_CLIP")) if e in os.environ}
if SENS:
    _ref = _fit_all(ns, _train_z(ns))
    if GRAPH == "doc":
        assert all(np.allclose(a_["beta"], b_["beta"], atol=1e-8) for a_, b_ in zip(_ref, ns["models"]))
    ns.update(SENS)
    ns["models"] = _fit_all(ns, _train_z(ns))
    print("sensitivity:", SENS, flush=True)
if MODE == "frozen":
    exec(compile(part_calib, path, "exec"), ns)
exec(compile(part_att, path, "exec"), ns)

d, L, K0, GAP, ALPHA = ns["d"], ns["L"], ns["K0"], ns["GAP"], ns["ALPHA"]
gnames, gidx, cols = ns["gnames"], ns["gidx"], ns["cols"]
window_pvalues, std, C_DET = ns["window_pvalues"], ns["std"], ns["C_DET"]
masks = {g: np.isin(np.arange(d), gidx[g], invert=True) for g in gnames}
pairs = list(itertools.combinations(gnames, 2))

# monitored series: standardized signals, attack labels (scoring only), labels for the attack-free rule
if WHICH == "hai":
    SER = {f: dict(Z=std(df[cols].values), lab=df["attack"].values.astype(int),
                   lab_near=df["attack"].values.astype(int)) for f, df in ns["tests"].items()}
    ATT = [(a[0], a[1], a[2], a[3]) for a in ns["ATT_ITER"]]                       # id, file, onset, duration
else:
    lab_near = ns["lab_near"] if WHICH == "wadi" else ns["lab_a"]
    SER = {"attack": dict(Z=ns["Za"], lab=ns["lab_a"].astype(int), lab_near=np.asarray(lab_near).astype(int))}
    ATT = [(a[0], "attack", a[1], a[2]) for a in ns["ATT_ITER"]]
UNITS_OF = {a[0]: a[3] for a in ns["ATT_ITER"]} if WHICH != "hai" else {}
PTS_OF = {a[0]: list(a[4]) for a in ns["ATT_ITER"]} if WHICH != "hai" else {}    # attacked points (SWaT, WADI)
print("frozen code loaded and fit %.0fs; d=%d, units %s" % (time.time() - t0, d, gnames), flush=True)


def score(Praw):
    """s = -log p of the raw window statistics (log p itself under the ext tail)."""
    return np.nan_to_num(-Praw, nan=0.0) if TAIL == "ext" else -np.log(np.maximum(Praw, 1e-300))


def stage1_with(ref_sorted, Praw):
    s_ = score(Praw)
    ge = len(ref_sorted) - np.stack([np.searchsorted(ref_sorted[:, j], s_[:, j], side="left")
                                      for j in range(d)], axis=1)
    if TAIL == "ext" and len(ref_sorted):
        over = np.maximum(s_ - ref_sorted[-1][None, :], 0.0)
        return np.where(ge == 0, 1.0 / ((len(ref_sorted) + 1) * (1.0 + over)), (1 + ge) / (len(ref_sorted) + 1))
    return (1 + ge) / (len(ref_sorted) + 1)


def t_minus_each(P):
    """(n, d) -> (n, d): for every signal j, the smallest value over the other signals (signal-level alibi)."""
    P = np.atleast_2d(P)
    if P.shape[0] == 0:
        return np.zeros((0, d))
    o = np.argsort(P, axis=1)[:, :2]
    m1, m2 = np.take_along_axis(P, o[:, :1], 1), np.take_along_axis(P, o[:, 1:2], 1)
    out = np.repeat(m1, P.shape[1], axis=1)
    out[np.arange(P.shape[0]), o[:, 0]] = m2[:, 0]
    return out


def make_cal(ref_sorted, P_cal, info):
    return dict(ref_sorted=ref_sorted, n_ref=len(ref_sorted), n_cal=len(P_cal), T_sig_cal=np.sort(t_minus_each(P_cal), axis=0),
                T_cal={g: P_cal[:, masks[g]].min(1) for g in gnames},
                T_cal_pair={pr: P_cal[:, masks[pr[0]] & masks[pr[1]]].min(1) for pr in pairs},
                T_cal_empty=P_cal.min(1), info=info)


def pval(t_cal, t):
    return (1 + (t_cal <= t).sum()) / (len(t_cal) + 1)


def raw_pvalues(Z, starts, support=False, chunk=20000):
    """window_pvalues of the frozen evaluator on slices of Z (a window reads rows s - K0 .. s + L - 1 only)."""
    starts = np.asarray(starts, dtype=int)
    out = np.empty((len(starts), d))
    for a in range(0, len(starts), chunk):
        st = starts[a:a + chunk]
        w0 = max(int(st.min()) - 16, 0)
        out[a:a + chunk] = window_pvalues(Z[w0:int(st.max()) + L + 1], st - w0, support=support)
    return out


def attack_free(lab, n, step):
    near = np.convolve(lab, np.ones(1201), mode="same") > 0
    return np.array([s_ for s_ in range(K0 + 1, n - L, step) if not near[s_:s_ + L].any()], dtype=int)


# ----------------------------------------------------------------------------- calibrations
CALS = {}                       # (series, hour) -> calibration; hour h covers windows opening in [h*3600, (h+1)*3600)
if MODE == "frozen":
    fro = make_cal(ns["ref_sorted"], ns["P_cal"], dict(kind="frozen"))
    cal_for = lambda f, s: fro                                                    # noqa: E731
else:
    for f, S in SER.items():
        Z, n_f = S["Z"], len(S["Z"])
        ref_grid = np.arange(K0 + 1, n_f - L, R_STEP)
        cal_grid = np.arange(K0 + 1, n_f - L, L + GAP)
        t1 = time.time()
        RAW_REF = raw_pvalues(Z, ref_grid)
        RAW_CAL = RAW_REF[np.searchsorted(ref_grid, cal_grid)] if R_STEP == 1 else raw_pvalues(Z, cal_grid)
        att_win = np.convolve(S["lab"], np.ones(L), mode="full")[L - 1:L - 1 + n_f] > 0   # window [s, s+L) hits an attack
        print("%s: raw window statistics for %d reference / %d calibration starts, %.0fs" % (
            f, len(ref_grid), len(cal_grid), time.time() - t1), flush=True)
        for h in range(0, n_f // HOUR + 1):
            tau = h * HOUR
            b_end = tau - GAP
            b0 = max(K0 + 1, b_end - B)
            mid = b0 + (b_end - b0) // 2
            if b_end - b0 < 2 * L:
                sel_r = sel_c = np.zeros(0, dtype=int)
            else:
                sel_r = np.where((ref_grid >= b0) & (ref_grid + L <= mid))[0]
                sel_c = np.where((cal_grid >= mid) & (cal_grid + L <= b_end))[0]
            ref_sorted = np.sort(score(RAW_REF[sel_r]), axis=0)
            P_cal = stage1_with(ref_sorted, RAW_CAL[sel_c])
            CALS[(f, h)] = make_cal(ref_sorted, P_cal, dict(
                kind="buffer", hour=h, history=int(max(b_end - b0, 0)),
                cal_floor=float(np.mean(P_cal.min(1) <= 1.0 / (len(ref_sorted) + 1) * (1 + 1e-9))) if len(P_cal) else None,
                ref_attack=float(att_win[ref_grid[sel_r]].mean()) if len(sel_r) else None,
                cal_attack=float(att_win[cal_grid[sel_c]].mean()) if len(sel_c) else None))
        del RAW_REF, RAW_CAL
    cal_for = lambda f, s: CALS[(f, s // HOUR)]                                   # noqa: E731
print("calibrations ready %.0fs" % (time.time() - t0), flush=True)


def readout(cal, pc):
    T = {g: float(pc[masks[g]].min()) for g in gnames}
    C = [g for g in gnames if pval(cal["T_cal"][g], T[g]) > ALPHA]
    if os.environ.get("CULPRIT_DIAG") == "1":                 # diagnostics only; nothing below reads them
        fl = 1.0 / (cal["n_ref"] + 1)
        DIAG.append(dict(p_unit={g: float(pval(cal["T_cal"][g], T[g])) for g in gnames},
                         T_at_floor={g: bool(T[g] <= fl) for g in gnames},
                         cal_floor_share={g: float(np.mean(cal["T_cal"][g] <= fl)) if cal["n_cal"] else None
                                          for g in gnames},
                         cal_attack=cal["info"].get("cal_attack")))
    S2 = [pr for pr in pairs if pval(cal["T_cal_pair"][pr], float(pc[masks[pr[0]] & masks[pr[1]]].min())) > ALPHA]
    p0 = pval(cal["T_cal_empty"], float(pc.min()))
    khat = 0 if p0 > ALPHA else (1 if C else (2 if S2 else 3))
    M = [g for g in gnames if pval(cal["T_cal_empty"], float(pc[gidx[g]].min())) <= ALPHA]
    # signal level (v20, reported only): C over single signals, calibrated jointly like the units' sets
    ts = t_minus_each(pc[None])[0]
    nc = cal["n_cal"]
    cnt = np.array([np.searchsorted(cal["T_sig_cal"][:, j], ts[j], side="right") for j in range(d)]) if nc else np.zeros(d)
    Csig = [cols[j] for j in range(d) if (1 + cnt[j]) / (nc + 1) > ALPHA]
    return dict(T=T, C=C, S2=[list(x) for x in S2], p0=float(p0), khat=khat, M=M, Csig=Csig)


# ----------------------------------------------------------------------------- incidents
recs, undetected = [], []
DIAG = []
ZMAX = {f: np.abs(S["Z"]).max(axis=1) for f, S in SER.items()}
PROC_UNIT = ns.get("PROC_UNIT")
for aid, f, s0, dur in ATT:
    S = SER[f]
    s_on = s0
    if dur is None:                                           # HAI 20.07: the labeled event's length
        lab_ = S["lab"]
        dur = int(np.argmin(lab_[s0:] == 1)) if (lab_[s0:] == 0).any() else len(lab_) - s0
    if ALARM_ARG == "det":
        hits = np.where(ZMAX[f][s0:s0 + dur] > C_DET)[0]
        if len(hits) == 0:
            undetected.append(aid)
            continue
        s0 = s0 + int(hits[0]) + 1
    if WHICH == "hai":
        df = ns["tests"][f]
        on_ = [p for p in ("P1", "P2", "P3") if df["attack_" + p].values[s0:s0 + L].any()]
        ctrls = sorted({PROC_UNIT[p] for p in on_})
    else:
        ctrls = sorted(set(UNITS_OF[aid]))
    raw_c = raw_pvalues(S["Z"], [s0], support=True)
    cal = cal_for(f, s0)
    pc = stage1_with(cal["ref_sorted"], raw_c)[0]
    r = dict(id=aid, file=f, onset=int(s_on), window_start=int(s0 - s_on), ctrls=ctrls, n_roots=len(ctrls),
             points=PTS_OF.get(aid, []),
             n_ref=cal["n_ref"], n_cal=cal["n_cal"], **{k: v for k, v in cal["info"].items() if k != "kind"})
    r.update(readout(cal, pc))
    recs.append(r)
print("incidents scored %.0fs" % (time.time() - t0), flush=True)

# ----------------------------------------------------------------------------- v20 miss diagnostics (frozen mode)
# CULPRIT_MISS=1: for every single-unit incident, the culprit's alibi on the L seconds before the onset (scored like a
# test window), the offender (the signal outside the culprit unit with the smallest stage-1 value), whether the graph
# puts it downstream of the culprit unit, the largest |correlation| of its training residuals with a culprit-unit
# signal's, and for every miss two oracle edge repairs (culprit-unit signals become the offender's parents, the model
# is refit and its stage-1 values recomputed; "model": the support rule keeps the documented parents only, "rule": it
# also checks the added ones). Reported only; the sets above are the frozen ones.
if os.environ.get("CULPRIT_MISS") == "1" and MODE == "frozen" and ALARM_ARG == "onset":
    t_m = time.time()
    i0_ = src.index("def window_pvalues(Z, starts, support=False):")
    one_ = src[i0_:src.index("\n\n\n", i0_)]
    sm_line = [l_ for l_ in one_.splitlines() if "SM = step_mask(Z) if" in l_]
    assert len(sm_line) == 1
    ind_, expr_ = sm_line[0].split("SM = ", 1)
    for a_, b_, k_ in (("def window_pvalues(Z, starts, support=False):",
                        "def _wp_one(Z, starts, _J, support=False, _SM=None):", 1),
                       (sm_line[0], ind_ + "SM = _SM if _SM is not None else (" + expr_ + ")", 1),
                       ("P = np.empty((len(starts), d))", "P = np.empty((len(starts), 1))", 1),
                       ("for j in range(d):", "for j in [_J]:", 1), ("P[:, j] =", "P[:, 0] =", 2)):
        assert one_.count(a_) == k_, a_
        one_ = one_.replace(a_, b_)
    exec(compile(one_, path, "exec"), ns)
    _wp_one, step_mask, design, models, parents, par_idx = (ns["_wp_one"], ns["step_mask"], ns["design"], ns["models"],
                                                            ns["parents"], ns["par_idx"])
    RIDGE_, CLIP_ = ns["RIDGE"], ns["CLIP"]
    if WHICH == "hai":
        TRAIN_Z = [std(ns["train"][k][cols].values) for k in ("train1", "train2")]
        REFW, CALW = [], []
        for (f_, df_), l3_ in zip(ns["tests"].items(), ns["labs3"]):
            st_ = ns["normal_starts"](df_, L + GAP)
            assert len(st_) == len(l3_)
            REFW += [(f_, int(x)) for x in st_[l3_ == 0]]
            CALW += [(f_, int(x)) for x in st_[l3_ == 1]]
    else:
        TRAIN_Z = [ns["Ztr"][k] for k in ns["train"]] if WHICH == "wadi" else [std(v) for v in ns["train"].values()]
        REFW = [("attack", int(x)) for x in ns["st"][ns["lab3"] == 0]]
        CALW = [("attack", int(x)) for x in ns["st"][ns["lab3"] == 1]]
    assert len(REFW) == len(fro["ref_sorted"]) and len(CALW) == fro["n_cal"]

    ch_ = {j: [] for j in range(d)}
    for b_, ps_ in parents.items():
        for a_ in ps_:
            ch_[cols.index(a_)].append(cols.index(b_))

    def desc_(start):
        seen, stack = set(start), list(start)
        while stack:
            u = stack.pop()
            for v in ch_[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen

    Rs = []
    for Z_ in TRAIN_Z:
        Rs.append(np.column_stack([Z_[K0:, j] - design(Z_, j) @ models[j]["beta"] for j in range(d)])[::5])
    Rs = np.vstack(Rs)
    Rs = (Rs - Rs.mean(0)) / np.where(Rs.std(0) < 1e-12, 1.0, Rs.std(0))
    CORR = np.nan_to_num(np.corrcoef(Rs.T))
    del Rs

    def fit_one(j, plist):
        old = parents[cols[j]]
        parents[cols[j]] = plist
        try:
            As, ys = [], []
            for Z_ in TRAIN_Z:
                As.append(design(Z_, j))
                ys.append(Z_[K0:, j])
            A, y = np.vstack(As), np.concatenate(ys)
            G = np.linalg.inv(A.T @ A + RIDGE_ * np.eye(A.shape[1]))
            beta = G @ A.T @ y
            r_ = y - A @ beta
            s_ = max(r_.std(), 1e-6)
            e = r_ / s_
            kurt = float(np.mean((e - e.mean()) ** 4) / max(np.var(e), 1e-12) - 3) if r_.std() > 1e-9 else 0.0
            psi = np.clip(e, -CLIP_, CLIP_)
            q = np.minimum(e ** 2, CLIP_ ** 2)
            return dict(beta=beta, G=G, Ginv=np.linalg.inv(G), s=s_, robust=kurt > 1,
                        m_psi2=max(float(np.mean(psi ** 2)), 1e-6), m_q=float(np.mean(q)),
                        v_q=max(float(np.var(q)), 1e-6))
        finally:
            parents[cols[j]] = old

    def column_(j, wins):
        out = np.empty(len(wins))
        for f_ in sorted({w[0] for w in wins}):
            ii = [i for i, w in enumerate(wins) if w[0] == f_]
            out[ii] = _wp_one(SER[f_]["Z"], np.array([wins[i][1] for i in ii], dtype=int), j)[:, 0]
        return out

    def rank_(ref_col, x):
        rs_ = np.sort(-np.log(np.maximum(ref_col, 1e-300)))
        s_ = -np.log(np.maximum(np.atleast_1d(x), 1e-300))
        return (1 + len(rs_) - np.searchsorted(rs_, s_, side="left")) / (len(rs_) + 1)

    P_cal0 = stage1_with(fro["ref_sorted"], ns["cal_raw"])
    assert np.allclose(P_cal0, ns["P_cal"])
    n_rep = 0
    for rec in recs:
        if rec["n_roots"] != 1:
            continue
        r = rec["ctrls"][0]
        S = SER[rec["file"]]
        Z = S["Z"]
        s0 = rec["onset"] + rec["window_start"]
        w0 = max(s0 - 16, 0)
        Zs = Z[w0:s0 + L + 1]
        pc = stage1_with(fro["ref_sorted"], raw_pvalues(Z, [s0], support=True))[0]
        p_r = float(pval(fro["T_cal"][r], float(pc[masks[r]].min())))
        assert (p_r > ALPHA) == (r in rec["C"])
        culp = list(gidx[r])
        jo = int(np.where(masks[r])[0][np.argmin(pc[masks[r]])])
        info = dict(p_alibi=p_r, offender=cols[jo], offender_pi=float(pc[jo]),
                    offender_unit=[g for g in gnames if jo in gidx[g]],
                    offender_downstream=bool(jo in desc_(culp)),
                    offender_masked=bool(step_mask(Zs)[s0 - w0 - K0:s0 - w0 - K0 + L, jo].any()),
                    corr_max=float(np.abs(CORR[jo, culp]).max()),
                    corr_with=cols[culp[int(np.argmax(np.abs(CORR[jo, culp])))]])
        if s0 - L >= K0 + 1:
            pre = stage1_with(fro["ref_sorted"], raw_pvalues(Z, [s0 - L], support=True))[0]
            info["p_alibi_pre"] = float(pval(fro["T_cal"][r], float(pre[masks[r]].min())))
            info["p0_pre"] = float(pval(fro["T_cal_empty"], float(pre.min())))
        if p_r <= ALPHA:
            SM0 = step_mask(Zs)
            for mode in ("model", "rule"):
                steps, P_new, pc_new, saved = [], P_cal0.copy(), pc.copy(), {}
                try:
                    for it in range(3):
                        jo = int(np.where(masks[r])[0][np.argmin(pc_new[masks[r]])])
                        add = [k for k in culp if k not in par_idx[jo]]
                        if not add:
                            steps.append(dict(offender=cols[jo], added=[], note="culprit signals already parents"))
                            break
                        saved.setdefault(jo, (models[jo], list(parents[cols[jo]]), list(par_idx[jo])))
                        models[jo] = fit_one(jo, parents[cols[jo]] + [cols[k] for k in add])
                        parents[cols[jo]] = parents[cols[jo]] + [cols[k] for k in add]
                        par_idx[jo] = par_idx[jo] + add
                        ref_col = column_(jo, REFW)
                        P_new[:, jo] = rank_(ref_col, column_(jo, CALW))
                        x_ = _wp_one(Zs, [s0 - w0], jo, support=True, _SM=SM0 if mode == "model" else None)[0, 0]
                        pc_new[jo] = rank_(ref_col, x_)[0]
                        p_new = float(pval(P_new[:, masks[r]].min(1), float(pc_new[masks[r]].min())))
                        steps.append(dict(offender=cols[jo], added=[cols[k] for k in add], p_alibi=p_new))
                        n_rep += 1
                        if p_new > ALPHA:
                            break
                finally:
                    for jo_, (m_, pa_, pi_) in saved.items():
                        models[jo_], parents[cols[jo_]], par_idx[jo_] = m_, pa_, pi_
                info["repair_" + mode] = dict(steps=steps, covered=bool(steps and steps[-1].get("p_alibi", 0) > ALPHA),
                                              covered_first=bool(steps and steps[0].get("p_alibi", 0) > ALPHA))
        rec["v20"] = info
    print("miss diagnostics: %d repairs, %.0fs" % (n_rep, time.time() - t_m), flush=True)

# ----------------------------------------------------------------------------- normal check windows and false alarms
checks, fas, fa_hours = [], [], 0.0
for f, S in SER.items():
    Z, n_f = S["Z"], len(S["Z"])
    if MODE == "frozen":                                     # the frozen held-out third
        st = np.asarray(dict(ns["check_sets"])[f], dtype=int)
    else:                                                    # every attack-free window of the grid
        st = attack_free(S["lab_near"], n_f, L + GAP)
    P = raw_pvalues(Z, st, support=True)
    for s_, row in zip(st, P):
        cal = cal_for(f, int(s_))
        pc = stage1_with(cal["ref_sorted"], row[None])[0]
        checks.append(dict(file=f, s=int(s_), n_cal=cal["n_cal"], history=cal["info"].get("history"),
                           p0=float(pval(cal["T_cal_empty"], float(pc.min())))))
    if ALARM_ARG == "det":
        near = np.convolve(S["lab"], np.ones(1201), mode="same") > 0
        fa_hours += float((~near).sum()) / 3600
        starts, nxt = [], K0 + 2
        for t in np.where(ZMAX[f] > C_DET)[0]:
            if t >= nxt and t + L + 1 < n_f and not near[t - 2:t + L + 1].any():
                starts.append(int(t) + 1)
                nxt = t + L + GAP
        if starts:
            P = raw_pvalues(Z, starts, support=True)
            for s_, row in zip(starts, P):
                cal = cal_for(f, int(s_))
                pc = stage1_with(cal["ref_sorted"], row[None])[0]
                fas.append(dict(file=f, s=int(s_), n_cal=cal["n_cal"],
                                p0=float(pval(cal["T_cal_empty"], float(pc.min())))))
print("normal windows scored %.0fs" % (time.time() - t0), flush=True)


# ----------------------------------------------------------------------------- summaries
def cp(k, m):
    from scipy.stats import beta as beta_dist
    lo = 0.0 if k == 0 else beta_dist.ppf(0.025, k, m - k + 1)
    hi = 1.0 if k == m else beta_dist.ppf(0.975, k + 1, m - k)
    return [float(lo), float(hi)]


def summary(rs):
    if not rs:
        return None
    cov = [r["ctrls"][0] in r["C"] for r in rs]
    size = np.array([len(r["C"]) for r in rs])
    sing = size == 1
    return dict(n=len(rs), cov=float(np.mean(cov)), ci=cp(int(sum(cov)), len(rs)), size=float(size.mean()),
                empty=float((size == 0).mean()), singleton=float(sing.mean()),
                singleton_right=float(np.mean([c for c, s_ in zip(cov, sing) if s_])) if sing.any() else None,
                all_units=float((size == len(gnames)).mean()), half=float((size >= len(gnames) / 2).mean()),
                M_innocent=float(np.mean([bool(set(r["M"]) - set(r["ctrls"])) for r in rs])),
                M_names=float(np.mean([r["ctrls"][0] in r["M"] for r in rs])),
                khat={k: float(np.mean([r["khat"] == k for r in rs])) for k in range(4)},
                n_cal_min=int(min(r["n_cal"] for r in rs)), n_cal_median=float(np.median([r["n_cal"] for r in rs])))


one = [r for r in recs if r["n_roots"] == 1]
two = [r for r in recs if r["n_roots"] == 2]
res = dict(dataset=WHICH, L=L, mode=MODE, tail=TAIL, buffer_hours=B / 3600 if MODE == "buffer" else None, r_step=R_STEP,
           alarm=ALARM_ARG, units=gnames, single=summary(one),
           single_full_buffer=summary([r for r in one if MODE == "frozen" or r.get("history", 0) >= B]),
           single_history_ge_1h=summary([r for r in one if MODE == "frozen" or r.get("history", 0) >= HOUR]))
if two:
    cov2 = [tuple(sorted(r["ctrls"])) in {tuple(sorted(x)) for x in r["S2"]} for r in two]
    res["pair"] = dict(n=len(two), cov=float(np.mean(cov2)), ci=cp(int(sum(cov2)), len(two)),
                       n_pairs=float(np.mean([len(r["S2"]) for r in two])))
p0c = np.array([c["p0"] for c in checks])
full = np.array([MODE == "frozen" or (c["history"] or 0) >= B for c in checks])
res["normal_windows"] = dict(n=len(checks), flag=float(np.mean(p0c <= ALPHA)), ci=cp(int(np.sum(p0c <= ALPHA)), len(checks)),
                             n_full_buffer=int(full.sum()),
                             flag_full_buffer=float(np.mean(p0c[full] <= ALPHA)) if full.any() else None,
                             ci_full_buffer=cp(int(np.sum(p0c[full] <= ALPHA)), int(full.sum())) if full.any() else None)
res["alarm_info"] = dict(n_events=len(ATT), n_undetected=len(undetected), undetected=undetected)
if ALARM_ARG == "det":
    pf = np.array([x["p0"] for x in fas])
    res["false_alarm_windows"] = dict(n=len(fas), per_hour=len(fas) / max(fa_hours, 1e-9),
                                      flag=float(np.mean(pf <= ALPHA)) if len(pf) else None,
                                      ci=cp(int(np.sum(pf <= ALPHA)), len(pf)) if len(pf) else None)
if MODE == "buffer":
    infos = [c["info"] for c in CALS.values() if c["n_cal"] > 0]
    res["buffers"] = dict(n=len(CALS), with_cal=len(infos),
                          cal_attack_mean=float(np.mean([i["cal_attack"] for i in infos])) if infos else None,
                          cal_attack_max=float(np.max([i["cal_attack"] for i in infos])) if infos else None,
                          ref_attack_mean=float(np.mean([i["ref_attack"] for i in infos if i["ref_attack"] is not None]))
                          if infos else None,
                          cal_floor_mean=float(np.mean([i["cal_floor"] for i in infos])) if infos else None)
res["by_attack"] = recs
if DIAG:
    res["diag"] = DIAG[:len(recs)]
res["checks"] = [[c["file"], c["s"], c["n_cal"], c["p0"]] for c in checks]
if GRAPH_INFO is not None:
    res["graph_info"] = GRAPH_INFO
res["sens"] = SENS
res["h0"] = H0
res["support_box"] = BOX or "minmax"
# v28 (2026-11-26): common-threshold inversion. Same scores, graph, normal windows and candidate inversion as
# CULPRIT, but one threshold for every candidate: unit u stays if T_{-u}(W) ranks above level alpha among the
# calibration values of the global statistic min_j pi_j (instead of among those of T_{-u} itself).
if MODE == "frozen":
    for _r in recs:
        if "T" in _r:
            _r["C_common"] = [g_ for g_ in gnames if pval(fro["T_cal_empty"], _r["T"][g_]) > ALPHA]
# v27 (2026-11-26): the S&J baseline (v18c/sj.py: e-values from the precision matrix of normal data, e-BH at alpha) on
# the same windows; a unit is selected when one of its signals is. Label-free. Stored as res["sj"][attack id].
if os.environ.get("CULPRIT_SJ") == "1":
    import importlib.util
    _spec = importlib.util.spec_from_file_location("sj", os.path.join(CODE, "v18c", "sj.py"))
    _sjm = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_sjm)
    _LAGS, _D = 2, d * 3
    _n, _s1, _s2 = 0, np.zeros(_D), np.zeros((_D, _D))
    for _Zt in _train_z(ns):                                  # covariance of (x_t, x_{t-1}, x_{t-2}) in chunks
        for _a in range(0, len(_Zt) - _LAGS, 50000):
            _S = _sjm.stack(_Zt[_a:_a + 50000 + _LAGS], _LAGS)
            _n += len(_S); _s1 += _S.sum(0); _s2 += _S.T @ _S
    _mu = _s1 / _n
    _C = _s2 / _n - np.outer(_mu, _mu)
    _C += 1e-6 * np.trace(_C) / _D * np.eye(_D)
    _sj = _sjm.SJ.__new__(_sjm.SJ)
    _sj.lags, _sj.d, _sj.mu, _sj.Theta = _LAGS, d, _mu, np.linalg.inv(_C)
    _sj.diag = np.diag(_sj.Theta)[:d]
    _sj.xm, _sj.xs = _mu[:d], np.sqrt(np.maximum(np.diag(_C)[:d], 1e-12))
    _unit_of = {k_: g_ for g_ in gnames for k_ in gidx[g_]}
    res["sj"] = {}
    for _aid, _f, _s0, _dur in ATT:
        _Z = SER[_f]["Z"]
        if _s0 + L > len(_Z) or _s0 < _LAGS:
            continue
        _sel = _sj.select(_Z[_s0 - _LAGS:_s0], _Z[_s0:_s0 + L], alpha=ALPHA)
        res["sj"][str(_aid)] = sorted({_unit_of[k_] for k_ in _sel if k_ in _unit_of})
    print("S&J: %d windows, mean units selected %.2f" % (len(res["sj"]), np.mean([len(v_) for v_ in res["sj"].values()])), flush=True)
if os.environ.get("CULPRIT_DEBUGP") == "1" and "_frozen_wp" in ns:      # how many raw stage-1 scores the variant changes
    _Z = SER["attack"]["Z"]
    _st = np.array([a_[2] for a_ in ATT if a_[2] + L < len(_Z)])
    _P1, _P0 = ns["window_pvalues"](_Z, _st, support=True), ns["_frozen_wp"](_Z, _st, support=True)
    _SMw = ns["step_mask"](_Z)[_st[:, None] - K0 + np.arange(L)[None, :]].any(1)
    print("DEBUGP: scores %d, masked %d, changed %d, changed among masked %d, smaller %d" % (
        _P1.size, int(_SMw.sum()), int((np.abs(_P1 - _P0) > 1e-12).sum()), int(((np.abs(_P1 - _P0) > 1e-12) & _SMw).sum()),
        int((_P1 < _P0 - 1e-12).sum())), flush=True)
res["mean_variant"] = MEANV
res["model_variant"] = MODELV
res["support_scope"] = SUPPORT
json.dump(res, open(OUT, "w"), indent=1, default=float)
for k, v in res.items():
    if k not in ("by_attack", "checks"):
        print(k, v)
print("done %.0fs" % (time.time() - t0))
