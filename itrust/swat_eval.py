"""CULPRIT on SWaT (A1, Dec 2015) with the settings frozen on HAI, run once: units = the six process stages.

Everything that is not SWaT-specific is copied from hai/hai_eval.py with the configuration used for the held-out
HAI 20.07 runs in the paper ("rank lin1 unit step 0 test copy"): every point regressed (least squares, standardized
units, ridge 1e-3) on its own two lags and its documented parents at lag one (swat_spec.EDGES); stage-1 p-values from
the exact Gaussian window statistics, or clipped statistics (2.5 sd) for points whose fitting residuals have excess
kurtosis > 1; stage 1 ranks each point's statistic against reference windows, stage 2 calibrates the alibi
statistic; support rule "step" (a residual step whose documented parents leave the fitted range is dropped, and such
a window gets no mean test); alpha = 0.1, k <= 2; windows of L seconds (1 Hz).

SWaT-specific choices, fixed before any method was run on the attack data:
  fitting data   the normal file from 22:00 on 12-22, i.e. without the first six hours after the plant started empty
                 at 16:00 (the dataset paper, Sec. 4.1: tanks take about 5-6 hours to fill and stabilize);
  calibration    CAL=test (as on HAI): normal windows of the attack file at least 10 minutes from any labeled attack,
                 L + 60 s apart, split in thirds (stage-1 reference / stage-2 calibration / held-out check);
                 CAL=normal: fit on the normal file without its last 36 hours, calibrate on those 36 hours;
  truth          the attacked stages of each listed attack (swat_spec.ATTACKS); single-stage attacks are the
                 single-unit incidents, two-stage attacks the two-root ones;
  CIRCA          tau_max picked by top-1 over the single-stage attacks (as on the HAI development release; this
                 uses the labels); BARO and CIRCA learn on the 600 s before the onset, cut at any earlier attack.

Usage: python3 -I swat_eval.py NORMAL.npz ATTACK.npz OUT.json L [CAL: test|normal] [ALARM: onset|det]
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
from swat_spec import ATTACKS, EDGES, STAGES, attack_targets  # noqa: E402

NORMAL, ATTACK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
L = int(sys.argv[4]) if len(sys.argv) > 4 else 60
CAL = sys.argv[5] if len(sys.argv) > 5 else "test"
ALARM = sys.argv[6] if len(sys.argv) > 6 else "onset"
STAGE1, LAGP, QUAD, K0, ENV, MARGIN = "rank", 1, False, 2, "step", 0.0      # HAI's frozen configuration
ALPHA, GAP, RIDGE, CLIP = 0.10, 60, 1e-3, 2.5
OFFICIAL = os.environ.get("CULPRIT_OFFICIAL", "0") == "1"
HIST = 600
EPOCH = dt.datetime(1970, 1, 1)

t0 = time.time()
nz, az = np.load(NORMAL), np.load(ATTACK)
cols = [str(c) for c in nz["columns"]]
assert cols == [str(c) for c in az["columns"]]
tn = nz["t"]
start_fit = int(np.searchsorted(tn, (dt.datetime(2015, 12, 22, 22, 0, 0) - EPOCH).total_seconds()))
Xn = nz["X"][start_fit:]
if CAL == "normal":
    hold = 36 * 3600
    train = {"normal": Xn[:-hold]}
    cal_series = Xn[-hold:]
else:
    train = {"normal": Xn}
tests = {"attack": dict(X=az["X"], t=az["t"], attack=az["label"].astype(int))}

COMPONENTS = dict(STAGES)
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


models = []
for j in range(d):
    As, ys = [], []
    for k in train:
        Z = std(train[k])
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


# ----------------------------------------------------------------------------- calibration windows
check_sets = []
Za = std(tests["attack"]["X"])
lab_a = tests["attack"]["attack"]
if CAL == "test":
    st = normal_starts(lab_a, len(Za), L + GAP)
    P_raw = window_pvalues(Za, st)
    wm_sd = Za[st[:, None] + np.arange(L)[None, :]].mean(1).std(0) + 1e-9
    lab3 = np.arange(len(st)) % 3
    ref_raw, cal_raw = P_raw[lab3 == 0], P_raw[lab3 == 1]
    check_sets.append(("attack", st[lab3 == 2]))
else:
    Zc = std(cal_series)
    cst = np.arange(K0, len(Zc) - L, L + GAP)
    P_raw = window_pvalues(Zc, cst)
    wm_sd = Zc[cst[:, None] + np.arange(L)[None, :]].mean(1).std(0) + 1e-9
    ref_raw, cal_raw = P_raw[1::2], P_raw[0::2]
    check_sets.append(("attack", normal_starts(lab_a, len(Za), 600)))
ref_sorted = np.sort(-np.log(np.maximum(ref_raw, 1e-300)), axis=0)


def stage1(Praw):
    s_ = -np.log(np.maximum(Praw, 1e-300))
    ge = len(ref_sorted) - np.stack([np.searchsorted(ref_sorted[:, j], s_[:, j], side="left")
                                      for j in range(d)], axis=1)
    return (1 + ge) / (len(ref_sorted) + 1)


P_cal = stage1(cal_raw)
n = len(P_cal)


def test_pvalues(Z, starts):
    return stage1(window_pvalues(Z, starts, support=True))


print("calibration: %d windows (%s), reference %d, %.0fs" % (n, CAL, len(ref_sorted), time.time() - t0), flush=True)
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
ta = tests["attack"]["t"]
onsets = np.where(np.diff(np.r_[0, lab_a]) == 1)[0]
ATT_ITER = []
for a in ATTACKS:
    aid, start, _ = a
    yr = 2016 if start.startswith("01-") else 2015
    ts = (dt.datetime.strptime("%d-%s" % (yr, start), "%Y-%m-%d %H:%M:%S") - EPOCH).total_seconds()
    s_ = int(onsets[np.argmin(np.abs(ta[onsets] - ts))])
    assert abs(ta[s_] - ts) < 90, (aid, ta[s_] - ts)
    seg_end = s_ + int(np.argmin(lab_a[s_:] == 1))
    ATT_ITER.append(("A%02d" % aid, s_, seg_end - s_, sorted(attack_targets(a)[0]), sorted(attack_targets(a)[1])))
assert len({x[1] for x in ATT_ITER}) == len(ATT_ITER) == 34
recs, undetected, delays = [], [], []
ZMAX = np.abs(Za).max(axis=1)
for aid, s0, dur, units_, pts in ATT_ITER:
    s_on = s0
    if ALARM == "det":
        hits = np.where(ZMAX[s0:s0 + dur] > C_DET)[0]
        if len(hits) == 0:
            undetected.append(aid)
            continue
        delays.append(int(hits[0]))
        s0 = s0 + int(hits[0]) + 1
    ctrls = set(units_)
    Z = Za
    # the window's statistics read rows s0 - 2 .. s0 + L - 1 only: compute them on a slice (same numbers, faster)
    w0 = max(s0 - 16, 0)
    Zs, s0s = Za[w0:s0 + L + 1], s0 - w0
    p = stage1(window_pvalues(Zs, [s0s]))[0]
    pc = test_pvalues(Zs, [s0s])[0]
    sm = step_mask(Zs)[s0s - K0:s0s - K0 + L]
    msk = sm.any(0)
    mfrac = {cols[k]: round(float(sm[:, k].mean()), 2) for k in np.where(msk)[0]}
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
        att_before = np.where(lab_a[:s_on] == 1)[0]
        h0 = max(s_on - HIST, int(att_before[-1]) + 1 if len(att_before) else 0, 0)
        hist_, wnd_ = Z[h0:s_on], Z[s0:s0 + L]

        def unit_order(o):
            return sorted(gnames, key=lambda g: min(o.index(k) for k in gidx[g]))
        rc = {}
        for t_, ck in CIRCA.items():
            oc = unit_order(ck.rank(hist_, wnd_))
            rc[str(t_)] = [oc.index(g) + 1 for g in sorted(ctrls)]
        ob = unit_order(baro_rank(hist_, wnd_))
        extra = dict(root_rank_circa=rc, root_rank_baro=[ob.index(g) + 1 for g in sorted(ctrls)],
                     hist_len=int(s_on - h0))
    recs.append(dict(
        id=aid, onset=(EPOCH + dt.timedelta(seconds=int(ta[s_on]))).strftime("%m-%d %H:%M:%S"),
        window_start=int(s0 - s_on), duration=dur, ctrls=sorted(ctrls), points=pts, n_roots=len(ctrls),
        T=T, C=C, S2=[list(x) for x in S2], khat=khat, p0=p0,
        root_rank=[order.index(g) + 1 for g in sorted(ctrls)], root_rank_m=[order_m.index(g) + 1 for g in sorted(ctrls)],
        order=order, order_m=order_m,
        bh_cond=sorted({comp_of[cols[k]] for k in bh(p, ALPHA)}), bh_marg=sorted({comp_of[cols[k]] for k in bh(pm, ALPHA)}),
        top_points=[cols[k] for k in np.argsort(p)[:5]], top_p=[float(x) for x in np.sort(p)[:5]],
        offender={g: cols[int(np.where(masks[g])[0][np.argmin(pc[masks[g]])])] for g in sorted(ctrls)},
        masked=[cols[k] for k in np.where(msk)[0]], masked_frac=mfrac, **extra,
        out_range={cols[k]: float(v) for k, v in enumerate(np.maximum(Z[s0:s0 + L] - zhi, zlo - Z[s0:s0 + L]).max(0))
                   if v > 0}))
print("attacks scored %.0fs" % (time.time() - t0), flush=True)

null_p0 = []
for f, st_ in check_sets:
    if len(st_):
        null_p0 += [pval(T_cal_empty, float(row.min())) for row in test_pvalues(Za, st_)]
fa_p0, fa_hours = [], 0.0
if ALARM == "det":
    near = np.convolve(lab_a, np.ones(1201), mode="same") > 0
    fa_hours += float((~near).sum()) / 3600
    starts, nxt = [], K0 + 2
    for t in np.where(ZMAX > C_DET)[0]:
        if t >= nxt and t + L + 1 < len(Za) and not near[t - 2:t + L + 1].any():
            starts.append(int(t) + 1)
            nxt = t + L + GAP
    if starts:
        fa_p0 += [pval(T_cal_empty, float(row.min())) for row in test_pvalues(Za, starts)]


def cp(k, m):
    lo = 0.0 if k == 0 else beta_dist.ppf(0.025, k, m - k + 1)
    hi = 1.0 if k == m else beta_dist.ppf(0.975, k + 1, m - k)
    return [float(lo), float(hi)]


one = [r for r in recs if r["n_roots"] == 1]
two = [r for r in recs if r["n_roots"] == 2]
res = dict(dataset="SWaT A1 Dec 2015", L=L, cal=CAL, alarm=ALARM, stage1=STAGE1, env=ENV, n_cal=int(n),
           n_ref=int(len(ref_sorted)), n_points=d, components=gnames, n_edges=len(EDGES),
           n_single=len(one), n_double=len(two), robust_points=[cols[j] for j in range(d) if models[j]["robust"]])
cov1 = [r["ctrls"][0] in r["C"] for r in one]
res["culprit_single"] = dict(cov=float(np.mean(cov1)), ci=cp(sum(cov1), len(cov1)),
                             size=float(np.mean([len(r["C"]) for r in one])),
                             empty=float(np.mean([len(r["C"]) == 0 for r in one])),
                             singleton=float(np.mean([len(r["C"]) == 1 for r in one])),
                             all_units=float(np.mean([len(r["C"]) == len(gnames) for r in one])))
if two:
    cov2 = [tuple(sorted(r["ctrls"])) in {tuple(sorted(x)) for x in r["S2"]} for r in two]
    res["culprit_pair"] = dict(cov=float(np.mean(cov2)), ci=cp(sum(cov2), len(cov2)),
                               n_pairs=float(np.mean([len(r["S2"]) for r in two])),
                               union=float(np.mean([len({g for x in r["S2"] for g in x}) for r in two])),
                               C_empty=float(np.mean([len(r["C"]) == 0 for r in two])))
res["khat_single"] = {k: float(np.mean([r["khat"] == k for r in one])) for k in range(4)}
res["khat_double"] = {k: float(np.mean([r["khat"] == k for r in two])) for k in range(4)} if two else {}
for key, name in [("bh_cond", "graph_residual_bh"), ("bh_marg", "per_node_bh")]:
    cv = [r["ctrls"][0] in r[key] for r in one]
    res[name] = dict(cov=float(np.mean(cv)), ci=cp(sum(cv), len(cv)), size=float(np.mean([len(r[key]) for r in one])))
m1 = len(one)
q_idx = math.ceil((1 - ALPHA) * m1) - 1


def loo_cut(ranks):
    cv, sz = [], []
    for i in range(m1):
        k = int(np.sort(np.delete(ranks, i))[min(q_idx, m1 - 2)])
        cv.append(ranks[i] <= k)
        sz.append(k)
    return dict(cov=float(np.mean(cv)), ci=cp(sum(cv), m1), size=float(np.mean(sz)), top1=float(np.mean(ranks == 1)))


for key, name in [("root_rank", "rank_graph"), ("root_rank_m", "rank_marginal")]:
    res[name] = loo_cut(np.array([r[key][0] for r in one]))
if OFFICIAL:
    tau_env = int(os.environ.get("CULPRIT_CIRCA_TAU", "-1"))
    top1_tau = {t_: float(np.mean([r["root_rank_circa"][str(t_)][0] == 1 for r in one])) for t_ in (0, 1, 2, 3)}
    tau_ = tau_env if tau_env >= 0 else max((0, 1, 2, 3), key=lambda t_: (top1_tau[t_], -t_))
    res["circa_tau"] = dict(used=tau_, top1_by_tau=top1_tau, from_env=tau_env >= 0)
    res["rank_circa"] = loo_cut(np.array([r["root_rank_circa"][str(tau_)][0] for r in one]))
    res["rank_baro"] = loo_cut(np.array([r["root_rank_baro"][0] for r in one]))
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
                    undetected=undetected, median_delay=float(np.median(delays)) if delays else 0.0, delays=delays)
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
