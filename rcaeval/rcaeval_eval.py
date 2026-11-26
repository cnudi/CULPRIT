"""CULPRIT on RCAEval RE1-OB (Online Boutique, 125 single-fault cases) with HAI's frozen settings, run once.

Graph, units and protocol: rcaeval_spec.py (fixed from documentation before any method ran on fault data).
Everything else is copied from itrust/wadi_eval.py (itself HAI's held-out configuration): every metric regressed
(least squares, standardized units, ridge 1e-3) on its own two lags and its documented parents at lag one; stage-1
p-values from the exact Gaussian window statistics, or clipped statistics (2.5 sd) for metrics whose fitting
residuals have excess kurtosis > 1; stage 1 ranks each metric's statistic against reference windows, stage 2
calibrates the alibi statistic; support rule "step" (a residual step whose documented parents, at lag 0 or 1, leave
the fitted range is dropped, and such a window gets no mean test); alpha = 0.1, k <= 2; windows of L seconds.

Usage: python3 -I rcaeval_eval.py RE1_OB_DIR OUT.json L
  RE1_OB_DIR holds <service>_<fault>/<rep>/data.csv and inject_time.txt (the dataset is read as data only).
  CULPRIT_OFFICIAL=1 adds the authors' CIRCA and BARO (HIST = 600 s before the injection).
"""
import glob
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rcaeval_spec import FAULTS, GAP, PRE, edges, is_dag, service_of  # noqa: E402

ROOT, OUT = sys.argv[1], sys.argv[2]
L = int(sys.argv[3]) if len(sys.argv) > 3 else 60
STAGE1, LAGP, K0, ENV, MARGIN = "rank", 1, 2, "step", 0.0          # HAI's frozen configuration
ALPHA, RIDGE, CLIP = 0.10, 1e-3, 2.5
OFFICIAL = os.environ.get("CULPRIT_OFFICIAL", "0") == "1"
HIST = 600
t0 = time.time()


# ----------------------------------------------------------------------------- data (RCAEval's preprocessing)
def read_case(path):
    df = pd.read_csv(path)
    if "time.1" in df:
        df = df.drop(columns=["time.1"])
    df = df.loc[:, ~df.columns.str.endswith("_latency-50")]
    df = df.rename(columns={c: c.replace("_latency-90", "_latency") for c in df.columns if c.endswith("_latency-90")})
    df = df.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    return df


paths = sorted(glob.glob(os.path.join(ROOT, "**", "data.csv"), recursive=True))
cases = []
for p in paths:
    rep_dir = os.path.dirname(p)
    sf = os.path.basename(os.path.dirname(rep_dir))
    service, fault = sf.rsplit("_", 1)
    assert fault in FAULTS, sf
    inj = int(open(os.path.join(rep_dir, "inject_time.txt")).read().split()[0])
    df = read_case(p)
    cases.append(dict(id="%s_%s_%s" % (service, fault, os.path.basename(rep_dir)), service=service, fault=fault,
                      inject=inj, df=df))
assert cases, "no data.csv under " + ROOT
common = sorted(set.intersection(*[set(c["df"].columns) - {"time"} for c in cases]))
step = float(np.median(np.concatenate([np.diff(c["df"]["time"].values) for c in cases])))
print("%d cases, %d common metrics (per case %d-%d), median step %.2f s, %.0fs" % (
    len(cases), len(common), min(len(c["df"].columns) - 1 for c in cases), max(len(c["df"].columns) - 1 for c in cases),
    step, time.time() - t0), flush=True)
cols = common
d = len(cols)
units = sorted({service_of(c) for c in cols})
COMPONENTS = {u: [c for c in cols if service_of(c) == u] for u in units}
comp_of = {c: service_of(c) for c in cols}
gnames = units
gidx = {g: [cols.index(p) for p in COMPONENTS[g]] for g in gnames}
EDGES = edges(cols)
assert is_dag(EDGES, cols)
parents = {c: [] for c in cols}
for a, b in EDGES:
    parents[b].append(a)
par_idx = [[cols.index(p) for p in parents[c]] for c in cols]
missing_root = sorted({c["service"] for c in cases} - set(units))
print("units %s; %d edges; culprit services without metrics: %s" % (units, len(EDGES), missing_root), flush=True)

# split the PRE seconds before each injection into thirds: training, stage-1 reference (overlapping windows, 1 s
# apart, since ranks need many more reference windows than metrics) and calibration windows (L + GAP apart, alternately
# stage-2 calibration and held-out check); the fault window starts at the injection
for c in cases:
    t = c["df"]["time"].values
    X = c["df"][cols].values.astype(float)
    s_inj = int(np.searchsorted(t, c["inject"], side="left"))      # first row at or after the injection
    s_pre = int(np.searchsorted(t, c["inject"] - PRE, side="left"))
    span = s_inj - s_pre
    c.update(X=X, s_inj=s_inj, s_pre=s_pre, t1=s_pre + span // 3, t2=s_pre + 2 * span // 3)
    del c["df"]
centre = {c["id"]: c["X"][c["s_pre"]:c["t1"]].mean(0) for c in cases}
pooled = np.vstack([c["X"][c["s_pre"]:c["t1"]] - centre[c["id"]] for c in cases])
sd = pooled.std(0)
sd[sd < 1e-9] = 1.0                                                  # constant metrics keep raw units


def std_case(c):
    return (c["X"] - centre[c["id"]]) / sd


Zc = {c["id"]: std_case(c) for c in cases}
train = {c["id"]: Zc[c["id"]][c["s_pre"]:c["t1"]] for c in cases}
fit_raw = np.vstack(list(train.values()))
zlo, zhi = fit_raw.min(0), fit_raw.max(0)


def lag(Z, k, j):
    return Z[K0 - k:len(Z) - k, j]


def design(Z, j):
    feats = [np.ones(len(Z) - K0), lag(Z, 1, j), lag(Z, 2, j)]
    for p in par_idx[j]:
        feats += [lag(Z, k, p) for k in range(1, LAGP + 1)]
    return np.column_stack(feats)


models = []
for j in range(d):
    As, ys = [], []
    for Z in train.values():
        if len(Z) > K0 + 1:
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
print("fit %.0fs on %d rows; robust statistics for %d of %d metrics" % (
    time.time() - t0, len(fit_raw), sum(m["robust"] for m in models), d), flush=True)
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


# ----------------------------------------------------------------------------- calibration windows
R_list, P_list, WM_list, owner = [], [], [], []
for c in cases:
    Z = Zc[c["id"]]
    rs = np.arange(max(c["t1"], K0 + 1), c["t2"] - L + 1, 1, dtype=int)            # reference: overlapping
    if len(rs):
        R_list.append(window_pvalues(Z, rs))
    st = np.arange(max(c["t2"], K0 + 1), c["s_inj"] - L + 1, L + GAP, dtype=int)   # calibration and check
    if len(st):
        P_list.append(window_pvalues(Z, st))
        WM_list.append(Z[st[:, None] + np.arange(L)[None, :]].mean(1))
        owner += [(c["id"], int(s_)) for s_ in st]
ref_raw = np.vstack(R_list)
P_raw = np.vstack(P_list)
WM = np.vstack(WM_list)
wm_sd = WM.std(0) + 1e-9
lab3 = np.where(np.arange(len(P_raw)) % 2 == 0, 1, 2)          # 1: stage-2 calibration, 2: held-out check
cal_raw = P_raw[lab3 == 1]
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


print("calibration: %d windows, reference %d (overlapping), check %d, %.0fs" % (n, len(ref_sorted), int((lab3 == 2).sum()),
                                                                  time.time() - t0), flush=True)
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


# ----------------------------------------------------------------------------- fault windows
recs = []
for c in cases:
    Z = Zc[c["id"]]
    s0 = c["s_inj"]
    if s0 + L > len(Z) or s0 < K0 + 1:
        recs.append(dict(id=c["id"], fault=c["fault"], ctrls=[c["service"]], n_roots=0, skipped="short series"))
        continue
    ctrls = {c["service"]}
    p = stage1(window_pvalues(Z, [s0]))[0]
    pc = test_pvalues(Z, [s0])[0]
    sm = step_mask(Z)[s0 - K0:s0 - K0 + L]
    msk = sm.any(0)
    pm = 2 * norm.sf(np.abs(Z[s0:s0 + L].mean(0) / wm_sd))
    T = {g: float(pc[masks[g]].min()) for g in gnames}
    C = [g for g in gnames if pval(T_cal[g], T[g]) > ALPHA]
    S2 = [pr for pr in pairs if pval(T_cal_pair[pr], float(pc[masks[pr[0]] & masks[pr[1]]].min())) > ALPHA]
    p0 = pval(T_cal_empty, float(pc.min()))
    khat = 0 if p0 > ALPHA else (1 if C else (2 if S2 else 3))
    gscore = {g: (float(p[gidx[g]].min()), -float(-np.log(np.maximum(p[gidx[g]], 1e-300)).max())) for g in gnames}
    order = sorted(gnames, key=lambda g: gscore[g])
    gm = {g: float(pm[gidx[g]].min()) for g in gnames}
    order_m = sorted(gnames, key=lambda g: gm[g])
    big = len(gnames) + 1                                   # a culprit without metrics ranks last
    rank_of = lambda o, g: (o.index(g) + 1) if g in o else big
    extra = {}
    if OFFICIAL:
        h0 = max(s0 - HIST, 0)
        hist_, wnd_ = Z[h0:s0], Z[s0:s0 + L]

        def unit_order(o):
            return sorted(gnames, key=lambda g: min(o.index(k) for k in gidx[g]))
        rc = {}
        for t_, ck in CIRCA.items():
            oc = unit_order(ck.rank(hist_, wnd_))
            rc[str(t_)] = [rank_of(oc, g) for g in sorted(ctrls)]
        ob = unit_order(baro_rank(hist_, wnd_))
        extra = dict(root_rank_circa=rc, root_rank_baro=[rank_of(ob, g) for g in sorted(ctrls)], hist_len=int(s0 - h0))
    off = {}
    for g in sorted(ctrls):
        if g in masks:
            off[g] = cols[int(np.where(masks[g])[0][np.argmin(pc[masks[g]])])]
    recs.append(dict(
        id=c["id"], fault=c["fault"], ctrls=sorted(ctrls), n_roots=1, T=T, C=C, S2=[list(x) for x in S2], khat=khat,
        p0=p0, root_rank=[rank_of(order, g) for g in sorted(ctrls)], root_rank_m=[rank_of(order_m, g) for g in sorted(ctrls)],
        bh_cond=sorted({comp_of[cols[k]] for k in bh(p, ALPHA)}), bh_marg=sorted({comp_of[cols[k]] for k in bh(pm, ALPHA)}),
        top_points=[cols[k] for k in np.argsort(p)[:5]], top_p=[float(x) for x in np.sort(p)[:5]],
        offender=off, masked=[cols[k] for k in np.where(msk)[0]], **extra,
        out_range={cols[k]: float(v) for k, v in enumerate(np.maximum(Z[s0:s0 + L] - zhi, zlo - Z[s0:s0 + L]).max(0))
                   if v > 0}))
print("faults scored %.0fs" % (time.time() - t0), flush=True)

# normal check windows (the held-out third): how often is some mechanism flagged in normal operation?
null_p0 = []
for (cid, s_), l3 in zip(owner, lab3):
    if l3 == 2:
        null_p0.append(pval(T_cal_empty, float(test_pvalues(Zc[cid], [s_])[0].min())))


def cp(k, m):
    lo = 0.0 if k == 0 else beta_dist.ppf(0.025, k, m - k + 1)
    hi = 1.0 if k == m else beta_dist.ppf(0.975, k + 1, m - k)
    return [float(lo), float(hi)]


one = [r for r in recs if "skipped" not in r]
skipped = [r["id"] for r in recs if "skipped" in r]
res = dict(dataset="RCAEval RE1-OB", L=L, step_s=step, stage1=STAGE1, env=ENV, n_cal=int(n), n_ref=int(len(ref_sorted)),
           n_points=d, points=cols, components=gnames, n_edges=len(EDGES), edges=EDGES, n_cases=len(cases),
           n_single=len(one), skipped=skipped, missing_root_services=missing_root,
           robust_points=[cols[j] for j in range(d) if models[j]["robust"]])
cov1 = [r["ctrls"][0] in r["C"] for r in one]
res["culprit_single"] = dict(cov=float(np.mean(cov1)), ci=cp(sum(cov1), len(cov1)),
                             size=float(np.mean([len(r["C"]) for r in one])),
                             empty=float(np.mean([len(r["C"]) == 0 for r in one])),
                             singleton=float(np.mean([len(r["C"]) == 1 for r in one])),
                             all_units=float(np.mean([len(r["C"]) == len(gnames) for r in one])))
res["khat_single"] = {k: float(np.mean([r["khat"] == k for r in one])) for k in range(4)}
for r in one:
    r["cov_culprit"] = r["ctrls"][0] in r["C"]
for key, name in [("bh_cond", "graph_residual_bh"), ("bh_marg", "per_node_bh")]:
    cv = [r["ctrls"][0] in r[key] for r in one]
    for r, v in zip(one, cv):
        r["cov_" + name] = v
    res[name] = dict(cov=float(np.mean(cv)), ci=cp(sum(cv), len(cv)), size=float(np.mean([len(r[key]) for r in one])))
m1 = len(one)
q_idx = math.ceil((1 - ALPHA) * m1) - 1


def loo_cut(ranks, name):
    cv, sz = [], []
    for i in range(m1):
        k = int(np.sort(np.delete(ranks, i))[min(q_idx, m1 - 2)])
        cv.append(bool(ranks[i] <= k))
        sz.append(min(k, len(gnames)))
    for r, v in zip(one, cv):
        r["cov_" + name] = v
    return dict(cov=float(np.mean(cv)), ci=cp(sum(cv), m1), size=float(np.mean(sz)), top1=float(np.mean(ranks == 1)))


for key, name in [("root_rank", "rank_graph"), ("root_rank_m", "rank_marginal")]:
    res[name] = loo_cut(np.array([r[key][0] for r in one]), name)
if OFFICIAL:
    tau_env = int(os.environ.get("CULPRIT_CIRCA_TAU", "-1"))
    top1_tau = {t_: float(np.mean([r["root_rank_circa"][str(t_)][0] == 1 for r in one])) for t_ in (0, 1, 2, 3)}
    tau_ = tau_env if tau_env >= 0 else max((0, 1, 2, 3), key=lambda t_: (top1_tau[t_], -t_))
    res["circa_tau"] = dict(used=tau_, top1_by_tau=top1_tau, from_env=tau_env >= 0)
    res["rank_circa"] = loo_cut(np.array([r["root_rank_circa"][str(tau_)][0] for r in one]), "rank_circa")
    res["rank_baro"] = loo_cut(np.array([r["root_rank_baro"][0] for r in one]), "rank_baro")
    res["hist_len_median"] = float(np.median([r["hist_len"] for r in one]))
T_root = np.array([r["T"].get(r["ctrls"][0], 0.0) for r in one])
cv, sz = [], []
for i, r in enumerate(one):
    ref = np.delete(T_root, i)
    Ci = [g for g in gnames if (1 + (ref <= r["T"][g]).sum()) / m1 > ALPHA]
    cv.append(r["ctrls"][0] in Ci)
    sz.append(len(Ci))
    r["cov_culprit_inc"] = cv[-1]
res["culprit_inc"] = dict(cov=float(np.mean(cv)), ci=cp(sum(cv), m1), size=float(np.mean(sz)))
res["by_fault"] = {f: dict(n=sum(r["fault"] == f for r in one),
                           cov=float(np.mean([r["cov_culprit"] for r in one if r["fault"] == f])))
                   for f in FAULTS if any(r["fault"] == f for r in one)}
res["normal_test_windows"] = dict(n=len(null_p0), reject_empty_rate=float(np.mean(np.array(null_p0) <= ALPHA)))
res["by_attack"] = recs
json.dump(res, open(OUT, "w"), indent=1, default=float)
for k, v in res.items():
    if k not in ("by_attack", "edges", "points"):
        print(k, v)
print("done %.0fs" % (time.time() - t0))
