"""Synthetic benchmark for CULPRIT.

Structural time series on a random DAG with self-lags. Incidents are soft interventions on one root
(or two roots) for L steps: intercept shift, drift, stuck-at value, or variance increase.

Usage: python3 synth.py <experiment> <out.json>
experiments: main | lcurve | multiroot | graph | runtime | online
"""
import json
import math
import sys
import time

import numpy as np
from scipy.stats import norm

sys.path.insert(0, ".")
import itertools

from culprit_core import (alibi_pvalues_pairs, alibi_pvalues_singletons, alibi_pvalues_sets, design, fit_models,
                          support_mask,
                          robust_moments,
                          incident_calibrated_pvalues, lagged, must_include, pairs, std_residuals,
                          step_residuals_pred, t_minus_set, window_pvalues, window_pvalues_pred,
                          windows_from_series, _t_minus_singletons)

ALPHA = 0.10
import os as _os
SUPPORT = _os.environ.get("CULPRIT_SUPPORT", "1") == "1"   # support rule on by default
OFFICIAL = _os.environ.get("CULPRIT_OFFICIAL", "1") == "1"  # CIRCA and BARO from the authors' code (main, tails)


# ----------------------------------------------------------------------------- system
def make_system(d, rng, max_par=2):
    parents = [[] for _ in range(d)]
    W = np.zeros((d, d))
    for j in range(1, d):
        k = int(rng.integers(1, min(max_par, j) + 1))
        ps = sorted(rng.choice(j, size=k, replace=False).tolist())
        parents[j] = ps
        for p in ps:
            W[j, p] = rng.uniform(0.6, 1.0) * rng.choice([-1, 1])
    return dict(parents=parents, W=W, a=rng.uniform(0.2, 0.6, size=d), s=rng.uniform(0.5, 1.0, size=d), d=d)


def gfun(x, kind):
    # "sat": saturating response (queues, valves at their limits): close to linear in normal
    # operation, but a linear fit over-predicts once an incident pushes the parent far out.
    return x if kind == "lin" else 2.0 * math.tanh(x / 2.0)


def simulate(sysm, T, rng, gkind="lin", noise="gauss", rho=0.0, x0=None, ivs=(), scale=None):
    d, P, W, a, s = sysm["d"], sysm["parents"], sysm["W"], sysm["a"], sysm["s"]
    X = np.zeros((T, d))
    prev = np.zeros(d) if x0 is None else x0.copy()
    eprev = np.zeros(d)
    for t in range(T):
        if noise == "t3":
            e = rng.standard_t(3, size=d) / math.sqrt(3.0)
        else:
            e = rng.standard_normal(d)
        if rho > 0:
            e = rho * eprev + math.sqrt(1 - rho ** 2) * e
            eprev = e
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
            v = a[j] * prev[j] + sum(W[j, p] * gfun(x[p], gkind) for p in P[j]) + sj * e[j] + add
            x[j] = v if stuck is None else stuck
        X[t] = x
        prev = x
    return X


def simulate_lin_fast(sysm, T, rng, noise="gauss", rho=0.0):
    """Normal operation of a linear system: X_t = (I - W)^{-1} (a * X_{t-1} + s * e_t). Same law as simulate()."""
    d, W, a, s = sysm["d"], sysm["W"], sysm["a"], sysm["s"]
    M = np.linalg.inv(np.eye(d) - W)
    if noise == "t3":
        E = rng.standard_t(3, size=(T, d)) / math.sqrt(3.0)
    else:
        E = rng.standard_normal((T, d))
    if rho > 0:
        for t in range(1, T):
            E[t] = rho * E[t - 1] + math.sqrt(1 - rho ** 2) * E[t]
    X = np.zeros((T, d))
    prev = np.zeros(d)
    for t in range(T):
        prev = M @ (a * prev + s * E[t])
        X[t] = prev
    return X


def descendants(parents, r):
    d = len(parents)
    children = [[] for _ in range(d)]
    for j in range(d):
        for p in parents[j]:
            children[p].append(j)
    out, stack = set(), [r]
    while stack:
        u = stack.pop()
        for c in children[u]:
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


KINDS = ("shift", "drift", "stuck", "var")


def random_incident(sysm, rng, L, roots=None, n_roots=1, kinds=KINDS):
    d = sysm["d"]
    has_child = [j for j in range(d) if descendants(sysm["parents"], j)]
    if roots is None:
        roots = rng.choice(has_child, size=n_roots, replace=False).tolist()
    ivs = []
    for r in roots:
        kind = rng.choice(list(kinds))
        iv = dict(root=int(r), kind=str(kind), start=100)
        if kind == "shift":
            iv["size"] = rng.uniform(2.0, 5.0) * rng.choice([-1, 1])
        elif kind == "drift":
            iv["size"] = rng.uniform(3.0, 8.0) * rng.choice([-1, 1])
            iv["ramp"] = L
        elif kind == "var":
            iv["size"] = rng.uniform(3.0, 6.0)
        ivs.append(iv)
    return ivs


def run_incident(sysm, rng, L, gkind, noise, rho, ivs):
    # burn-in of 100 normal steps, then the intervention for L steps; stuck-at uses the last value
    pre = simulate(sysm, 100, rng, gkind, noise, rho)
    for iv in ivs:
        iv["start"] = 0
        if iv["kind"] == "stuck":
            iv["value"] = pre[-1, iv["root"]]
    win = simulate(sysm, L, rng, gkind, noise, rho, x0=pre[-1], ivs=ivs)
    return pre, win


# ----------------------------------------------------------------------------- scoring
class Scorer:
    def __init__(self, sysm, X_tr, X_cal, parents_used, kind, L, gap=10, pred_se=True, stat="both", models=None,
                 var="mahal", robust=False, support=None):
        self.parents, self.kind, self.L, self.pred_se, self.stat, self.var = parents_used, kind, L, pred_se, stat, var
        # support rule (on unless SUPPORT is switched off): drop test steps whose parents leave the training range
        self.support = SUPPORT if support is None else support
        self.lo, self.hi = X_tr.min(axis=0), X_tr.max(axis=0)
        self.last_unmasked = None
        self.models = models if models is not None else fit_models(X_tr, parents_used, kind)
        self.rob = robust_moments(X_tr, parents_used, self.models, kind) if robust else None
        if pred_se:
            starts = range(1, X_cal.shape[0] - L + 1, L + gap)
            self.P_cal = np.stack([window_pvalues_pred(X_cal[s0:s0 + L], parents_used, self.models, kind,
                                                       x_init=X_cal[s0 - 1], stat=stat, var=var, rob=self.rob)
                                    for s0 in starts])
        else:
            E_cal = std_residuals(X_cal, parents_used, self.models, kind)
            self.P_cal = window_pvalues(windows_from_series(E_cal, L, gap))
        # marginal statistics for per-node CP and marginal ranking
        self.mu, self.sd = X_tr.mean(axis=0), X_tr.std(axis=0) + 1e-12
        M_cal = (X_cal - self.mu) / self.sd
        Mw = windows_from_series(M_cal, L, gap).mean(axis=1)
        self.wm_sd = Mw.std(axis=0) + 1e-12

    def window(self, pre, win):
        if self.pred_se:
            p_cond = window_pvalues_pred(win, self.parents, self.models, self.kind, x_init=pre[-1], stat=self.stat,
                                         var=self.var, rob=self.rob)
            self.last_unmasked = p_cond
            if self.support:
                M = support_mask(win, self.parents, self.lo, self.hi)
                if M.any():
                    p_cond = window_pvalues_pred(win, self.parents, self.models, self.kind, x_init=pre[-1],
                                                 stat=self.stat, var=self.var, rob=self.rob, mask=M)
        else:
            E = std_residuals(win, self.parents, self.models, self.kind, x_init=pre[-1])
            p_cond = window_pvalues(E[None])[0]
        m = ((win - self.mu) / self.sd).mean(axis=0) / self.wm_sd
        p_marg = 2 * norm.sf(np.abs(m))
        return p_cond, p_marg


def rank_of(p, r, tiebreak=None):
    order = np.lexsort((-(tiebreak if tiebreak is not None else np.zeros_like(p)), p))
    return int(np.where(order == r)[0][0]) + 1


def bh(p, q):
    d = len(p)
    o = np.argsort(p)
    thr = q * np.arange(1, d + 1) / d
    ok = np.where(p[o] <= thr)[0]
    return set(o[: ok.max() + 1].tolist()) if len(ok) else set()


HIST0 = 20   # official baselines learn the normal pattern on the incident's history minus the simulator's start-up


def evaluate(sysm, scorer, rng, L, gkind, noise, rho, n_lab, n_test, cal_kinds=KINDS, test_kinds=KINDS,
             official=False):
    d = sysm["d"]
    if official:   # authors' code: CIRCA (RHT + DA; tau_max picked by top-1 on the labeled incidents) and BARO
        from official_baselines import CircaRanker, baro_rank
        circa = {t: CircaRanker(sysm["parents"], tau_max=t) for t in (0, 1, 2, 3)}
    # labeled calibration incidents (only for the incident-calibrated variants)
    lab = []
    for _ in range(n_lab):
        ivs = random_incident(sysm, rng, L, kinds=cal_kinds)
        pre, win = run_incident(sysm, rng, L, gkind, noise, rho, ivs)
        pc, pm = scorer.window(pre, win)
        pcu = scorer.last_unmasked if scorer.last_unmasked is not None else pc
        r = ivs[0]["root"]
        lab.append(dict(T=t_minus_set(pc, [r]), rank_c=rank_of(pcu, r), rank_m=rank_of(pm, r)))
        if official:
            for t, ck in circa.items():
                lab[-1]["rank_circa%d" % t] = ck.rank(pre[HIST0:], win).index(r) + 1
            lab[-1]["rank_baro"] = baro_rank(pre[HIST0:], win).index(r) + 1
    T_ref = np.array([x["T"] for x in lab])
    qi = min(n_lab - 1, math.ceil((1 - ALPHA) * (n_lab + 1)) - 1)
    kc = int(np.sort([x["rank_c"] for x in lab])[qi])
    km = int(np.sort([x["rank_m"] for x in lab])[qi])
    keys = ["pernode_marg_bonf", "pernode_marg_bh", "convicted_bh", "rank_marg_conf", "rank_cond_conf", "culprit",
            "culprit_inc"]
    if official:
        tau = max((0, 1, 2, 3), key=lambda t: (np.mean([x["rank_circa%d" % t] == 1 for x in lab]), -t))
        k_circa = int(np.sort([x["rank_circa%d" % tau] for x in lab])[qi])
        k_baro = int(np.sort([x["rank_baro"] for x in lab])[qi])
        keys += ["rank_circa_conf", "rank_baro_conf"]
    res = {k: dict(cov=[], size=[]) for k in keys}
    top1 = dict(marg=[], cond=[], circa=[], baro=[]) if official else dict(marg=[], cond=[])
    t_alarm = []
    by_kind = {}
    for _ in range(n_test):
        ivs = random_incident(sysm, rng, L, kinds=test_kinds)
        r = ivs[0]["root"]
        kind = ivs[0]["kind"]
        pre, win = run_incident(sysm, rng, L, gkind, noise, rho, ivs)
        t0 = time.perf_counter()
        pc, pm = scorer.window(pre, win)
        pcu = scorer.last_unmasked if scorer.last_unmasked is not None else pc   # baselines keep unmasked scores
        p_alibi = alibi_pvalues_singletons(scorer.P_cal, pc)
        C = set(np.where(p_alibi > ALPHA)[0].tolist())
        t_alarm.append(time.perf_counter() - t0)
        T_w = _t_minus_singletons(pc[None, :])[0]
        C_inc = set(np.where(incident_calibrated_pvalues(T_ref, T_w) > ALPHA)[0].tolist())
        sets = dict(
            pernode_marg_bonf=set(np.where(pm <= ALPHA / d)[0].tolist()),
            pernode_marg_bh=bh(pm, ALPHA),
            convicted_bh=bh(pcu, ALPHA),
            rank_marg_conf=set(np.lexsort((np.zeros(d), pm))[:km].tolist()),
            rank_cond_conf=set(np.lexsort((np.zeros(d), pcu))[:kc].tolist()),
            culprit=C, culprit_inc=C_inc)
        if official:
            o_c, o_b = circa[tau].rank(pre[HIST0:], win), baro_rank(pre[HIST0:], win)
            sets.update(rank_circa_conf=set(o_c[:k_circa]), rank_baro_conf=set(o_b[:k_baro]))
            top1["circa"].append(o_c[0] == r)
            top1["baro"].append(o_b[0] == r)
        for k, S in sets.items():
            res[k]["cov"].append(r in S)
            res[k]["size"].append(len(S))
            by_kind.setdefault(k, {}).setdefault(kind, []).append(r in S)
        top1["marg"].append(rank_of(pm, r) == 1)
        top1["cond"].append(rank_of(pcu, r) == 1)
    out = {k: dict(cov=float(np.mean(v["cov"])), size=float(np.mean(v["size"])),
                   singleton=float(np.mean(np.array(v["size"]) == 1)), empty=float(np.mean(np.array(v["size"]) == 0)))
           for k, v in res.items()}
    out["top1"] = {k: float(np.mean(v)) for k, v in top1.items()}
    out["cov_by_kind"] = {k: {kk: float(np.mean(vv)) for kk, vv in v.items()} for k, v in by_kind.items()}
    for k in res:
        out[k]["median_size"] = float(np.median(res[k]["size"]))
    out["k_conf"] = dict(marg=km, cond=kc)
    if official:
        out["k_conf"].update(circa=k_circa, baro=k_baro)
        out["circa_tau"] = tau
    out["ms_per_alarm"] = 1e3 * float(np.median(t_alarm))
    out["n_cal_windows"] = int(scorer.P_cal.shape[0])
    return out


def setup(seed, d, gkind, noise, rho, kind, L, T_tr=3000, T_cal=4000, parents_used=None, pred_se=True,
          stat="both", fast=False):
    rng = np.random.default_rng(seed)
    sysm = make_system(d, rng)
    if fast and gkind == "lin":
        X = simulate_lin_fast(sysm, 200 + T_tr + T_cal, rng, noise, rho)[200:]
    else:
        X = simulate(sysm, 200 + T_tr + T_cal, rng, gkind, noise, rho)[200:]
    X_tr, X_cal = X[:T_tr], X[T_tr:]
    scorer = Scorer(sysm, X_tr, X_cal, parents_used(sysm) if parents_used else sysm["parents"], kind, L,
                    pred_se=pred_se, stat=stat)
    return sysm, scorer, rng


def pick_model_class(X_tr, parents):
    """Agent's offline choice of model class: held-out loss on the last 20% of the training data only."""
    fit, opt = X_tr[: int(0.8 * len(X_tr))], X_tr[int(0.8 * len(X_tr)):]
    loss = {k: sum(heldout_mse(fit, opt, j, parents[j], k) for j in range(len(parents))) for k in ("lin", "flex")}
    return min(loss, key=loss.get)


def pick_statistic(X_tr, parents, kind):
    """Agent's offline choice of window statistic from training residuals only: bounded-influence statistics when
    the residuals are heavy-tailed (mean excess kurtosis above 1)."""
    models = fit_models(X_tr, parents, kind)
    E = std_residuals(X_tr, parents, models, kind)[1:]
    k = float(np.mean(((E - E.mean(0)) ** 4).mean(0) / E.var(0) ** 2 - 3))
    return ("robust" if k > 1 else "gauss"), k


def oracle_models(sysm, gkind="lin"):
    """Known mechanisms (Theorem 3.1): the true coefficients in the features of culprit_core.design, the true
    innovation scale and a zero inverse Gram matrix, so the residuals are the scaled innovations themselves."""
    models = []
    for j in range(sysm["d"]):
        beta = [0.0, sysm["a"][j]]
        for p in sysm["parents"][j]:
            beta += [sysm["W"][j, p]] if gkind == "lin" else [0.0, 2.0 * sysm["W"][j, p], 0.0]  # 2 tanh(x/2)
        models.append((np.array(beta), float(sysm["s"][j]), np.zeros((len(beta), len(beta)))))
    return models


def exp_known(out, n_seeds=10):
    """Known mechanisms on the systems, seeds and incidents of Table 3 (paired with exp_main / exp_tails), for the
    settings whose innovations are independent over time, as Theorem 3.1 requires; the support rule stays on."""
    rows = []
    for name, gk, nz, rho, kind, robust in [("well-specified", "lin", "gauss", 0.0, "lin", False),
                                            ("saturating", "sat", "gauss", 0.0, "flex", False),
                                            ("heavy tails t(3)", "lin", "t3", 0.0, "lin", True)]:
        agg = []
        for seed in range(n_seeds):
            rng = np.random.default_rng(100 + seed)
            sysm = make_system(30, rng)
            X = simulate(sysm, 200 + 3000 + 4000, rng, gk, nz, rho)[200:]
            X_tr, X_cal = X[:3000], X[3000:]
            sc = Scorer(sysm, X_tr, X_cal, sysm["parents"], kind, 10, models=oracle_models(sysm, gk), robust=robust)
            agg.append(evaluate(sysm, sc, np.random.default_rng(5000 + seed), 10, gk, nz, rho, n_lab=200, n_test=200))
        mm = merge_runs(agg)
        rows.append(dict(setting=name, known=mm, n_test=200 * n_seeds))
        print(name, round(mm["culprit"]["cov"], 3), round(mm["culprit"]["size"], 2),
              {k: round(v, 3) for k, v in mm["cov_by_kind"]["culprit"].items()}, flush=True)
        json.dump(rows, open(out, "w"), indent=1)


def exp_tails(out, n_seeds=10):
    """Heavy tails: the agent switches to bounded-influence statistics; Gaussian worlds keep the default."""
    rows = []
    for name, gk, nz, rho in [("heavy tails t(3)", "lin", "t3", 0.0), ("well-specified", "lin", "gauss", 0.0)]:
        agg, picks = [], []
        for seed in range(n_seeds):
            rng = np.random.default_rng(100 + seed)
            sysm = make_system(30, rng)
            X = simulate(sysm, 200 + 3000 + 4000, rng, gk, nz, rho)[200:]
            X_tr, X_cal = X[:3000], X[3000:]
            kind = pick_model_class(X_tr, sysm["parents"])
            st, kurt = pick_statistic(X_tr, sysm["parents"], kind)
            picks.append((kind, st, round(kurt, 2)))
            sc = Scorer(sysm, X_tr, X_cal, sysm["parents"], kind, 10, robust=(st == "robust"))
            agg.append(evaluate(sysm, sc, np.random.default_rng(5000 + seed), 10, gk, nz, rho, n_lab=200, n_test=200,
                                official=OFFICIAL))
        mm = merge_runs(agg)
        rows.append(dict(setting=name, picks=picks, agent=mm))
        print(name, picks, {k: (round(v["cov"], 3), round(v["size"], 2), round(v["singleton"], 3),
                                round(min(mm["cov_by_kind"][k].values()), 3))
                            for k, v in mm.items() if isinstance(v, dict) and "cov" in v}, flush=True)
        json.dump(rows, open(out, "w"), indent=1)


def merge_runs(agg):
    merged = {k: {m: float(np.mean([a[k][m] for a in agg])) for m in agg[0][k]}
              for k in agg[0] if isinstance(agg[0][k], dict) and k not in ("top1", "k_conf", "cov_by_kind")}
    merged["top1"] = {m: float(np.mean([a["top1"][m] for a in agg])) for m in agg[0]["top1"]}
    merged["k_conf"] = {m: float(np.mean([a["k_conf"][m] for a in agg])) for m in agg[0]["k_conf"]}
    if "circa_tau" in agg[0]:
        merged["circa_tau"] = [a["circa_tau"] for a in agg]
    merged["cov_by_kind"] = {meth: {kd: float(np.mean([a["cov_by_kind"][meth][kd] for a in agg
                                                        if kd in a["cov_by_kind"][meth]])) for kd in KINDS}
                             for meth in agg[0]["cov_by_kind"]}
    merged["ms_per_alarm"] = float(np.mean([a["ms_per_alarm"] for a in agg]))
    merged["n_cal_windows"] = agg[0]["n_cal_windows"]
    return merged


def exp_main(out, n_seeds=10):
    """Every method uses the model class the agent picks on training data; 'forced linear' keeps the linear class."""
    rows = []
    settings = [("well-specified", "lin", "gauss", 0.0), ("saturating", "sat", "gauss", 0.0),
                ("heavy tails t(3)", "lin", "t3", 0.0), ("autocorrelated noise", "lin", "gauss", 0.5)]
    for name, gk, nz, rho in settings:
        agg_pick, agg_lin, picks = [], [], []
        for seed in range(n_seeds):
            rng = np.random.default_rng(100 + seed)
            sysm = make_system(30, rng)
            X = simulate(sysm, 200 + 3000 + 4000, rng, gk, nz, rho)[200:]
            X_tr, X_cal = X[:3000], X[3000:]
            pick = pick_model_class(X_tr, sysm["parents"])
            picks.append(pick)
            res_lin = evaluate(sysm, Scorer(sysm, X_tr, X_cal, sysm["parents"], "lin", 10),
                               np.random.default_rng(5000 + seed), 10, gk, nz, rho, n_lab=200, n_test=200,
                               official=OFFICIAL)
            res_pick = res_lin if pick == "lin" else evaluate(
                sysm, Scorer(sysm, X_tr, X_cal, sysm["parents"], pick, 10), np.random.default_rng(5000 + seed), 10,
                gk, nz, rho, n_lab=200, n_test=200, official=OFFICIAL)
            agg_lin.append(res_lin)
            agg_pick.append(res_pick)
        row = dict(setting=name, picks=picks, agent=merge_runs(agg_pick), forced_linear=merge_runs(agg_lin),
                   n_test=200 * n_seeds)
        rows.append(row)
        for tag in ("agent", "forced_linear"):
            mm = row[tag]
            print(name, tag, picks if tag == "agent" else "",
                  {k: (round(v["cov"], 3), round(v["size"], 2), round(min(mm["cov_by_kind"][k].values()), 3))
                   for k, v in mm.items() if isinstance(v, dict) and "cov" in v}, flush=True)
        json.dump(rows, open(out, "w"), indent=1)


def exp_lcurve(out):
    rows = []
    for name, gk, kind in [("well-specified", "lin", "lin"), ("saturating, linear model", "sat", "lin")]:
        for L in [5, 10, 20, 40]:
            agg = []
            for seed in range(5):
                sysm, scorer, rng = setup(200 + seed, 30, gk, "gauss", 0.0, kind, L)
                agg.append(evaluate(sysm, scorer, rng, L, gk, "gauss", 0.0, n_lab=100, n_test=200))
            row = dict(setting=name, L=L, cov=float(np.mean([a["culprit"]["cov"] for a in agg])),
                       size=float(np.mean([a["culprit"]["size"] for a in agg])),
                       cov_inc=float(np.mean([a["culprit_inc"]["cov"] for a in agg])),
                       size_inc=float(np.mean([a["culprit_inc"]["size"] for a in agg])),
                       pernode_size=float(np.mean([a["pernode_marg_bonf"]["size"] for a in agg])))
            rows.append(row)
            print(row, flush=True)
    json.dump(rows, open(out, "w"), indent=1)


# ----------------------------------------------------------------------------- rate check (Theorem 3.2)
def theory_bound(d, L, mu, alpha=ALPHA):
    c = math.sqrt(2 * math.log(2 * (d - 1) / alpha))
    x = max(0.0, math.sqrt(L) * abs(mu) - c)
    # v5 form, stored in the "bound" field of results/synth_rate*.json; the v6 paper (Theorem 3.4, exact
    # calibration) bounds E|C| by 1 - alpha + (d - 1) exp(-x^2 / 2), which make_tables/main.tex plot
    return 1 + (d - 1) * math.exp(-0.5 * x * x)


def roots_with_children(sysm):
    return [j for j in range(sysm["d"]) if descendants(sysm["parents"], j)]


def exp_rate(out):
    """Shift-only incidents of fixed size mu (in innovation s.d.), mean statistic only, as in Theorem 3.4 (run with
    CULPRIT_SUPPORT=0 for Figure 2; with the rule on, sizes show its efficiency cost)."""
    d, rows = 30, []
    for mu in [0.5, 1.0, 2.0]:
        for L in [5, 10, 20, 40, 80, 160]:
            if L * mu * mu > 330:
                continue
            cov, size, sing = [], [], []
            for seed in range(5):
                sysm, scorer, rng = setup(300 + seed, d, "lin", "gauss", 0.0, "lin", L, T_cal=200 * (L + 10) + 20,
                                          stat="mean", fast=True)
                cand = roots_with_children(sysm)
                for _ in range(120):
                    r = int(rng.choice(cand))
                    ivs = [dict(root=r, kind="shift", size=float(mu * rng.choice([-1, 1])), start=0)]
                    pre, win = run_incident(sysm, rng, L, "lin", "gauss", 0.0, ivs)
                    pc, _ = scorer.window(pre, win)
                    C = np.where(alibi_pvalues_singletons(scorer.P_cal, pc) > ALPHA)[0]
                    cov.append(r in C)
                    size.append(len(C))
                    sing.append(len(C) == 1)
            row = dict(mu=mu, L=L, evidence=L * mu * mu, cov=float(np.mean(cov)), size=float(np.mean(size)),
                       singleton=float(np.mean(sing)), bound=theory_bound(d, L, mu), n=len(cov))
            rows.append(row)
            print(row, flush=True)
    json.dump(rows, open(out, "w"), indent=1)


# ----------------------------------------------------------------------------- multi-root incidents
def exp_multiroot(out):
    d, L = 30, 10
    allp = np.array(pairs(d))
    stats = {1: [], 2: []}
    for seed in range(5):
        sysm, scorer, rng = setup(400 + seed, d, "lin", "gauss", 0.0, "lin", L)
        P_cal = scorer.P_cal
        t_empty = P_cal.min(axis=1)
        for n_roots in (1, 2):
            for _ in range(200):
                ivs = random_incident(sysm, rng, L, n_roots=n_roots)
                pre, win = run_incident(sysm, rng, L, "lin", "gauss", 0.0, ivs)
                pc, _ = scorer.window(pre, win)
                A = tuple(sorted(iv["root"] for iv in ivs))
                p0 = (1 + (t_empty <= pc.min()).sum()) / (len(t_empty) + 1)
                C = np.where(alibi_pvalues_singletons(P_cal, pc) > ALPHA)[0]
                M = must_include(pc, P_cal, ALPHA)
                if len(M) > 2:
                    cand = np.zeros((0, 2), int)
                elif len(M) == 2:
                    cand = np.array([sorted(M.tolist())])
                elif len(M) == 1:
                    cand = np.array([sorted((int(M[0]), j)) for j in range(d) if j != M[0]])
                else:
                    cand = allp
                p2 = alibi_pvalues_pairs(P_cal, pc, cand)
                S2 = {tuple(x) for x, pv in zip(cand.tolist(), p2) if pv > ALPHA}
                # pruning is exact: no pair outside the candidates is ever accepted
                p2_all = alibi_pvalues_pairs(P_cal, pc, allp)
                assert S2 == {tuple(x) for x, pv in zip(allp.tolist(), p2_all) if pv > ALPHA}
                assert set(C.tolist()) <= set(M.tolist()) or len(M) == 0
                khat = 0 if p0 > ALPHA else (1 if len(C) else (2 if S2 else 3))
                covered = (A[0] in C) if n_roots == 1 else (A in S2)
                stats[n_roots].append(dict(cov=covered, khat=khat, C_size=len(C), C_empty=len(C) == 0,
                                           C_hit=len(set(C.tolist()) & set(A)) > 0, n_pairs=len(S2),
                                           union=len(set(itertools.chain.from_iterable(S2))), M=len(M),
                                           n_scored=1 + d + len(cand)))
    res = {}
    for k, v in stats.items():
        res[k] = dict(n=len(v), cov=float(np.mean([x["cov"] for x in v])),
                      khat_eq=float(np.mean([x["khat"] == k for x in v])),
                      khat_le=float(np.mean([x["khat"] <= k for x in v])),
                      C_empty=float(np.mean([x["C_empty"] for x in v])),
                      C_hit=float(np.mean([x["C_hit"] for x in v])),
                      C_size=float(np.mean([x["C_size"] for x in v])),
                      n_pairs=float(np.mean([x["n_pairs"] for x in v])),
                      n_pairs_med=float(np.median([x["n_pairs"] for x in v])),
                      union=float(np.mean([x["union"] for x in v])),
                      union_med=float(np.median([x["union"] for x in v])),
                      M=float(np.mean([x["M"] for x in v])),
                      n_scored=float(np.mean([x["n_scored"] for x in v])), n_all=1 + d + len(allp))
        print(k, res[k], flush=True)
    json.dump(res, open(out, "w"), indent=1)


# ----------------------------------------------------------------------------- graph errors and the agent
def perturb_graph(parents, rng, frac_missing=0.0, frac_spurious=0.0):
    d = len(parents)
    edges = [(p, j) for j in range(d) for p in parents[j]]
    new = [list(ps) for ps in parents]
    removed, added = [], []
    k = int(round(frac_missing * len(edges)))
    for i in (rng.choice(len(edges), size=k, replace=False) if k else []):
        p, j = edges[i]
        new[j].remove(p)
        removed.append((p, j))
    k = int(round(frac_spurious * len(edges)))
    while len(added) < k:
        j = int(rng.integers(1, d))
        q = int(rng.integers(0, j))
        if q not in parents[j] and q not in new[j]:
            new[j].append(q)
            added.append((q, j))
    return [sorted(x) for x in new], removed, added


def heldout_mse(X_tr, X_opt, j, par_j, kind="lin"):
    pars = {j: list(par_j)}
    A = design(X_tr[1:], lagged(X_tr)[1:], j, pars, kind)
    beta = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ X_tr[1:, j])
    B = design(X_opt[1:], lagged(X_opt)[1:], j, pars, kind)
    return float(np.mean((X_opt[1:, j] - B @ beta) ** 2))


def agent_repair(X_tr, X_opt, parents_cur, proposals, rng, kind="lin", add_gain=0.01, del_loss=0.002):
    """Scripted stand-in for the LLM agent: it proposes edge additions and deletions (as from documentation) and
    keeps an edit only if it helps on held-out normal data D_opt. It never sees calibration or incident data."""
    new = [list(ps) for ps in parents_cur]
    accepted = []
    for op, (p, j) in [proposals[i] for i in rng.permutation(len(proposals))]:
        base = heldout_mse(X_tr, X_opt, j, new[j], kind)
        if op == "add" and p not in new[j]:
            alt = heldout_mse(X_tr, X_opt, j, new[j] + [p], kind)
            if alt < (1 - add_gain) * base:
                new[j] = sorted(new[j] + [p])
                accepted.append((op, p, j))
        elif op == "del" and p in new[j]:
            alt = heldout_mse(X_tr, X_opt, j, [q for q in new[j] if q != p], kind)
            if alt < (1 + del_loss) * base:
                new[j] = [q for q in new[j] if q != p]
                accepted.append((op, p, j))
    return new, accepted


def a2_holds(true_parents, used_parents, roots):
    """(A2) for a linear-Gaussian system: every component the incident moves (other than the footprint) has its
    full parent set; otherwise omitted-variable bias turns the moved regressors into spurious residual shifts."""
    moved = set(roots)
    for r in roots:
        moved |= descendants(true_parents, r)
    for j in range(len(true_parents)):
        if j in roots or j not in moved:
            continue
        if any(p not in used_parents[j] for p in true_parents[j]):
            return False
    return True


def agent_screen(X_tr, X_opt, parents_cur, kind="lin", add_gain=0.01):
    """Data-driven repair: for each component, greedily add the earlier component (in the documented process order)
    that most lowers held-out loss on D_opt, while the gain exceeds 1%."""
    new = [list(ps) for ps in parents_cur]
    accepted = []
    for j in range(1, len(new)):
        while True:
            base = heldout_mse(X_tr, X_opt, j, new[j], kind)
            alts = [(heldout_mse(X_tr, X_opt, j, new[j] + [q], kind), q) for q in range(j) if q not in new[j]]
            if not alts:
                break
            best, q = min(alts)
            if best >= (1 - add_gain) * base:
                break
            new[j] = sorted(new[j] + [q])
            accepted.append(("add", q, j))
    return new, accepted


def exp_graph(out, n_seeds=10):
    d, L = 30, 10
    variants = ["true", "missing 20%", "spurious 20%", "missing + doc agent", "missing + screening agent",
                "hedge {doc, screening}"]
    acc = {v: dict(cov=[], size=[], a2=[], empty=[]) for v in variants}
    help_hurt = {}
    edits = []
    for seed in range(n_seeds):
        rng = np.random.default_rng(700 + seed)
        sysm = make_system(d, rng)
        X = simulate_lin_fast(sysm, 200 + 3000 + 1000 + 4000, rng)[200:]
        X_tr, X_opt, X_cal = X[:3000], X[3000:4000], X[4000:]
        P_true = sysm["parents"]
        G_miss, removed, _ = perturb_graph(P_true, rng, frac_missing=0.2)
        G_spur, _, _ = perturb_graph(P_true, rng, frac_spurious=0.2)
        # agent proposals: 80% of the missing edges, as many decoy edges, and deletions of 10% of present edges
        prop = [("add", e) for e in [removed[i] for i in rng.choice(len(removed), int(0.8 * len(removed)), False)]]
        n_dec = len(prop)
        while n_dec > 0:
            j = int(rng.integers(1, d))
            q = int(rng.integers(0, j))
            if q not in P_true[j]:
                prop.append(("add", (q, j)))
                n_dec -= 1
        present = [(p, j) for j in range(d) for p in G_miss[j]]
        prop += [("del", present[i]) for i in rng.choice(len(present), int(0.1 * len(present)), False)]
        G_agent, accepted = agent_repair(X_tr, X_opt, G_miss, prop, rng)
        G_screen, acc_s = agent_screen(X_tr, X_opt, G_miss)
        n_true_add = sum(1 for op, p, j in accepted if op == "add" and p in P_true[j])
        edits.append(dict(proposed=len(prop), accepted=len(accepted), true_adds=n_true_add,
                          decoy_adds=sum(1 for op, p, j in accepted if op == "add" and p not in P_true[j]),
                          deletions=sum(1 for op, p, j in accepted if op == "del"),
                          missing_after=sum(1 for j in range(d) for p in P_true[j] if p not in G_agent[j]),
                          missing_before=len(removed),
                          screen_true_adds=sum(1 for op, p, j in acc_s if p in P_true[j]),
                          screen_spurious_adds=sum(1 for op, p, j in acc_s if p not in P_true[j]),
                          screen_missing_after=sum(1 for j in range(d) for p in P_true[j] if p not in G_screen[j])))
        graphs = {"true": P_true, "missing 20%": G_miss, "spurious 20%": G_spur, "missing + doc agent": G_agent,
                  "missing + screening agent": G_screen}
        scorers = {k: Scorer(sysm, X_tr, X_cal, g, "lin", L) for k, g in graphs.items()}
        for _ in range(200):
            ivs = random_incident(sysm, rng, L)
            pre, win = run_incident(sysm, rng, L, "lin", "gauss", 0.0, ivs)
            r = ivs[0]["root"]
            sets = {}
            for k, sc in scorers.items():
                pc, _ = sc.window(pre, win)
                sets[k] = set(np.where(alibi_pvalues_singletons(sc.P_cal, pc) > ALPHA)[0].tolist())
                acc[k]["a2"].append(a2_holds(P_true, graphs[k], [r]))
            sets["hedge {doc, screening}"] = sets["missing + doc agent"] | sets["missing + screening agent"]
            acc["hedge {doc, screening}"]["a2"].append(acc["missing + doc agent"]["a2"][-1]
                                                       or acc["missing + screening agent"]["a2"][-1])
            for k, S in sets.items():
                acc[k]["cov"].append(r in S)
                acc[k]["size"].append(len(S))
                acc[k]["empty"].append(len(S) == 0)
            for ag in ("missing + doc agent", "missing + screening agent"):
                cm, ca = r in sets["missing 20%"], r in sets[ag]
                hh = help_hurt.setdefault(ag, dict(help=[], hurt=[], smaller=[], larger=[]))
                hh["help"].append(ca and not cm)
                hh["hurt"].append(cm and not ca)
                hh["smaller"].append(cm and ca and len(sets[ag]) < len(sets["missing 20%"]))
                hh["larger"].append(cm and ca and len(sets[ag]) > len(sets["missing 20%"]))
    res = dict(variants={k: dict(cov=float(np.mean(v["cov"])), size=float(np.mean(v["size"])),
                                 empty=float(np.mean(v["empty"])),
                                 median=float(np.median(v["size"])), delta=1 - float(np.mean(v["a2"])))
                         for k, v in acc.items()},
               help_hurt={ag: {k: float(np.mean(v)) for k, v in hh.items()} for ag, hh in help_hurt.items()},
               edits=edits)
    # coverage restricted to incidents where (A2) holds / fails, for the missing-edge graph
    a2 = np.array(acc["missing 20%"]["a2"])
    cv = np.array(acc["missing 20%"]["cov"])
    res["missing_cov_by_a2"] = dict(holds=float(cv[a2].mean()), fails=float(cv[~a2].mean()) if (~a2).any() else None)
    print(json.dumps(res, indent=1), flush=True)
    json.dump(res, open(out, "w"), indent=1)


def exp_modelclass(out):
    """The agent's offline choice of model class (linear vs flexible) by held-out loss on training data only."""
    rows = []
    for name, gk, nz, rho in [("well-specified", "lin", "gauss", 0.0), ("saturating", "sat", "gauss", 0.0),
                              ("heavy tails t(3)", "lin", "t3", 0.0), ("autocorrelated noise", "lin", "gauss", 0.5)]:
        picks = []
        for seed in range(5):
            rng = np.random.default_rng(100 + seed)
            sysm = make_system(30, rng)
            X = simulate(sysm, 200 + 3000 + 4000, rng, gk, nz, rho)[200:]
            X_tr = X[:3000]
            fit, opt = X_tr[:2400], X_tr[2400:]
            loss = {k: sum(heldout_mse(fit, opt, j, sysm["parents"][j], k) for j in range(30)) for k in ("lin", "flex")}
            picks.append(min(loss, key=loss.get))
        rows.append(dict(setting=name, picks=picks))
        print(name, picks, flush=True)
    json.dump(rows, open(out, "w"), indent=1)


# ----------------------------------------------------------------------------- runtime
def exp_runtime(out):
    rows = []
    L = 10
    for d in [30, 100, 300]:
        rng = np.random.default_rng(500 + d)
        sysm = make_system(d, rng)
        X = simulate_lin_fast(sysm, 200 + 3000 + 200 * (L + 10) + 20, rng)[200:]
        X_tr, X_cal = X[:3000], X[3000:]
        t0 = time.perf_counter()
        models = fit_models(X_tr, sysm["parents"], "lin")
        t_fit = time.perf_counter() - t0
        t0 = time.perf_counter()
        sc = Scorer(sysm, X_tr, X_cal, sysm["parents"], "lin", L, models=models)
        t_cal = time.perf_counter() - t0
        allp = np.array(pairs(d))
        tm = dict(score=[], single=[], pair_pruned=[], pair_all=[], n_pruned=[])
        for _ in range(20):
            ivs = random_incident(sysm, rng, L)
            pre, win = run_incident(sysm, rng, L, "lin", "gauss", 0.0, ivs)
            t0 = time.perf_counter()
            pc, _ = sc.window(pre, win)
            tm["score"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            alibi_pvalues_singletons(sc.P_cal, pc)
            tm["single"].append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            M = must_include(pc, sc.P_cal, ALPHA)
            if len(M) >= 2:
                cand = np.array([sorted(M[:2].tolist())]) if len(M) == 2 else np.zeros((0, 2), int)
            elif len(M) == 1:
                cand = np.array([sorted((int(M[0]), j)) for j in range(d) if j != M[0]])
            else:
                cand = allp
            alibi_pvalues_pairs(sc.P_cal, pc, cand)
            tm["pair_pruned"].append(time.perf_counter() - t0)
            tm["n_pruned"].append(len(cand))
            t0 = time.perf_counter()
            alibi_pvalues_pairs(sc.P_cal, pc, allp)
            tm["pair_all"].append(time.perf_counter() - t0)
        row = dict(d=d, n_cal=int(sc.P_cal.shape[0]), fit_s=t_fit, calib_s=t_cal,
                   **{k + "_ms": 1e3 * float(np.median(v)) for k, v in tm.items() if k != "n_pruned"},
                   pairs_scored_pruned=float(np.mean(tm["n_pruned"])), pairs_all=len(allp))
        rows.append(row)
        print(row, flush=True)
    json.dump(rows, open(out, "w"), indent=1)


# ----------------------------------------------------------------------------- online betting
def exp_online(out, H=60, b=5, lam=0.5, kappa=0.5):
    d, L = 30, 10
    rows = []
    for name, nz, rho in [("Gaussian", "gauss", 0.0), ("t(3)", "t3", 0.0), ("AR(0.5)", "gauss", 0.5)]:
        res = {m: dict(miss=[], size20=[], sizeH=[]) for m in ("gauss_bets", "block_bets")}
        for seed in range(5):
            rng = np.random.default_rng(600 + seed)
            sysm = make_system(d, rng)
            X = simulate_lin_fast(sysm, 200 + 3000 + 8000, rng, nz, rho)[200:]
            X_tr, X_cal = X[:3000], X[3000:]
            models = fit_models(X_tr, sysm["parents"], "lin")
            U_cal = step_residuals_pred(X_cal, sysm["parents"], models, "lin")
            starts = range(1, len(U_cal) - b, b + 10)
            B_cal = np.stack([(U_cal[s0:s0 + b] ** 2).sum(axis=0) for s0 in starts])
            for _ in range(100):
                ivs = random_incident(sysm, rng, L)
                pre, win = run_incident(sysm, rng, L + H, "lin", nz, rho, ivs)
                U = step_residuals_pred(win, sysm["parents"], models, "lin", x_init=pre[-1])
                ev = (U[:L] ** 2 - 1).sum(axis=0)          # evidence from the alarm window picks the first bets
                Um = U[L:]
                r = ivs[0]["root"]
                # Gaussian bets, one per step
                logw = np.zeros(d)
                dead = np.zeros(d, bool)
                ev_g = ev.copy()
                for t in range(H):
                    o = np.argsort(-ev_g)
                    j = np.where(np.arange(d) == o[0], o[1], o[0])   # best component outside each hypothesis
                    logw += np.log1p(lam * (Um[t, j] ** 2 - 1))
                    dead |= logw >= math.log(1 / ALPHA)
                    ev_g += Um[t] ** 2 - 1
                    if t == 19:
                        res["gauss_bets"]["size20"].append(int((~dead).sum()))
                res["gauss_bets"]["miss"].append(bool(dead[r]))
                res["gauss_bets"]["sizeH"].append(int((~dead).sum()))
                # block-rank bets: smoothed conformal p-values of block sums of u^2, reference set grows
                logw = np.zeros(d)
                dead = np.zeros(d, bool)
                ev_b = ev.copy()
                ref = [list(B_cal[:, k]) for k in range(d)]
                for k in range(H // b):
                    Bk = (Um[k * b:(k + 1) * b] ** 2).sum(axis=0)
                    pv = np.empty(d)
                    for c in range(d):
                        rc = np.asarray(ref[c])
                        pv[c] = ((rc > Bk[c]).sum() + rng.uniform() * ((rc == Bk[c]).sum() + 1)) / (len(rc) + 1)
                        ref[c].append(Bk[c])
                    o = np.argsort(-ev_b)
                    j = np.where(np.arange(d) == o[0], o[1], o[0])
                    logw += np.log((1 - lam) + lam * kappa * pv[j] ** (kappa - 1))
                    dead |= logw >= math.log(1 / ALPHA)
                    ev_b += ((Um[k * b:(k + 1) * b] ** 2) - 1).sum(axis=0)
                    if (k + 1) * b == 20:
                        res["block_bets"]["size20"].append(int((~dead).sum()))
                res["block_bets"]["miss"].append(bool(dead[r]))
                res["block_bets"]["sizeH"].append(int((~dead).sum()))
        row = dict(noise=name, **{m: {k: float(np.mean(v)) for k, v in st.items()} for m, st in res.items()},
                   n=len(res["gauss_bets"]["miss"]))
        rows.append(row)
        print(row, flush=True)
    json.dump(rows, open(out, "w"), indent=1)


# ----------------------------------------------------------------------------- alarm selection
def exp_alarm(out):
    """A per-step detector fires when some |marginal z| exceeds its normal 99.9% quantile. We localize on the
    window after the alarm (default) or on the window ending at the alarm, which reuses the detector's samples."""
    d, L, rows = 30, 10, []
    res = dict(post=dict(cov=[], size=[], kind=[], empty=[]), ending=dict(cov=[], size=[], kind=[], empty=[]))
    delays, tried, missed = [], [], []   # incident kinds generated and undetected (not localized)
    for seed in range(20):
        sysm, scorer, rng = setup(800 + seed, d, "lin", "gauss", 0.0, "lin", L)
        Xn = simulate_lin_fast(sysm, 20000, rng)
        Z = (Xn - scorer.mu) / scorer.sd
        c = float(np.quantile(np.abs(Z).max(axis=1), 0.999))
        n_fired = 0
        while n_fired < 50:
            ivs = random_incident(sysm, rng, L)
            tried.append(ivs[0]["kind"])
            pre = simulate(sysm, 100, rng)
            for iv in ivs:
                iv["start"] = 0
                if iv["kind"] == "stuck":
                    iv["value"] = pre[-1, iv["root"]]
            inc = simulate(sysm, 40 + L, rng, x0=pre[-1], ivs=ivs)
            full = np.vstack([pre, inc])
            zf = np.abs((full - scorer.mu) / scorer.sd).max(axis=1)
            hits = np.where(zf[100:100 + 40] > c)[0]
            if len(hits) == 0:
                missed.append(ivs[0]["kind"])
                continue
            ta = 100 + int(hits[0])
            delays.append(int(hits[0]))
            n_fired += 1
            r = ivs[0]["root"]
            for key, (a, bnd) in dict(post=(ta + 1, ta + 1 + L), ending=(ta - L + 1, ta + 1)).items():
                pc, _ = scorer.window(full[:a], full[a:bnd])
                C = np.where(alibi_pvalues_singletons(scorer.P_cal, pc) > ALPHA)[0]
                res[key]["cov"].append(r in C)
                res[key]["size"].append(len(C))
                res[key]["empty"].append(len(C) == 0)
                res[key]["kind"].append(ivs[0]["kind"])
    out_ = {k: dict(cov=float(np.mean(v["cov"])), size=float(np.mean(v["size"])), n=len(v["cov"]),
                    empty=float(np.mean(v["empty"])),
                    by_kind={kd: float(np.mean([c for c, kk in zip(v["cov"], v["kind"]) if kk == kd]))
                             for kd in KINDS if kd in v["kind"]})
            for k, v in res.items()}
    out_["median_delay"] = float(np.median(delays))
    out_["n_tried_by_kind"] = {kd: tried.count(kd) for kd in KINDS}
    out_["n_missed_by_kind"] = {kd: missed.count(kd) for kd in KINDS}
    out_["n_detected_by_kind"] = {kd: res["post"]["kind"].count(kd) for kd in KINDS}
    print(out_, flush=True)
    json.dump(out_, open(out, "w"), indent=1)


if __name__ == "__main__":
    exp, out = sys.argv[1], sys.argv[2]
    {"main": exp_main, "lcurve": exp_lcurve, "rate": exp_rate, "multiroot": exp_multiroot, "graph": exp_graph,
     "modelclass": exp_modelclass, "runtime": exp_runtime, "online": exp_online, "alarm": exp_alarm,
     "tails": exp_tails, "known": exp_known}[exp](out)
