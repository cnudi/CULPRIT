"""E4b (v17): scale, graph shape, mechanisms and noise.

Settings (fitted models, support rule on, alpha = 0.1, L = 10, n = 200 calibration windows, 3000 training steps):
  scale     d in {30, 100, 300, 1000}, random lagged DAG (synth.make_system), linear-Gaussian
  graph     d = 100, scale-free DAG: parents drawn with probability proportional to (children + 1), hubs emerge
  nonlin    d = 100, saturating mechanisms 2 tanh(x/2); model class chosen on normal data (synth.pick_model_class)
  t3        d = 100, t(3) innovations; statistic chosen on normal data (synth.pick_statistic)
  hetero    d = 100, heteroscedastic innovations: scale s_j (1 + 0.5 tanh(x_p)) for j's first parent p; models fit
            homoscedastic (misspecified scale)
Reported: coverage overall and by type, mean size, empty share, singleton share, normal windows flagged, and
seconds per alarm for stage 1 and for the singleton alibi p-values.

Usage: python3 -I scaling.py CODE_DIR OUT.json [seeds] [n_test]
"""
import json
import math
import sys
import time

import numpy as np

CODE, OUT = sys.argv[1], sys.argv[2]
SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
N_TEST = int(sys.argv[4]) if len(sys.argv) > 4 else 200
sys.path.insert(0, CODE)
import synth                                                    # noqa: E402
from culprit_core import alibi_pvalues_singletons              # noqa: E402

ALPHA, L, GAP, N_TR, N_CAL = 0.1, 10, 10, 3000, 200


def make_sf(d, rng, max_par=2):
    """Scale-free lagged DAG: node j picks 1-2 parents among 0..j-1 with probability proportional to children + 1."""
    parents = [[] for _ in range(d)]
    W = np.zeros((d, d))
    kids = np.zeros(d)
    for j in range(1, d):
        k = int(rng.integers(1, min(max_par, j) + 1))
        w = kids[:j] + 1.0
        ps = sorted(rng.choice(j, size=k, replace=False, p=w / w.sum()).tolist())
        parents[j] = ps
        for p in ps:
            W[j, p] = rng.uniform(0.6, 1.0) * rng.choice([-1, 1])
            kids[p] += 1
    return dict(parents=parents, W=W, a=rng.uniform(0.2, 0.6, size=d), s=rng.uniform(0.5, 1.0, size=d), d=d)


def simulate(sysm, T, rng, gkind, noise, x0=None, ivs=()):
    """synth.simulate plus heteroscedastic innovations ('hetero')."""
    d, P, W, a, s = sysm["d"], sysm["parents"], sysm["W"], sysm["a"], sysm["s"]
    X = np.zeros((T, d))
    prev = np.zeros(d) if x0 is None else x0.copy()
    g = (lambda v: v) if gkind == "lin" else (lambda v: 2.0 * math.tanh(v / 2.0))
    byroot = {iv["root"]: iv for iv in ivs}
    for t in range(T):
        e = rng.standard_t(3, size=d) / math.sqrt(3.0) if noise == "t3" else rng.standard_normal(d)
        x = np.zeros(d)
        for j in range(d):
            sj = s[j]
            if noise == "hetero" and P[j]:
                sj = s[j] * (1.0 + 0.5 * math.tanh(x[P[j][0]]))
            add, stuck = 0.0, None
            iv = byroot.get(j)
            if iv is not None and t >= iv["start"]:
                k = t - iv["start"]
                if iv["kind"] == "var":
                    sj = sj * iv["size"]
                elif iv["kind"] == "shift":
                    add = iv["size"] * s[j]
                elif iv["kind"] == "drift":
                    add = iv["size"] * s[j] * min(1.0, (k + 1) / iv["ramp"])
                elif iv["kind"] == "stuck":
                    stuck = iv["value"]
            v = a[j] * prev[j] + sum(W[j, p] * g(x[p]) for p in P[j]) + sj * e[j] + add
            x[j] = v if stuck is None else stuck
        X[t] = x
        prev = x
    return X


def run_setting(name, d, graph, gkind, noise, seeds, n_test):
    cov, size, kinds, empty, single, flag, t1, t2, chosen = [], [], [], [], [], [], [], [], []
    for seed in range(seeds):
        rng = np.random.default_rng(2100 + 17 * d + seed)
        sysm = synth.make_system(d, rng) if graph == "er" else make_sf(d, rng)
        T_cal = N_CAL * (L + GAP) + L + 1
        T_chk = 100 * (L + GAP) + L + 1
        if gkind == "lin" and noise == "gauss":
            X = synth.simulate_lin_fast(sysm, 200 + N_TR + T_cal + T_chk, rng)[200:]
        else:
            X = simulate(sysm, 200 + N_TR + T_cal + T_chk, rng, gkind, noise)[200:]
        X_tr, X_cal, X_chk = X[:N_TR], X[N_TR:N_TR + T_cal], X[N_TR + T_cal:]
        kind = synth.pick_model_class(X_tr, sysm["parents"]) if gkind != "lin" else "lin"
        stat, _ = synth.pick_statistic(X_tr, sysm["parents"], kind) if noise == "t3" else ("gauss", 0.0)
        chosen.append((kind, stat))
        sc = synth.Scorer(sysm, X_tr, X_cal, sysm["parents"], kind, L, gap=GAP, robust=(stat == "robust"),
                          support=True)
        has_child = [j for j in range(d) if any(j in sysm["parents"][c] for c in range(d))]
        # normal check windows: flagged if p_{-empty} <= alpha
        T_emp = sc.P_cal.min(axis=1)
        for s0 in range(1, X_chk.shape[0] - L, L + GAP):
            pc, _ = sc.window(X_chk[s0 - 1:s0], X_chk[s0:s0 + L])
            flag.append((1 + (T_emp <= pc.min()).sum()) / (len(T_emp) + 1) <= ALPHA)
        trng = np.random.default_rng(7000 + 17 * d + seed)
        for _ in range(n_test):
            ivs = synth.random_incident(sysm, trng, L, roots=[int(trng.choice(has_child))])
            pre = simulate(sysm, 100, trng, gkind, noise)
            for iv in ivs:
                iv["start"] = 0
                if iv["kind"] == "stuck":
                    iv["value"] = pre[-1, iv["root"]]
            win = simulate(sysm, L, trng, gkind, noise, x0=pre[-1], ivs=ivs)
            ta = time.perf_counter()
            pc, _ = sc.window(pre, win)
            tb = time.perf_counter()
            p = alibi_pvalues_singletons(sc.P_cal, pc)
            tc = time.perf_counter()
            C = np.where(p > ALPHA)[0]
            cov.append(ivs[0]["root"] in C)
            size.append(len(C))
            empty.append(len(C) == 0)
            single.append(len(C) == 1)
            kinds.append(ivs[0]["kind"])
            t1.append(tb - ta)
            t2.append(tc - tb)
    cov, size, kinds = np.array(cov, float), np.array(size, float), np.array(kinds)
    ne = size[size > 0]
    return dict(name=name, d=d, graph=graph, mech=gkind, noise=noise, n=int(len(cov)), cov=float(cov.mean()),
                se=float(cov.std() / math.sqrt(len(cov))),
                cov_by_kind={k: float(cov[kinds == k].mean()) for k in sorted(set(kinds))},
                min_kind=float(min(cov[kinds == k].mean() for k in set(kinds))),
                size=float(size.mean()), size_nonempty=float(ne.mean()) if len(ne) else None,
                empty=float(np.mean(empty)), singleton=float(np.mean(single)), normal_flagged=float(np.mean(flag)),
                stage1_ms=1e3 * float(np.median(t1)), alibi_ms=1e3 * float(np.median(t2)), chosen=chosen)


SETTINGS = [("scale", 30, "er", "lin", "gauss"), ("scale", 100, "er", "lin", "gauss"),
            ("scale", 300, "er", "lin", "gauss"), ("graph", 100, "sf", "lin", "gauss"),
            ("nonlin", 100, "er", "sat", "gauss"), ("t3", 100, "er", "lin", "t3"),
            ("hetero", 100, "er", "lin", "hetero"), ("scale", 1000, "er", "lin", "gauss")]
res = dict(alpha=ALPHA, L=L, n_tr=N_TR, n_cal=N_CAL, rows=[])
t0 = time.time()
for name, d, graph, gkind, noise in SETTINGS:
    nt = N_TEST if d < 1000 else max(50, N_TEST // 2)
    row = run_setting(name, d, graph, gkind, noise, SEEDS, nt)
    res["rows"].append(row)
    print(name, d, graph, gkind, noise, "cov %.3f (min type %.3f) size %.2f empty %.3f single %.3f flag %.3f "
          "stage1 %.1fms alibi %.2fms %.0fs" % (row["cov"], row["min_kind"], row["size"], row["empty"], row["singleton"],
                                              row["normal_flagged"], row["stage1_ms"], row["alibi_ms"],
                                              time.time() - t0), flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
