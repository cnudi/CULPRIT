"""v20: size-matched and per-type comparisons (stored results only, read-only).

Real data (HAI, SWaT, WADI, RE1-OB; single-unit incidents; 10, 30 and 60 s windows):
  * CULPRIT's coverage and mean size (empty sets count 0);
  * each label-free ranking (graph ranking, CIRCA and BARO as in the paper's Table 3) cut at CULPRIT's own size on each
    incident (its top |C_i| units; an empty C cuts nothing), and a random set of that size (coverage |C_i| / U in
    expectation);
  * RE1-OB also by fault type, and the worst-type cut: q = the largest of the per-type label cuts
    (ceil((1 - alpha)(n_t + 1))-th smallest culprit rank of type t, every unit if that index exceeds n_t), with all
    other incidents labeled (leave one out) or with the test incident's type held out of the labels.
Synthetic (the paper's 8,000 test incidents, v19/synth_v19.py records): the graph ranking cut at CULPRIT's size per
  incident and at CULPRIT's mean size per type (rounded), the worst-type cut calibrated on each seed's 200 labeled
  incidents, and the random set.
Usage: python3 -I size_matched.py RESULTS_DIR OUT.json
"""
import json
import math
import os
import sys

import numpy as np

RES, OUT = sys.argv[1:3]
ALPHA = 0.1
FILES = {"hai": "hai2007_L%d_unit_v9.json", "swat": "swat/swat_L%d_v9.json", "wadi": "wadi/wadi_L%d_v9.json",
         "re1ob": "rcaeval/re1ob_L%d.json"}
NU = {"hai": 7, "swat": 6, "wadi": 6, "re1ob": 12}
FAULTS = ("cpu", "mem", "disk", "delay", "loss")


def qcut(ranks, n_units):
    b = len(ranks)
    k = math.ceil((1 - ALPHA) * (b + 1))
    return n_units if (b == 0 or k > b) else min(int(np.sort(ranks)[k - 1]), n_units)


def worst_type_q(ranks, types, n_units, exclude=None):
    qs = [qcut(ranks[types == t], n_units) for t in sorted(set(types.tolist())) if t != exclude]
    return max(qs) if qs else n_units


res = {"real": {}, "synthetic": {}}
for ds, pat in FILES.items():
    res["real"][ds] = {}
    for L in (10, 30, 60):
        x = json.load(open(os.path.join(RES, pat % L)))
        tau = str(x["circa_tau"]["used"])
        one = [r for r in x["by_attack"] if r.get("n_roots") == 1 and "C" in r]
        U = NU[ds]
        k = np.array([len(r["C"]) for r in one])
        cov = np.array([r["ctrls"][0] in r["C"] for r in one])
        ranks = {"graph": np.array([r["root_rank"][0] for r in one]),
                 "circa": np.array([r["root_rank_circa"][tau][0] for r in one]),
                 "baro": np.array([r["root_rank_baro"][0] for r in one])}
        row = dict(n=len(one), culprit=float(cov.mean()), size=float(k.mean()), random=float(np.mean(k / U)),
                   at_size={m: float(np.mean(rk <= k)) for m, rk in ranks.items()})
        if ds == "re1ob":
            types = np.array([r["fault"] for r in one])
            row["by_type"] = {}
            for t in FAULTS:
                m = types == t
                row["by_type"][t] = dict(n=int(m.sum()), culprit=float(cov[m].mean()), size=float(k[m].mean()),
                                         random=float(np.mean(k[m] / U)),
                                         at_size={mm: float(np.mean(rk[m] <= k[m])) for mm, rk in ranks.items()})
            row["worst_type_cut"] = {}
            for mname, rk in ranks.items():
                loo_c, loo_s, ho = [], [], {}
                for i in range(len(one)):
                    keep = np.arange(len(one)) != i
                    q = worst_type_q(rk[keep], types[keep], U)
                    loo_c.append(rk[i] <= q)
                    loo_s.append(q)
                for t in FAULTS:
                    m = types == t
                    q = worst_type_q(rk[~m], types[~m], U)
                    ho[t] = dict(cov=float(np.mean(rk[m] <= q)), size=int(q))
                loo_c, loo_s = np.array(loo_c), np.array(loo_s)
                row["worst_type_cut"][mname] = dict(
                    loo=dict(cov=float(loo_c.mean()), size=float(loo_s.mean()),
                             by_type={t: float(loo_c[types == t].mean()) for t in FAULTS},
                             min_type=float(min(loo_c[types == t].mean() for t in FAULTS))),
                    held_out=ho, held_out_min=float(min(v["cov"] for v in ho.values())))
        res["real"][ds][L] = row

# ----------------------------------------------------------------------------- synthetic
z = np.load(os.path.join(RES, "v19", "synth_v19.npz"), allow_pickle=False)
SETTINGS = [str(s) for s in z["settings"]]
NS, D = int(z["n_seeds"]), 30
KINDS = ("shift", "drift", "stuck", "var")


def tminus(P):
    P = np.atleast_2d(P)
    o = np.sort(P, axis=1)
    am = P.argmin(axis=1)
    T = np.repeat(o[:, :1], P.shape[1], axis=1)
    T[np.arange(P.shape[0]), am] = o[:, 1]
    return T


def joint_sets(P_cal, P_test, a):
    Tc = np.sort(tminus(P_cal), axis=0)
    Tw = tminus(P_test)
    n = P_cal.shape[0]
    cnt = np.stack([np.searchsorted(Tc[:, i], Tw[:, i], side="right") for i in range(P_test.shape[1])], axis=1)
    return (1 + cnt) / (n + 1) > a


rows = []
for si, name in enumerate(SETTINGS):
    for seed in range(NS):
        key = "%d_%d_" % (si, seed)
        M = joint_sets(z[key + "P_cal"], z[key + "test_pc"], ALPHA)
        root, kind, rk = z[key + "test_root"], z[key + "test_kind"].astype(str), z[key + "test_rank_c"]
        lk, lr = z[key + "lab_kind"].astype(str), z[key + "lab_rank_c"]
        q_pooled = qcut(lr, D)
        q_worst = worst_type_q(lr, lk, D)
        q_ho = {t: worst_type_q(lr, lk, D, exclude=t) for t in KINDS}
        for i in range(len(root)):
            ki = int(M[i].sum())
            rows.append(dict(setting=name, kind=kind[i], cov=bool(M[i, root[i]]), k=ki, rank=int(rk[i]),
                             q_pooled=q_pooled, q_worst=q_worst, q_heldout=q_ho[kind[i]]))
kinds = np.array([r["kind"] for r in rows])
kk = np.array([r["k"] for r in rows])
rk = np.array([r["rank"] for r in rows])
cv = np.array([r["cov"] for r in rows])
mean_k = {t: float(kk[kinds == t].mean()) for t in KINDS}
syn = {}
for t in list(KINDS) + ["all"]:
    m = np.ones(len(rows), bool) if t == "all" else kinds == t
    kt = int(round(mean_k[t])) if t != "all" else None
    qw = np.array([r["q_worst"] for r in rows])[m]
    qh = np.array([r["q_heldout"] for r in rows])[m]
    qp = np.array([r["q_pooled"] for r in rows])[m]
    syn[t] = dict(n=int(m.sum()), culprit=float(cv[m].mean()), size=float(kk[m].mean()),
                  rank_at_size=float(np.mean(rk[m] <= kk[m])),
                  rank_at_type_mean=(dict(k=kt, cov=float(np.mean(rk[m] <= kt))) if kt is not None else None),
                  random=float(np.mean(kk[m] / D)),
                  pooled_cut=dict(cov=float(np.mean(rk[m] <= qp)), size=float(qp.mean())),
                  worst_type_cut=dict(cov=float(np.mean(rk[m] <= qw)), size=float(qw.mean())),
                  worst_type_cut_heldout=dict(cov=float(np.mean(rk[m] <= qh)), size=float(qh.mean())))
res["synthetic"] = syn
json.dump(res, open(OUT, "w"), indent=1)

for ds, v in res["real"].items():
    for L, row in v.items():
        print("%-5s %2d n=%3d CULPRIT %.2f |C| %.1f | at |C_i|: graph %.2f circa %.2f baro %.2f | random %.2f" % (
            ds, L, row["n"], row["culprit"], row["size"], row["at_size"]["graph"], row["at_size"]["circa"],
            row["at_size"]["baro"], row["random"]))
for L in (10, 30, 60):
    row = res["real"]["re1ob"][L]
    print("RE1-OB %d by type:" % L, {t: (round(b["culprit"], 2), round(b["size"], 1), round(b["at_size"]["graph"], 2),
                                         round(b["random"], 2)) for t, b in row["by_type"].items()})
    for mname, w in row["worst_type_cut"].items():
        print("   worst-type cut %-5s LOO cov %.2f size %.1f min-type %.2f | held-out min %.2f %s" % (
            mname, w["loo"]["cov"], w["loo"]["size"], w["loo"]["min_type"], w["held_out_min"],
            {t: (round(h["cov"], 2), h["size"]) for t, h in w["held_out"].items()}))
for t, v in syn.items():
    print("synthetic %-6s CULPRIT %.3f |C| %.1f | rank@|C_i| %.3f | rank@type-mean %s | random %.3f | pooled cut %.3f (%.1f) | worst-type cut %.3f (%.1f) | held-out %.3f (%.1f)" % (
        t, v["culprit"], v["size"], v["rank_at_size"], v["rank_at_type_mean"], v["random"], v["pooled_cut"]["cov"],
        v["pooled_cut"]["size"], v["worst_type_cut"]["cov"], v["worst_type_cut"]["size"],
        v["worst_type_cut_heldout"]["cov"], v["worst_type_cut_heldout"]["size"]))
