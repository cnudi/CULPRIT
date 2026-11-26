"""v19: analyses of the synthetic per-incident records written by synth_v19.py (read-only).

1. check: CULPRIT (parametric stage 1, joint calibration) and Bonferroni reproduce v14/bonferroni_synth.py.
2. set sizes by incident type: coverage, mean non-empty size, singletons (and how often they are right), sets with
   at least half of the 30 components, empty sets; for CULPRIT and the graph-rank top-q cut (label-calibrated on the
   200 labeled incidents, as in Table 3).
3. calibration ablation: {parametric, rank-calibrated} stage 1 x {joint, Bonferroni} at alpha in a grid: coverage,
   worst type, E|C| (empty = 0), mean non-empty size; and joint coverage at Bonferroni's E|C| (frontier).
4. label budget: graph-rank cut and CULPRIT-inc calibrated on b of the 200 labeled incidents of each seed (random
   subsets, 200 draws) and tested on that seed's 200 test incidents; held-out type: labeled = the labeled incidents of
   the other three types.
Usage: python3 -I synth_v19_analyze.py RECORDS.npz OUT.json ROWS_DIR
"""
import json
import math
import os
import sys

import numpy as np

REC, OUT, ROWS = sys.argv[1:4]
z = np.load(REC, allow_pickle=False)
SETTINGS = [str(s) for s in z["settings"]]
NS = int(z["n_seeds"])
D = 30
KINDS = ("shift", "drift", "stuck", "var")
GRID = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3)


def tminus(P):
    """(n, d) -> (n, d): T_{-i} = min_{j != i} P[:, j]."""
    P = np.atleast_2d(P)
    o = np.sort(P, axis=1)
    am = P.argmin(axis=1)
    T = np.repeat(o[:, :1], P.shape[1], axis=1)
    T[np.arange(P.shape[0]), am] = o[:, 1]
    return T


def joint_sets(P_cal, P_test, a):
    Tc = np.sort(tminus(P_cal), axis=0)            # per candidate, sorted calibration statistics
    Tw = tminus(P_test)
    n = P_cal.shape[0]
    cnt = np.stack([np.searchsorted(Tc[:, i], Tw[:, i], side="right") for i in range(P_test.shape[1])], axis=1)
    return (1 + cnt) / (n + 1) > a                   # (m, d) bool membership


def bonf_sets(P_test, a):
    return np.minimum(1.0, (D - 1) * tminus(P_test)) > a


def qhat(lab_ranks, a=0.1, n_units=D):
    b = len(lab_ranks)
    k = math.ceil((1 - a) * (b + 1))
    return n_units if k > b else min(int(np.sort(lab_ranks)[k - 1]), n_units)


def seed_data(si, seed):
    k = "%d_%d_" % (si, seed)
    return {x: z[k + x] for x in ("P_cal", "P_cal_rank", "lab_kind", "lab_root", "lab_rank_c", "lab_T", "lab_T_rank",
                                  "test_kind", "test_root", "test_rank_c", "test_pc", "test_pc_rank")}


def summarize(member, root, kind):
    cov = member[np.arange(len(root)), root]
    sz = member.sum(axis=1)
    out = dict(cov=float(cov.mean()), Esize=float(sz.mean()), size=float(sz[sz > 0].mean()) if (sz > 0).any() else None,
               empty=float((sz == 0).mean()), single=float((sz == 1).mean()),
               single_right=float(cov[sz == 1].mean()) if (sz == 1).any() else None,
               half=float((sz >= D / 2).mean()), full=float((sz == D).mean()))
    out["by_kind"] = {}
    for t in KINDS:
        m = kind == t
        s = sz[m]
        out["by_kind"][t] = dict(n=int(m.sum()), cov=float(cov[m].mean()), Esize=float(s.mean()),
                                 size=float(s[s > 0].mean()) if (s > 0).any() else None,
                                 empty=float((s == 0).mean()), single=float((s == 1).mean()),
                                 single_right=float(cov[m][s == 1].mean()) if (s == 1).any() else None,
                                 half=float((s >= D / 2).mean()))
    out["min_kind"] = min(v["cov"] for v in out["by_kind"].values())
    return out


res = {"check": {}, "types": {}, "ablation": {}, "budget": {}}
pooled = {"culprit": [], "rank": []}
for si, name in enumerate(SETTINGS):
    memb = {v: {a: [] for a in GRID} for v in ("param_joint", "param_bonf", "rank_joint", "rank_bonf")}
    roots, kinds, rank_sets = [], [], []
    for seed in range(NS):
        s = seed_data(si, seed)
        roots.append(s["test_root"])
        kinds.append(s["test_kind"])
        for a in GRID:
            memb["param_joint"][a].append(joint_sets(s["P_cal"], s["test_pc"], a))
            memb["param_bonf"][a].append(bonf_sets(s["test_pc"], a))
            memb["rank_joint"][a].append(joint_sets(s["P_cal_rank"], s["test_pc_rank"], a))
            memb["rank_bonf"][a].append(bonf_sets(s["test_pc_rank"], a))
        # graph-rank top-q cut on the 200 labeled incidents (as the paper's evaluate(), valid index)
        q = qhat(s["lab_rank_c"])                    # the culprit is in the cut iff its rank <= q
        rank_sets.append((s["test_rank_c"] <= q, np.full(len(s["test_root"]), q)))
    root, kind = np.concatenate(roots), np.concatenate(kinds)
    res["ablation"][name] = {}
    for v in memb:
        res["ablation"][name][v] = {}
        for a in GRID:
            M = np.concatenate(memb[v][a])
            res["ablation"][name][v][a] = summarize(M, root, kind)
    res["types"][name] = {"culprit": res["ablation"][name]["param_joint"][0.1]}
    cv = np.concatenate([r[0] for r in rank_sets])
    sz = np.concatenate([r[1] for r in rank_sets])
    res["types"][name]["graph_rank_cut"] = dict(cov=float(cv.mean()), size=float(sz.mean()),
                                                by_kind={t: float(cv[kind == t].mean()) for t in KINDS})
    pooled["culprit"].append((np.concatenate(memb["param_joint"][0.1]), root, kind))

# pooled over the four settings: CULPRIT's size by type
Mall = np.concatenate([p[0] for p in pooled["culprit"]])
rall = np.concatenate([p[1] for p in pooled["culprit"]])
kall = np.concatenate([p[2] for p in pooled["culprit"]])
res["types"]["pooled"] = {"culprit": summarize(Mall, rall, kall)}

# frontier: joint coverage interpolated at the Bonferroni E|C| (same stage 1)
for name in SETTINGS:
    for st in ("param", "rank"):
        J = res["ablation"][name][st + "_joint"]
        B = res["ablation"][name][st + "_bonf"]
        pts = sorted((J[a]["Esize"], J[a]["cov"]) for a in GRID)
        xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        res["ablation"][name][st + "_frontier"] = {
            a: (float(np.interp(B[a]["Esize"], xs, ys)) if xs[0] <= B[a]["Esize"] <= xs[-1] else None) for a in GRID}

# label budget
rng = np.random.default_rng(2027)
BUD = (10, 20, 50, 100, 200)
for si, name in enumerate(SETTINGS):
    res["budget"][name] = {}
    for b in BUD:
        acc = {"rank": [], "inc": []}
        for seed in range(NS):
            s = seed_data(si, seed)
            Tw = tminus(s["test_pc"])
            for _ in range(1 if b == 200 else 200):
                idx = np.arange(200) if b == 200 else rng.choice(200, size=b, replace=False)
                q = qhat(s["lab_rank_c"][idx])
                acc["rank"].append((s["test_rank_c"] <= q, np.full(200, q), s["test_kind"]))
                T_lab = np.sort(s["lab_T"][idx])
                cnt = np.searchsorted(T_lab, Tw, side="right")
                Mi = (1 + cnt) / (b + 1) > 0.1
                acc["inc"].append((Mi[np.arange(200), s["test_root"]], Mi.sum(1), s["test_kind"]))
        res["budget"][name][b] = {}
        for m, lst in acc.items():
            cv = np.concatenate([x[0] for x in lst])
            sz = np.concatenate([x[1] for x in lst])
            kd = np.concatenate([x[2] for x in lst])
            pk = {t: float(cv[kd == t].mean()) for t in KINDS}
            res["budget"][name][b][m] = dict(cov=float(cv.mean()), size=float(sz.mean()),
                                             nonempty=float(sz[sz > 0].mean()), min_kind=min(pk.values()), by_kind=pk)
    # held-out type: labels of the other three types
    res["budget"][name]["held_out"] = {}
    for t in KINDS:
        acc = {"rank": [], "inc": []}
        for seed in range(NS):
            s = seed_data(si, seed)
            idx = np.where(s["lab_kind"] != t)[0]
            test = s["test_kind"] == t
            q = qhat(s["lab_rank_c"][idx])
            acc["rank"].append((s["test_rank_c"][test] <= q, np.full(test.sum(), q)))
            Tw = tminus(s["test_pc"][test])
            T_lab = np.sort(s["lab_T"][idx])
            Mi = (1 + np.searchsorted(T_lab, Tw, side="right")) / (len(idx) + 1) > 0.1
            acc["inc"].append((Mi[np.arange(test.sum()), s["test_root"][test]], Mi.sum(1)))
        cul = res["types"][name]["culprit"]["by_kind"][t]
        res["budget"][name]["held_out"][t] = {
            m: dict(cov=float(np.concatenate([x[0] for x in lst]).mean()),
                    size=float(np.concatenate([x[1] for x in lst]).mean())) for m, lst in acc.items()}
        res["budget"][name]["held_out"][t]["culprit"] = dict(cov=cul["cov"], size=cul["size"])

json.dump(res, open(OUT, "w"), indent=1)

# ------------------------------------------------------------------ printout
for name in SETTINGS:
    A = res["ablation"][name]
    print("==", name)
    for v in ("param_joint", "param_bonf", "rank_joint", "rank_bonf"):
        print("  %-12s " % v + "  ".join("a=%.2f cov %.3f min %.3f E|C| %.2f" % (a, A[v][a]["cov"], A[v][a]["min_kind"],
                                                                               A[v][a]["Esize"]) for a in (0.05, 0.1, 0.2)))
    for st in ("param", "rank"):
        print("  %s frontier (joint cov at bonf E|C|): " % st + "  ".join(
            "a=%.2f %s vs bonf %.3f" % (a, "%.3f" % A[st + "_frontier"][a] if A[st + "_frontier"][a] else "--",
                                        A[st + "_bonf"][a]["cov"]) for a in GRID))
    T = res["types"][name]["culprit"]
    print("  CULPRIT by type: " + "  ".join("%s cov %.2f |C| %.1f single %.2f half %.2f empty %.2f" % (
        t, v["cov"], v["size"], v["single"], v["half"], v["empty"]) for t, v in T["by_kind"].items()))
    G = res["types"][name]["graph_rank_cut"]
    print("  graph-rank cut: cov %.3f size %.1f by kind %s" % (G["cov"], G["size"], G["by_kind"]))
    for b in BUD:
        B = res["budget"][name][b]
        print("  budget %3d  rank cov %.3f min %.3f size %.1f | inc cov %.3f min %.3f size %.1f" % (
            b, B["rank"]["cov"], B["rank"]["min_kind"], B["rank"]["size"], B["inc"]["cov"], B["inc"]["min_kind"],
            B["inc"]["size"]))
    for t, v in res["budget"][name]["held_out"].items():
        print("  held-out %-6s rank %.3f/%.1f  inc %.3f/%.1f  culprit %.3f/%.1f" % (
            t, v["rank"]["cov"], v["rank"]["size"], v["inc"]["cov"], v["inc"]["size"], v["culprit"]["cov"],
            v["culprit"]["size"]))
P = res["types"]["pooled"]["culprit"]
print("== pooled CULPRIT: cov %.3f |C| %.2f single %.3f right %.3f half %.3f empty %.3f" % (
    P["cov"], P["size"], P["single"], P["single_right"], P["half"], P["empty"]))
for t, v in P["by_kind"].items():
    print("   %-6s n %d cov %.3f |C| %.1f E|C| %.2f single %.2f right %.2f half %.2f empty %.2f" % (
        t, v["n"], v["cov"], v["size"], v["Esize"], v["single"], v["single_right"], v["half"], v["empty"]))
print("wrote", OUT)
