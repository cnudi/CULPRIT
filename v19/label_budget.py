"""v19: how many labeled incidents do label-calibrated cuts need? (stored runs only, read-only)

For each real dataset and window, label-calibrated top-q cuts (graph rank, CIRCA and BARO from the authors' code as in
Table 3 of the paper) and CULPRIT-inc are calibrated on b labeled incidents drawn at random from the other
single-root incidents, and evaluated on the rest; q is the ceil((1-alpha)(b+1))-th smallest culprit rank of the
labeled incidents, or every unit if that index exceeds b (a valid cut cannot be shorter). CULPRIT needs no labels.
  budget      b in {5, 10, 20, 50} (when fewer than the incidents) and leave-one-out (all others), 2000 draws each
  held-out type  (RE1-OB) the labeled incidents are all incidents of the other four fault types; the held-out type is
                 the test set, so the cut has never seen an incident of that type
Usage: python3 -I label_budget.py RESULTS_DIR OUT.json
"""
import json
import math
import os
import sys

import numpy as np

RES, OUT = sys.argv[1:3]
ALPHA = 0.1
LS = (10, 30, 60)
FILES = {"hai": "hai2007_L%d_unit_v9.json", "swat": "swat/swat_L%d_v9.json", "wadi": "wadi/wadi_L%d_v9.json",
         "re1ob": "rcaeval/re1ob_L%d.json"}
NUNITS = {"hai": 7, "swat": 6, "wadi": 6, "re1ob": 12}
BUDGETS = (5, 10, 20, 50)
R = 2000


def qhat(lab_ranks, n_units):
    b = len(lab_ranks)
    k = math.ceil((1 - ALPHA) * (b + 1))
    return n_units if k > b else min(int(np.sort(lab_ranks)[k - 1]), n_units)


def inc_set(T_lab, T_test, units):
    b = len(T_lab)
    return [g for g in units if (1 + (T_lab <= T_test[g]).sum()) / (b + 1) > ALPHA]


def load_ds(ds, L):
    x = json.load(open(os.path.join(RES, FILES[ds] % L)))
    one = [r for r in x["by_attack"] if r.get("n_roots") == 1]
    units = x["components"] if "components" in x else sorted(one[0]["T"].keys())
    top1 = {t: np.mean([r["root_rank_circa"][str(t)][0] == 1 for r in one]) for t in (0, 1, 2, 3)}
    tau = max((0, 1, 2, 3), key=lambda t: (top1[t], -t))
    ranks = {"graph": np.array([r["root_rank"][0] for r in one]),
             "circa": np.array([r["root_rank_circa"][str(tau)][0] for r in one]),
             "baro": np.array([r["root_rank_baro"][0] for r in one])}
    T_root = np.array([r["T"].get(r["ctrls"][0], 0.0) for r in one])
    typ = [r.get("fault", "all") for r in one]
    culprit_cov = np.array([r["ctrls"][0] in r["C"] for r in one])
    culprit_size = np.array([len(r["C"]) for r in one])
    return one, units, ranks, T_root, typ, culprit_cov, culprit_size


def evaluate(one, units, ranks, T_root, typ, lab_idx, test_idx, n_units):
    out = {}
    for m, rk in ranks.items():
        q = qhat(rk[lab_idx], n_units)
        cov = rk[test_idx] <= q
        out[m] = (cov, np.full(len(test_idx), q))
    cov, sz = [], []
    for i in test_idx:
        C = inc_set(T_root[lab_idx], one[i]["T"], units)
        cov.append(one[i]["ctrls"][0] in C)
        sz.append(len(C))
    out["culprit_inc"] = (np.array(cov), np.array(sz))
    return out


res = {}
rng = np.random.default_rng(2027)
for ds in FILES:
    res[ds] = {}
    for L in LS:
        one, units, ranks, T_root, typ, ccov, csize = load_ds(ds, L)
        n, nu = len(one), NUNITS[ds]
        types = sorted(set(typ))
        cell = {"n": n, "culprit": dict(cov=float(ccov.mean()), size=float(csize[csize > 0].mean()),
                                        min_type=float(min(ccov[np.array(typ) == t].mean() for t in types)))}
        for b in [b for b in BUDGETS if b < n - 1] + ["loo"]:
            acc = {}
            if b == "loo":
                draws = [(np.delete(np.arange(n), i), np.array([i])) for i in range(n)]
            else:
                draws = []
                for _ in range(R):
                    perm = rng.permutation(n)
                    draws.append((perm[:b], perm[b:]))
            for lab, test in draws:
                ev = evaluate(one, units, ranks, T_root, typ, lab, test, nu)
                for m, (cv, sz) in ev.items():
                    a = acc.setdefault(m, dict(cov=[], size=[], typ=[]))
                    a["cov"].append(cv)
                    a["size"].append(sz)
                    a["typ"].append([typ[i] for i in test])
            cell[str(b)] = {}
            for m, a in acc.items():
                cv, sz, tp = np.concatenate(a["cov"]), np.concatenate(a["size"]), np.concatenate(a["typ"])
                per_type = {t: float(cv[tp == t].mean()) for t in types}
                cell[str(b)][m] = dict(cov=float(cv.mean()), size=float(sz.mean()),
                                       full=float((sz >= nu).mean()), min_type=float(min(per_type.values())),
                                       per_type=per_type)
        if ds == "re1ob":
            cell["held_out_type"] = {}
            for t in types:
                lab = np.array([i for i in range(n) if typ[i] != t])
                test = np.array([i for i in range(n) if typ[i] == t])
                ev = evaluate(one, units, ranks, T_root, typ, lab, test, nu)
                cell["held_out_type"][t] = {m: dict(cov=float(cv.mean()), size=float(sz.mean()))
                                            for m, (cv, sz) in ev.items()}
                cell["held_out_type"][t]["culprit"] = dict(cov=float(ccov[test].mean()),
                                                           size=float(csize[test][csize[test] > 0].mean()))
        res[ds][L] = cell
json.dump(res, open(OUT, "w"), indent=1)

for ds in res:
    for L, cell in res[ds].items():
        print("== %s L=%d n=%d  CULPRIT cov %.2f min %.2f |C| %.1f" % (ds, L, cell["n"], cell["culprit"]["cov"],
                                                                       cell["culprit"]["min_type"],
                                                                       cell["culprit"]["size"]))
        for b in [k for k in cell if k not in ("n", "culprit", "held_out_type")]:
            print("   b=%-4s " % b + "  ".join("%s %.2f/%.2f/%.1f" % (m, v["cov"], v["min_type"], v["size"])
                                             for m, v in cell[b].items()))
        if "held_out_type" in cell:
            for t, v in cell["held_out_type"].items():
                print("   held-out %-5s " % t + "  ".join("%s %.2f/%.1f" % (m, w["cov"], w["size"]) for m, w in v.items()))
print("wrote", OUT)
