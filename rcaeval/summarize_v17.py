"""v17: summary of the RE1 runs (CULPRIT and RCAEval's methods), statistics only.

CULPRIT: rcaeval_v17/<system>_L<L>_<graph>.json (rcaeval_eval_v17.py).
Methods: rcaeval_v17/baselines/<system>_<method>_<protocol>.jsonl (rcaeval_baselines_v17.py); the last record of a
case counts. A case a method failed on (error, or RCAEval's silent column-order fallback) gets the worst rank, so
AC@k and the label-calibrated sets count it as a miss; the count of such cases is reported.
Label-calibrated set (top-q_hat, as in the paper): the cut q_hat is the ceil((1 - alpha) m)-th smallest root rank
over the other m - 1 cases (leave-one-out), the set is the top q_hat services.

Usage: python3 -I summarize_v17.py RESULTS_DIR OUT.json
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import beta as beta_dist

RES, OUT = sys.argv[1], sys.argv[2]
ALPHA = 0.1


def cp(k, m):
    lo = 0.0 if k == 0 else beta_dist.ppf(0.025, k, m - k + 1)
    hi = 1.0 if k == m else beta_dist.ppf(0.975, k + 1, m - k)
    return [round(float(lo), 3), round(float(hi), 3)]


def loo_cut(ranks, n_units):
    m = len(ranks)
    q_idx = math.ceil((1 - ALPHA) * m) - 1
    cv, sz = [], []
    for i in range(m):
        k = int(np.sort(np.delete(ranks, i))[min(q_idx, m - 2)])
        cv.append(bool(ranks[i] <= k))
        sz.append(min(k, n_units[i]))
    return dict(cov=float(np.mean(cv)), ci=cp(sum(cv), m), size=float(np.mean(sz)))


summary = dict(culprit={}, methods={})
for p in sorted(glob.glob(os.path.join(RES, "rcaeval_v17", "*_L*_*.json"))):
    if p.endswith(".graph.json"):
        continue
    r = json.load(open(p))
    key = os.path.basename(p)[:-5]
    c = r["culprit_single"]
    one = [x for x in r["by_attack"] if "skipped" not in x]
    ne = [len(x["C"]) for x in one if x["C"]]
    summary["culprit"][key] = dict(
        dataset=r["dataset"], graph=r.get("graph"), L=r["L"], n=r["n_single"], units=len(r["components"]),
        points=r["n_points"], edges=r["n_edges"], cov=round(c["cov"], 3), ci=[round(v, 3) for v in c["ci"]],
        size_nonempty=round(float(np.mean(ne)), 2) if ne else None, empty=round(c["empty"], 3),
        singleton=round(c["singleton"], 3),
        singleton_right=round(float(np.mean([x["C"] == x["ctrls"] for x in one if len(x["C"]) == 1])), 3)
        if any(len(x["C"]) == 1 for x in one) else None,
        normal_flagged=round(r["normal_test_windows"]["reject_empty_rate"], 3),
        by_fault={f: round(v["cov"], 3) for f, v in r["by_fault"].items()},
        culprit_inc=dict(cov=round(r["culprit_inc"]["cov"], 3), size=round(r["culprit_inc"]["size"], 2)),
        rank_graph=dict(cov=round(r["rank_graph"]["cov"], 3), size=round(r["rank_graph"]["size"], 2),
                        top1=round(r["rank_graph"]["top1"], 3)),
        step_s=r.get("step_s"))
    for k in ("rank_circa", "rank_baro"):                 # authors' code with the documented graph (OFFICIAL runs)
        if k in r:
            summary["culprit"][key][k + "_G"] = dict(cov=round(r[k]["cov"], 3), size=round(r[k]["size"], 2),
                                                     top1=round(r[k]["top1"], 3))
for p in sorted(glob.glob(os.path.join(RES, "rcaeval_v17", "baselines", "*.jsonl"))):
    last = {}
    for line in open(p):
        if line.strip():
            x = json.loads(line)
            last[x["id"]] = x
    recs = [x for x in last.values() if x.get("status") != "not_run_budget"]
    if not recs:
        continue
    key = os.path.basename(p)[:-6]
    nmax = max(x.get("n_services", 0) for x in recs) or 1
    ranks = np.array([x["rank"] if x.get("status") == "ok" else x.get("n_services", nmax) + 1 for x in recs])
    nun = [x.get("n_services", nmax) for x in recs]
    acc = {k: float(np.mean(ranks <= k)) for k in (1, 3, 5)}
    by_fault = defaultdict(list)
    for x, rk in zip(recs, ranks):
        by_fault[x["fault"]].append(rk)
    summary["methods"][key] = dict(
        n=len(recs), n_failed=int(sum(x.get("status") != "ok" for x in recs)),
        n_not_run=len(last) - len(recs), AC1=round(acc[1], 3), AC3=round(acc[3], 3), AC5=round(acc[5], 3),
        Avg5=round(float(np.mean([np.mean(ranks <= k) for k in range(1, 6)])), 3),
        label_set=({k: (round(v, 3) if isinstance(v, float) else v) for k, v in loo_cut(ranks, nun).items()}
                   if len(recs) >= 3 else None),
        AC1_by_fault={f: round(float(np.mean(np.array(v) == 1)), 3) for f, v in sorted(by_fault.items())},
        sec_mean=round(float(np.mean([x.get("seconds", 0) for x in recs])), 2))
json.dump(summary, open(OUT, "w"), indent=1)
print("%-28s %5s %6s %13s %6s %6s %6s %6s" % ("CULPRIT run", "n", "cov", "95% CI", "|C|", "empty", "single", "flag"))
for k, v in summary["culprit"].items():
    print("%-28s %5d %6.3f %13s %6s %6.3f %6.3f %6.3f" % (k, v["n"], v["cov"], "%.2f-%.2f" % tuple(v["ci"]),
                                                       v["size_nonempty"], v["empty"], v["singleton"],
                                                       v["normal_flagged"]))
    for k in ("rank_circa_G", "rank_baro_G", "rank_graph"):
        if k in v:
            print("%-28s   %-18s top1 %.3f, label-calibrated set %.3f / %.1f" % ("", k, v[k]["top1"], v[k]["cov"],
                                                                                v[k]["size"]))
print()
print("%-34s %4s %5s %5s %5s %5s %5s  %s" % ("method run", "n", "fail", "AC@1", "AC@3", "Avg@5", "sec",
                                            "label-calibrated set: cov / size"))
for k, v in summary["methods"].items():
    ls = v["label_set"]
    print("%-34s %4d %5d %5.2f %5.2f %5.2f %5.1f  %s" % (k, v["n"], v["n_failed"], v["AC1"], v["AC3"], v["Avg5"],
                                                     v["sec_mean"], "%.3f / %.1f" % (ls["cov"], ls["size"]) if ls else "-"))
print("wrote", OUT)
