"""Print the RE1-OB numbers the paper quotes, from results/rcaeval/re1ob_L{10,30,60}.json (read-only).
Usage: python3 -I re1_numbers.py RESULTS_DIR"""
import json
import os
import sys

import numpy as np

R = sys.argv[1]
d = {L: json.load(open(os.path.join(R, "rcaeval", "re1ob_L%d.json" % L))) for L in (10, 30, 60)}
r10 = d[10]
print("cases %d, single %d, skipped %s, metrics %d, units %d (%s), edges %d, step %.2f s, robust %d" % (
    r10["n_cases"], r10["n_single"], r10["skipped"], r10["n_points"], len(r10["components"]), r10["components"],
    r10["n_edges"], r10["step_s"], len(r10["robust_points"])))
print("missing root services:", r10["missing_root_services"])
for L, x in d.items():
    cs = x["culprit_single"]
    print("L=%d CULPRIT cov %.3f ci %s size %.2f empty %.2f singleton %.2f | khat %s | normal flagged %.3f (n=%d)" % (
        L, cs["cov"], [round(v, 3) for v in cs["ci"]], cs["size"], cs["empty"], cs["singleton"],
        {k: round(v, 2) for k, v in x["khat_single"].items()}, x["normal_test_windows"]["reject_empty_rate"],
        x["normal_test_windows"]["n"]))
    print("      by fault", {f: round(v["cov"], 2) for f, v in x["by_fault"].items()})
    for k in ("per_node_bh", "graph_residual_bh", "rank_graph", "rank_circa", "rank_baro", "culprit_inc"):
        if k in x:
            print("      %-18s cov %.3f size %.2f%s" % (k, x[k]["cov"], x[k]["size"],
                                                       (" top1 %.2f" % x[k]["top1"]) if "top1" in x[k] else ""))
    misses = [r for r in x["by_attack"] if r.get("n_roots") == 1 and not r["cov_culprit"]]
    print("      misses %d: abstain %d; by fault %s" % (
        len(misses), sum(len(r["C"]) == 0 for r in misses),
        {f: sum(r["fault"] == f for r in misses) for f in sorted({r["fault"] for r in misses})}))
covs = [d[L]["culprit_single"]["cov"] for L in (10, 30, 60)]
print("CULPRIT coverage at 10/30/60 s: %s; mean %.2f" % (", ".join("%.2f" % c for c in covs), np.mean(covs)))
