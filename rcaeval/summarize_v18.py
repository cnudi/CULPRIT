"""v18: summary of the RE1 runs of rcaeval_eval_v18.py, statistics only (sets, ranks, rates; no data values).

CULPRIT: rcaeval_v18/<system>_L<L>_<graph>_<tail>.json. For each run: coverage of the true culprit with its 95%
Clopper-Pearson interval, mean |C| over non-empty sets, empty and singleton rates, how often a singleton is right,
the rate at which normal check windows are flagged, coverage by fault, the label-calibrated rank baselines computed
inside the run (graph ranks; CIRCA and BARO with the documented graph when CULPRIT_OFFICIAL=1), and the diagnostics
(calibration windows at the rank floor, solve fall-backs, the v2 column report in brief).

Usage: python3 -I summarize_v18.py RESULTS_DIR OUT.json
"""
import glob
import json
import os
import sys

import numpy as np

RES, OUT = sys.argv[1], sys.argv[2]
summary = {}
for p in sorted(glob.glob(os.path.join(RES, "rcaeval_v18", "*_L*_*_*.json"))):
    if p.endswith(".graph.json"):
        continue
    r = json.load(open(p))
    key = os.path.basename(p)[:-5]
    c = r["culprit_single"]
    one = [x for x in r["by_attack"] if "skipped" not in x]
    ne = [len(x["C"]) for x in one if x["C"]]
    sing = [x for x in one if len(x["C"]) == 1]
    dg = r.get("diag", {})
    sr = dg.get("spec_report") or {}
    s = dict(dataset=r["dataset"], graph=r.get("graph"), tail=r.get("tail"), L=r["L"], n=r["n_single"],
             units=len(r["components"]), points=r["n_points"], edges=r["n_edges"], cov=round(c["cov"], 3),
             ci=[round(v, 3) for v in c["ci"]], size=round(c["size"], 2),
             size_nonempty=round(float(np.mean(ne)), 2) if ne else None, empty=round(c["empty"], 3),
             all_units=round(c["all_units"], 3), singleton=round(c["singleton"], 3),
             singleton_right=round(float(np.mean([x["C"] == x["ctrls"] for x in sing])), 3) if sing else None,
             khat={k: round(v, 3) for k, v in r["khat_single"].items()},
             normal_flagged=round(r["normal_test_windows"]["reject_empty_rate"], 3),
             by_fault={f: round(v["cov"], 3) for f, v in r["by_fault"].items()},
             culprit_inc=dict(cov=round(r["culprit_inc"]["cov"], 3), size=round(r["culprit_inc"]["size"], 2)),
             rank_graph=dict(cov=round(r["rank_graph"]["cov"], 3), size=round(r["rank_graph"]["size"], 2),
                             top1=round(r["rank_graph"]["top1"], 3)),
             cal_at_floor=dg.get("cal_any_metric_at_floor"), solve_fallback_windows=dg.get("solve_fallback_windows"),
             inv_fallbacks=dg.get("inv_fallbacks"), n_cal=r["n_cal"], n_ref=r["n_ref"],
             spec=dict(raw=sr.get("raw_columns"), kept=len(sr.get("kept", [])),
                       counters=len(sr.get("counters_to_rates", [])), gauges=len(sr.get("gauges_to_rates", [])),
                       folded=sr.get("folded"), dropped_prefixes=sr.get("dropped_prefixes")) if sr else None)
    for k in ("rank_circa", "rank_baro"):
        if k in r:
            s[k + "_G"] = dict(cov=round(r[k]["cov"], 3), size=round(r[k]["size"], 2), top1=round(r[k]["top1"], 3))
    summary[key] = s
json.dump(summary, open(OUT, "w"), indent=1)
print("%-24s %4s %6s %11s %6s %6s %6s %6s %6s %6s" % ("CULPRIT v18 run", "n", "cov", "95% CI", "|C|", "|C|>0",
                                                        "empty", "all", "single", "flag"))
for k, v in summary.items():
    print("%-24s %4d %6.3f %11s %6.2f %6s %6.3f %6.3f %6.3f %6.3f" % (
        k, v["n"], v["cov"], "%.2f-%.2f" % tuple(v["ci"]), v["size"], v["size_nonempty"], v["empty"],
        v["all_units"], v["singleton"], v["normal_flagged"]))
    extra = ["rank top1 %.2f, label-set %.2f/%.1f" % (v["rank_graph"]["top1"], v["rank_graph"]["cov"],
                                                      v["rank_graph"]["size"])]
    for kk in ("rank_circa_G", "rank_baro_G"):
        if kk in v:
            extra.append("%s top1 %.2f, label-set %.2f/%.1f" % (kk[5:-2], v[kk]["top1"], v[kk]["cov"], v[kk]["size"]))
    extra.append("cal@floor %s, fallbacks %s/%s" % (v["cal_at_floor"], v["solve_fallback_windows"], v["inv_fallbacks"]))
    print("%-24s   %s" % ("", "; ".join(extra)))
print("wrote", OUT)
