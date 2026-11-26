"""v21 check: one plant with the documented graph (doc), no graph (empty), a graph learned from normal training data
(learned) and the documented graph plus the learned edges (union).

Reads RES_DIR/{ds}_L{L}_{graph}.json written by v20/plant_buffer.py (MODE frozen, onset windows) and prints, per
window length and graph: single-unit coverage, mean non-empty |C|, shares of empty and all-unit sets, attack windows
not flagged (p0 > alpha: no unit can be cleared, so the set holds every unit and covers trivially), coverage and mean
|C| on the flagged windows only, and the flag rate of normal windows. Then lists the attacks whose coverage differs
between doc and empty, with p0 and the sets, and writes them to OUT_CSV.
Usage: python3 -I graph_check.py RES_DIR DATASET OUT_CSV
"""
import csv
import json
import os
import sys

import numpy as np

RES, DS, OUT_CSV = sys.argv[1:4]
ALPHA = 0.10
GRAPHS = ("doc", "empty", "learned", "union")
LS = (10, 30, 60)


def load(L, g):
    p = os.path.join(RES, "%s_L%d_%s.json" % (DS, L, g))
    return json.load(open(p)) if os.path.exists(p) else None


rows_csv = []
print("%-8s %-3s %4s %5s %5s %6s %6s %9s %8s %8s %6s" % ("graph", "L", "n", "cov", "|C|", "empty", "all", "notflag",
                                                         "cov|fl", "|C||fl", "flagN"))
summary = {}
for L in LS:
    recs = {}
    for g in GRAPHS:
        x = load(L, g)
        if x is None:
            continue
        U = len(x["units"])
        one = [r for r in x["by_attack"] if r["n_roots"] == 1]
        recs[g] = {r["id"]: r for r in one}
        size = np.array([len(r["C"]) for r in one])
        cov = np.array([r["ctrls"][0] in r["C"] for r in one])
        fl = np.array([r["p0"] <= ALPHA for r in one])
        s = dict(n=len(one), cov=float(cov.mean()), size_ne=float(size[size > 0].mean()) if (size > 0).any() else 0.0,
                 empty=float((size == 0).mean()), all_units=float((size == U).mean()), not_flagged=int((~fl).sum()),
                 cov_flagged=float(cov[fl].mean()) if fl.any() else float("nan"),
                 size_flagged=float(size[fl].mean()) if fl.any() else float("nan"),
                 normal_flag=float(x["normal_windows"]["flag"]),
                 edges=(x.get("graph_info") or {}).get("n_edges"))
        summary.setdefault(g, {})[L] = s
        print("%-8s %-3d %4d %5.2f %5.1f %6.2f %6.2f %4d/%-4d %8.2f %8.1f %6.3f" % (
            g, L, s["n"], s["cov"], s["size_ne"], s["empty"], s["all_units"], s["not_flagged"], s["n"],
            s["cov_flagged"], s["size_flagged"], s["normal_flag"]))
    if "doc" in recs and "empty" in recs:
        for aid in sorted(recs["doc"]):
            a, b = recs["doc"][aid], recs["empty"].get(aid)
            if b is None:
                continue
            ca, cb = a["ctrls"][0] in a["C"], b["ctrls"][0] in b["C"]
            if ca != cb:
                rows_csv.append(dict(L=L, attack=aid, culprit=a["ctrls"][0], doc_covered=ca, empty_covered=cb,
                                     doc_p0=round(a["p0"], 4), empty_p0=round(b["p0"], 4),
                                     doc_C=" ".join(a["C"]), empty_C=" ".join(b["C"])))
    print()
print("mean over windows:")
for g, v in summary.items():
    print("  %-8s cov %.2f  |C| %.1f  not flagged %d  cov on flagged %.2f  normal flags %.3f" % (
        g, np.mean([s["cov"] for s in v.values()]), np.mean([s["size_ne"] for s in v.values()]),
        sum(s["not_flagged"] for s in v.values()), np.nanmean([s["cov_flagged"] for s in v.values()]),
        np.mean([s["normal_flag"] for s in v.values()])))
print("\nattacks whose coverage differs between doc and empty (p0 > %.2f: window not flagged, set = every unit):" % ALPHA)
for r in rows_csv:
    print("  L=%(L)d %(attack)s culprit %(culprit)s | doc %(doc_covered)s p0 %(doc_p0)s C=[%(doc_C)s] | "
          "empty %(empty_covered)s p0 %(empty_p0)s C=[%(empty_C)s]" % r)
with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["L", "attack", "culprit", "doc_covered", "empty_covered", "doc_p0", "empty_p0",
                                      "doc_C", "empty_C"])
    w.writeheader()
    w.writerows(rows_csv)
json.dump(summary, open(os.path.splitext(OUT_CSV)[0] + "_summary.json", "w"), indent=1)
