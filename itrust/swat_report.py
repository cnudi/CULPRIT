"""Per-attack report of a SWaT (or WADI) result file.  Usage: python3 -I swat_report.py RESULT.json [...]"""
import json
import sys

for path in sys.argv[1:]:
    r = json.load(open(path))
    print("==", path, "L=%s cal=%s alarm=%s n_cal=%s" % (r["L"], r["cal"], r["alarm"], r["n_cal"]))
    for k in ("culprit_single", "culprit_pair", "culprit_inc", "graph_residual_bh", "per_node_bh", "rank_graph",
              "rank_marginal", "rank_circa", "rank_baro", "circa_tau", "khat_single", "khat_double",
              "normal_test_windows", "alarm", "false_alarm_windows"):
        if k in r:
            v = r[k]
            if isinstance(v, dict):
                v = {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if a not in ("delays",)}
            print("  %-20s %s" % (k, v))
    print("  %-4s %-14s %-8s %-5s %-20s %-4s %-9s %-10s %s" % ("id", "onset", "truth", "dur", "C", "k^", "p0",
                                                              "offender", "masked"))
    for a in r["by_attack"]:
        ok = all(c in a["C"] for c in a["ctrls"]) if a["n_roots"] == 1 else \
            tuple(sorted(a["ctrls"])) in {tuple(sorted(x)) for x in a["S2"]}
        print("  %-4s %-14s %-8s %5d %-20s %-4d %-9.3g %-10s %s %s" % (
            a["id"], a["onset"], "+".join(a["ctrls"]), a["duration"], ",".join(a["C"]) or "-", a["khat"],
            a.get("p0", float("nan")), ",".join(a["offender"].values()), ("OK " if ok else "MISS"),
            " ".join(a["masked"][:6])))
