"""v18b: real-data ablations of CULPRIT (Table "ablation"), from stored runs only (read-only).

For HAI 20.07 (held-out), SWaT, WADI and RE1-OB, each number is the mean over the three windows (10, 30, 60 s) of a
single-root statistic, as in the main table: coverage (the culprit is in C), mean non-empty |C|, empty share, and the
share of normal check windows flagged (empty set rejected).
  full        the stored runs (HAI v9, SWaT v9, WADI v9, RE1-OB v15)
  no rule     the same runs scored without the support rule (HAI v13; SWaT, WADI and RE1-OB v18b)
  Bonferroni  unit u is kept if min(1, m_u T_{-u}) > alpha, m_u = number of signals outside u (as v14/bonferroni_real.py),
              from the stored T values; the check-window flag uses min(1, d T_empty)
  alpha 0.05, 0.2   HAI: the v16 runs at that alpha; SWaT, WADI and RE1-OB: C = {u : p_{-u} > alpha} from the per-unit
              alibi p-values stored by the v18b runs (the sets at alpha = 0.1 equal the stored runs')
Usage: python3 -I ablation_real.py CODE_DIR RESULTS_DIR OB_V18B_DIR OUT.json
"""
import json
import os
import sys

import numpy as np

CODE, RES, OBD, OUT = sys.argv[1:5]
LS = (10, 30, 60)
ALPHA = 0.1
sys.path.insert(0, os.path.join(CODE, "itrust"))
from swat_spec import STAGES  # noqa: E402

SIZES = {"hai": {"P1-main": 21, "P1-heat": 12, "P2-rotor": 12, "P3": 5, "P4-STM": 4, "P4-HTM": 4, "P4-grid": 1},
         "swat": {u: len(ps) for u, ps in dict(STAGES).items()},
         "wadi": {"P1": 20, "P2-supply": 25, "P2-consumers": 55, "P2A": 4, "P2B": 4, "P3": 15}}


def load(p):
    p = os.path.join(RES, p) if not os.path.isabs(p) else p
    return json.load(open(p)) if os.path.exists(p) else None


FILES = {
    "hai": {"full": "hai2007_L%d_unit_v9.json", "norule": "hai2007_L%d_unit_v13_nosupport.json",
            "a0.05": "hai2007_L%d_unit_v16_alpha0.05.json", "a0.2": "hai2007_L%d_unit_v16_alpha0.2.json"},
    "swat": {"full": "swat/swat_L%d_v9.json", "norule": "v18b/itrust/swat_L%d_nosupport.json",
             "dump": "v18b/itrust/swat_L%d_base.json"},
    "wadi": {"full": "wadi/wadi_L%d_v9.json", "norule": "v18b/itrust/wadi_L%d_nosupport.json",
             "dump": "v18b/itrust/wadi_L%d_base.json"},
    "re1ob": {"full": "rcaeval/re1ob_L%d.json", "norule": os.path.join(OBD, "ob_L%d_nosupport.json"),
              "dump": os.path.join(OBD, "ob_L%d_base.json")},
}


def ob_sizes(x):
    units = {}
    for p in x["points"]:
        u = p.split("_")[0].replace("-db", "")
        units[u] = units.get(u, 0) + 1
    return units


def stats(recs, sets, flags):
    one = [(r, s) for r, s in zip(recs, sets) if r.get("n_roots") == 1]
    cov = float(np.mean([r["ctrls"][0] in s for r, s in one]))
    sz = np.array([len(s) for _, s in one])
    nonempty = float(sz[sz > 0].mean()) if (sz > 0).any() else float("nan")
    return dict(cov=cov, size=nonempty, empty=float((sz == 0).mean()), flag=float(np.mean(flags)) if flags else None)


out = {}
for ds, fl in FILES.items():
    out[ds] = {}
    for var in ("full", "norule", "bonferroni", "a0.05", "a0.2"):
        per = []
        for L in LS:
            if var in ("full", "norule"):
                x = load(fl[var] % L)
                if x is None:
                    break
                recs = x["by_attack"]
                sets = [r.get("C", []) for r in recs]
                flags = [x["normal_test_windows"]["reject_empty_rate"]]
            elif var == "bonferroni":
                x = load(fl["full"] % L)
                sizes = SIZES.get(ds) or ob_sizes(x)
                d = sum(sizes.values())
                recs = x["by_attack"]
                sets = [[u for u in sizes if u in r.get("T", {}) and min(1.0, (d - sizes[u]) * r["T"][u]) > ALPHA]
                        if "T" in r else [] for r in recs]
                flags = []
            else:
                a = float(var[1:])
                if "a0.05" in fl:
                    x = load(fl[var] % L)
                    if x is None:
                        break
                    recs = x["by_attack"]
                    sets = [r.get("C", []) for r in recs]
                    flags = [x["normal_test_windows"]["reject_empty_rate"]]
                else:
                    x = load(fl["dump"] % L)
                    if x is None:
                        break
                    recs = x["by_attack"]
                    sets = [[u for u, p in r["alibi_p"].items() if p > a] if "alibi_p" in r else [] for r in recs]
                    flags = [float(np.mean(np.array(x["null_p0"]) <= a))]
            per.append(stats(recs, sets, flags))
        if len(per) == len(LS):
            out[ds][var] = {k: (float(np.mean([p[k] for p in per])) if per[0][k] is not None else None) for k in per[0]}
json.dump(out, open(OUT, "w"), indent=1)
print("%-11s" % "", "  ".join("%-22s" % ds for ds in out))
for var in ("full", "norule", "bonferroni", "a0.05", "a0.2"):
    row = []
    for ds in out:
        v = out[ds].get(var)
        row.append("%-22s" % ("cov %.2f |C| %.1f e%.2f f%s" % (v["cov"], v["size"], v["empty"],
                                                            "%.2f" % v["flag"] if v["flag"] is not None else "-")
                              if v else "(pending)"))
    print("%-11s" % var, "  ".join(row))
print("wrote", OUT)
