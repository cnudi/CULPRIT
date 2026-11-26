"""v19: coverage-size frontiers over alpha, joint calibration vs Bonferroni, on real data (stored runs, read-only).

Both use the same rank-calibrated stage-1 p-values pi_j of the stored runs. Joint: C = {u : p_{-u} > alpha} with the
per-unit alibi p-values stored by the v18b runs (SWaT, WADI, RE1-OB; equal to the stored sets at alpha = 0.1) or, for
HAI, the stored runs at alpha = 0.05, 0.1, 0.2. Bonferroni: C = {u : min(1, m_u T_{-u}) > alpha}, m_u signals outside
u, from the stored T_{-u}. Each point is the mean over the 10, 30 and 60 s windows of single-root coverage and of
E|C| (empty sets count 0).
Usage: python3 -I frontier_real.py RESULTS_DIR CODE_DIR OUT.json
"""
import json
import os
import sys

import numpy as np

RES, CODE, OUT = sys.argv[1:4]
sys.path.insert(0, os.path.join(CODE, "itrust"))
from swat_spec import STAGES  # noqa: E402

LS = (10, 30, 60)
GRID = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)
SIZES = {"hai": {"P1-main": 21, "P1-heat": 12, "P2-rotor": 12, "P3": 5, "P4-STM": 4, "P4-HTM": 4, "P4-grid": 1},
         "swat": {u: len(ps) for u, ps in STAGES.items()},
         "wadi": {"P1": 20, "P2-supply": 25, "P2-consumers": 55, "P2A": 4, "P2B": 4, "P3": 15}}
FULL = {"hai": "hai2007_L%d_unit_v9.json", "swat": "swat/swat_L%d_v9.json", "wadi": "wadi/wadi_L%d_v9.json",
        "re1ob": "rcaeval/re1ob_L%d.json"}
DUMP = {"swat": "v18b/itrust/swat_L%d_base.json", "wadi": "v18b/itrust/wadi_L%d_base.json",
        "re1ob": "v18b/re1ob/ob_L%d_base.json"}
HAI_A = {0.05: "hai2007_L%d_unit_v16_alpha0.05.json", 0.1: "hai2007_L%d_unit_v9.json",
         0.2: "hai2007_L%d_unit_v16_alpha0.2.json"}


def load(p):
    return json.load(open(os.path.join(RES, p)))


def ob_sizes(x):
    units = {}
    for p in x["points"]:
        u = p.split("_")[0].replace("-db", "")
        units[u] = units.get(u, 0) + 1
    return units


def point(recs, sets):
    one = [(r, s) for r, s in zip(recs, sets) if r.get("n_roots") == 1]
    cov = np.mean([r["ctrls"][0] in s for r, s in one])
    sz = np.array([len(s) for _, s in one])
    return float(cov), float(sz.mean()), float((sz == 0).mean())


res = {}
for ds in FULL:
    res[ds] = {"joint": {}, "bonferroni": {}}
    for a in GRID:
        pj, pb = [], []
        for L in LS:
            x = load(FULL[ds] % L)
            sizes = SIZES.get(ds) or ob_sizes(x)
            d = sum(sizes.values())
            recs = x["by_attack"]
            sets_b = [[u for u in sizes if u in r.get("T", {}) and min(1.0, (d - sizes[u]) * r["T"][u]) > a]
                      for r in recs]
            pb.append(point(recs, sets_b))
            if ds == "hai":
                if a in HAI_A:
                    y = load(HAI_A[a] % L)
                    pj.append(point(y["by_attack"], [r["C"] for r in y["by_attack"]]))
            else:
                y = load(DUMP[ds] % L)
                pj.append(point(y["by_attack"], [[u for u, p in r["alibi_p"].items() if p > a]
                                                 for r in y["by_attack"]]))
        res[ds]["bonferroni"][a] = [float(np.mean([p[i] for p in pb])) for i in range(3)]
        if len(pj) == len(LS):
            res[ds]["joint"][a] = [float(np.mean([p[i] for p in pj])) for i in range(3)]


def interp_cov(front, size):
    """coverage of the joint frontier at a given E|C| (linear in E|C| between grid points)."""
    pts = sorted((v[1], v[0]) for v in front.values())
    xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    if size < xs[0] or size > xs[-1]:
        return None
    return float(np.interp(size, xs, ys))


for ds in res:
    res[ds]["joint_at_bonf_size"] = {a: interp_cov(res[ds]["joint"], v[1]) for a, v in res[ds]["bonferroni"].items()}
json.dump(res, open(OUT, "w"), indent=1)
for ds in res:
    print("==", ds)
    for a in GRID:
        j = res[ds]["joint"].get(a)
        b = res[ds]["bonferroni"][a]
        print("  a=%.2f  joint %s   bonf cov %.3f E|C| %.2f empty %.2f   joint cov at bonf size %s" % (
            a, "cov %.3f E|C| %.2f empty %.2f" % tuple(j) if j else "      --            ", *b,
            "%.3f" % res[ds]["joint_at_bonf_size"][a] if res[ds]["joint_at_bonf_size"][a] is not None else "--"))
print("wrote", OUT)
