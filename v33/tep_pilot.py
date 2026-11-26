"""v33 pilot (not a result for the paper): CULPRIT on the classic Tennessee Eastman files (Chiang, Russell, Braatz;
one run per fault, 3-minute samples, fault from sample 161 of each d<ff>_te.dat). Normal data are only 1460 samples,
so calibration is coarse. The graph below is a quick engineering sketch from the flowsheet and the control loops, made
for this feasibility check; a paper would take the graph from a published source.
Usage: python3 -I tep_pilot.py CODE_DIR DATA_DIR [L]
"""
import sys

import numpy as np

CODE, DATA = sys.argv[1], sys.argv[2]
L = int(sys.argv[3]) if len(sys.argv) > 3 else 10
sys.path.insert(0, CODE)
import synth  # noqa: E402

M = lambda i: i - 1            # XMEAS(i) -> column
V = lambda i: 40 + i           # XMV(i)   -> column
E = {}                         # child -> parents


def add(child, *parents):
    E.setdefault(child, []).extend(parents)


for v, m in ((1, 2), (2, 3), (3, 1), (4, 4)):
    add(M(m), V(v))                                             # feed valves -> feed flows
add(M(6), M(1), M(2), M(3), M(4), M(5))                         # reactor feed rate
for k in range(23, 29):
    add(M(k), M(1), M(2), M(3), M(4), M(5), M(k + 6))           # reactor feed analysis <- feeds, recycle, purge analysis
add(M(7), M(6), M(9), M(10), M(13))                             # reactor pressure
add(M(8), M(6), M(9), M(2), M(3))                               # reactor level
add(M(9), V(10), M(6), M(21))                                   # reactor temperature
add(M(21), V(10), M(9))                                         # reactor cooling water outlet temperature
add(V(10), M(9))                                                # temperature loop
add(M(11), V(11), M(9), M(22))                                  # separator temperature
add(M(22), V(11), M(11))                                        # condenser cooling water outlet temperature
add(V(11), M(11))
add(M(12), V(7), M(11), M(14))                                  # separator level
add(M(13), M(7), M(11), M(10), M(5))                            # separator pressure
add(M(14), V(7), M(12))                                         # separator underflow
add(V(7), M(12))
add(M(5), V(5), M(13), M(20))                                   # recycle flow
add(M(10), V(6), M(13))                                         # purge rate
add(M(20), M(5), V(5), M(13))                                   # compressor work
add(V(6), M(7))
add(V(5), M(20))
for k in range(29, 37):
    add(M(k), M(9), M(11), *[M(j) for j in range(23, 29)])      # purge analysis <- reactor feed analysis, temperatures
add(M(15), M(14), V(8), M(17))                                  # stripper level
add(M(16), M(13), M(7))                                         # stripper pressure
add(M(17), V(8), M(15))                                         # stripper underflow
add(M(18), M(19), V(9), M(14), M(4))                            # stripper temperature
add(M(19), V(9))                                                # steam flow
add(V(8), M(15))
add(V(9), M(18))
for k in range(37, 42):
    add(M(k), M(18), M(14), M(11), M(9))                        # product analysis
UNITS = {"feed": [M(1), M(2), M(3), M(4), V(1), V(2), V(3), V(4)],
         "reactor": [M(6), M(7), M(8), M(9), M(21), V(10)] + [M(k) for k in range(23, 29)],
         "separator": [M(11), M(12), M(13), M(14), M(22), V(7), V(11)],
         "recycle": [M(5), M(10), M(20), V(5), V(6)] + [M(k) for k in range(29, 37)],
         "stripper": [M(15), M(16), M(17), M(18), M(19), V(8), V(9)] + [M(k) for k in range(37, 42)]}
assert sorted(sum(UNITS.values(), [])) == list(range(52))
CULPRIT = {4: "reactor", 11: "reactor", 13: "reactor", 14: "reactor", 5: "separator", 12: "separator", 15: "separator",
           6: "feed", 7: "feed", 21: "feed", 1: "feed", 2: "feed", 8: "feed", 10: "feed", 3: "feed", 9: "feed"}
MEASURED_ENTRY = {4, 5, 6, 7, 11, 12, 13, 14, 15, 21}

X_tr = np.loadtxt(DATA + "/d00_te.dat")
X_cal = np.loadtxt(DATA + "/d00.dat").T
keep = [j for j in range(52) if X_tr[:, j].std() > 1e-9]
parents = [sorted(set(p for p in E.get(j, []) if p in keep)) for j in range(52)]
sc = synth.Scorer(None, X_tr, X_cal, parents, "lin", L, gap=2)
n = sc.P_cal.shape[0]
names = list(UNITS)
out = {u: [j for j in range(52) if j not in UNITS[u] and j in keep] for u in names}
T_cal = {u: np.sort(sc.P_cal[:, out[u]].min(axis=1)) for u in names}
g_cal = np.sort(sc.P_cal[:, keep].min(axis=1))
print("L = %d, %d calibration windows, %d signals (%d constant dropped), %d edges" %
      (L, n, len(keep), 52 - len(keep), sum(map(len, parents))))
rows = []
for f in range(1, 22):
    X = np.loadtxt(DATA + "/d%02d_te.dat" % f)
    pre, win = X[160 - 5:160], X[160:160 + L]
    pc, pm = sc.window(pre, win)
    C = [u for u in names if (1 + np.searchsorted(T_cal[u], pc[out[u]].min(), side="right")) / (n + 1) > synth.ALPHA]
    p0 = (1 + np.searchsorted(g_cal, pc[keep].min(), side="right")) / (n + 1)
    um = {u: float(np.min(pm[[j for j in UNITS[u] if j in keep]])) for u in names}
    top_marg = min(um, key=um.get)
    uc = {u: float(np.min(pc[[j for j in UNITS[u] if j in keep]])) for u in names}
    top_graph = min(uc, key=uc.get)
    r = CULPRIT.get(f)
    rows.append((f, r, C, p0, top_graph, top_marg))
    print("IDV%02d culprit %-9s p0 %.3f  C = %-45s graph-top %-9s marginal-top %s%s" %
          (f, r or "?", p0, ",".join(C) or "(empty)", top_graph, top_marg,
           "" if r is None else ("   HIT" if r in C else "   miss")))
for name, sel in (("measured entry point", MEASURED_ENTRY), ("all labeled", set(CULPRIT))):
    R = [x for x in rows if x[0] in sel]
    cov = np.mean([x[1] in x[2] for x in R]); sz = [len(x[2]) for x in R]
    print("%s: n %d, coverage %.2f, mean size %.2f, empty %d, singleton %d (right %d), flagged %d; top-1 graph %.2f marginal %.2f" %
          (name, len(R), cov, np.mean(sz), sum(s == 0 for s in sz), sum(s == 1 for s in sz),
           sum(len(x[2]) == 1 and x[1] in x[2] for x in R), sum(x[3] <= synth.ALPHA for x in R),
           np.mean([x[4] == x[1] for x in R]), np.mean([x[5] == x[1] for x in R])))
