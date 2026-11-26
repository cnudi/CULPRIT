"""v28: per-candidate calibration (CULPRIT) against one common threshold from the global statistic, on synthetic incidents.

Same design as v21/synth_graph.py (seeds 700-709, d = 30, L = 10, linear-Gaussian, 200 incidents per seed, true graph).
Common threshold: unit u stays if T_{-u}(W) = min_{j != u} pi_j(W) ranks above alpha among the calibration values of
min_j pi_j. It can only add units to the set of CULPRIT.
Usage: python3 -I synth_common.py CODE_DIR OUT.json [n_seeds]
"""
import json
import sys

import numpy as np

CODE, OUT = sys.argv[1], sys.argv[2]
N_SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
sys.path.insert(0, CODE)
import synth  # noqa: E402

d, L, ALPHA = (int(sys.argv[4]) if len(sys.argv) > 4 else 30), 10, synth.ALPHA
acc = {k: dict(cov=[], size=[]) for k in ("culprit", "common")}
same = 0
diffs = []
for seed in range(N_SEEDS):
    rng = np.random.default_rng(700 + seed)
    sysm = synth.make_system(d, rng)
    X = synth.simulate_lin_fast(sysm, 200 + 3000 + 1000 + 4000, rng)[200:]
    sc = synth.Scorer(sysm, X[:3000], X[4000:], sysm["parents"], "lin", L)
    g = np.sort(sc.P_cal.min(axis=1))
    for _ in range(200):
        ivs = synth.random_incident(sysm, rng, L)
        pre, win = synth.run_incident(sysm, rng, L, "lin", "gauss", 0.0, ivs)
        r = ivs[0]["root"]
        pc, _ = sc.window(pre, win)
        S = set(np.where(synth.alibi_pvalues_singletons(sc.P_cal, pc) > ALPHA)[0].tolist())
        T = np.array([np.delete(pc, u).min() for u in range(d)])
        pcom = (1 + np.searchsorted(g, T, side="right")) / (len(g) + 1)
        S2 = set(np.where(pcom > ALPHA)[0].tolist())
        assert S <= S2
        same += S == S2
        if S != S2:
            diffs.append(dict(innocents=len(S2 - S - {r}), culprit=bool(r in S2 and r not in S), common=len(S2), culprit_set=len(S)))
        for k, s in (("culprit", S), ("common", S2)):
            acc[k]["cov"].append(r in s)
            acc[k]["size"].append(len(s))
res = {k: dict(cov=float(np.mean(v["cov"])), size_ne=float(np.mean([s for s in v["size"] if s > 0])),
               empty=float(np.mean([s == 0 for s in v["size"]])), singleton=float(np.mean([s == 1 for s in v["size"]])))
       for k, v in acc.items()}
res["same_sets"] = int(same)
res["n"] = len(acc["culprit"]["cov"])
res["diffs"] = diffs
print(json.dumps(res, indent=1))
json.dump(res, open(OUT, "w"), indent=1)
