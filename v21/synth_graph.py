"""v21: synthetic incidents with the true graph, no graph, and a graph picked from normal data (read-only use of synth).

Same design as synth.exp_graph (seeds 700-709, d = 30, L = 10, linear-Gaussian, 200 incidents per seed, fitted
linear models, support rule): the scorer uses
  true     the true parents;
  empty    no parents (own lag only);
  learned  parents picked on normal data only: starting from no parents, synth.agent_screen greedily adds the earlier
           component (in the process order) that lowers held-out loss on D_opt by more than 1%, as the paper's
           screening repair does; the order is the only structural knowledge it uses.
Reports coverage, mean size, empty share, the share of incidents where (A2) holds for the graph used, and the
flagged share (p_{-empty} <= alpha) with coverage on flagged incidents (v18d).
Usage: python3 -I synth_graph.py CODE_DIR OUT.json [n_seeds]
"""
import json
import sys
import time

import numpy as np

CODE, OUT = sys.argv[1], sys.argv[2]
N_SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
sys.path.insert(0, CODE)
import synth  # noqa: E402

d, L, ALPHA = 30, 10, synth.ALPHA
variants = ("true", "empty", "learned")
acc = {v: dict(cov=[], size=[], empty=[], a2=[], flag=[]) for v in variants}
edge_stats = []
t0 = time.time()
for seed in range(N_SEEDS):
    rng = np.random.default_rng(700 + seed)
    sysm = synth.make_system(d, rng)
    X = synth.simulate_lin_fast(sysm, 200 + 3000 + 1000 + 4000, rng)[200:]
    X_tr, X_opt, X_cal = X[:3000], X[3000:4000], X[4000:]
    P_true = sysm["parents"]
    G_empty = [[] for _ in range(d)]
    G_learn, _ = synth.agent_screen(X_tr, X_opt, G_empty)
    true_e = {(p, j) for j in range(d) for p in P_true[j]}
    learn_e = {(p, j) for j in range(d) for p in G_learn[j]}
    edge_stats.append(dict(true=len(true_e), learned=len(learn_e), shared=len(true_e & learn_e)))
    graphs = {"true": P_true, "empty": G_empty, "learned": G_learn}
    scorers = {k: synth.Scorer(sysm, X_tr, X_cal, g, "lin", L) for k, g in graphs.items()}
    for _ in range(200):
        ivs = synth.random_incident(sysm, rng, L)
        pre, win = synth.run_incident(sysm, rng, L, "lin", "gauss", 0.0, ivs)
        r = ivs[0]["root"]
        for k, sc in scorers.items():
            pc, _ = sc.window(pre, win)
            S = set(np.where(synth.alibi_pvalues_singletons(sc.P_cal, pc) > ALPHA)[0].tolist())
            acc[k]["cov"].append(r in S)
            acc[k]["size"].append(len(S))
            acc[k]["empty"].append(len(S) == 0)
            acc[k]["a2"].append(synth.a2_holds(P_true, graphs[k], [r]))
            p0 = (1 + (sc.P_cal.min(axis=1) <= pc.min()).sum()) / (sc.P_cal.shape[0] + 1)   # p_{-empty}(W)
            acc[k]["flag"].append(bool(p0 <= ALPHA))
    print("seed %d done %.0fs" % (seed, time.time() - t0), flush=True)
res = dict(variants={k: dict(cov=float(np.mean(v["cov"])), size=float(np.mean(v["size"])),
                             size_ne=float(np.mean([s for s in v["size"] if s > 0])) if any(v["size"]) else 0.0,
                             empty=float(np.mean(v["empty"])), a2_holds=float(np.mean(v["a2"])),
                             cov_a2_holds=float(np.mean([c for c, a in zip(v["cov"], v["a2"]) if a]))
                             if any(v["a2"]) else None,
                             cov_a2_fails=float(np.mean([c for c, a in zip(v["cov"], v["a2"]) if not a]))
                             if not all(v["a2"]) else None,
                             flagged=float(np.mean(v["flag"])),
                             cov_flagged=float(np.mean([c for c, f in zip(v["cov"], v["flag"]) if f]))
                             if any(v["flag"]) else None)
                     for k, v in acc.items()},
           edges=dict(true=float(np.mean([e["true"] for e in edge_stats])),
                      learned=float(np.mean([e["learned"] for e in edge_stats])),
                      shared=float(np.mean([e["shared"] for e in edge_stats]))),
           n_incidents=len(acc["true"]["cov"]))
print(json.dumps(res, indent=1))
json.dump(res, open(OUT, "w"), indent=1)
