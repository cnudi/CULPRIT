"""E2 (v17): confirmed culprits M and simultaneous bounds (Proposition 1) on multi-root incidents.

Incidents with 1, 2 or 3 roots (random types), d = 30, L = 10, n = 200 calibration windows, k = 2, support rule on,
known mechanisms (Theorem 1's setting) and fitted models. Reported per footprint size:
  fwer_M        P(M not a subset of A*)   -- Proposition 1: at most alpha for any footprint size
  power_M       E|M & A*| / |A*|, and P(M = A*)
  cov_S         P(A* in S_alpha)          -- Theorem 1 (|A*| <= k)
  khat_valid    P(k_hat <= |A*|)          -- the lower bound on the number of broken mechanisms
  simult_fail   P(some R violates |A* & R| >= min_{S in S_alpha} |S & R|), checked over R = each component's
                descendants-with-itself and R = V (it can fail only when A* is not in S_alpha)

Usage: python3 -I multiroot.py CODE_DIR OUT.json [seeds] [n_test]
"""
import itertools
import json
import sys
import time

import numpy as np

CODE, OUT = sys.argv[1], sys.argv[2]
SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
N_TEST = int(sys.argv[4]) if len(sys.argv) > 4 else 200
sys.path.insert(0, CODE)
import synth                                                                                 # noqa: E402
from culprit_core import alibi_pvalues_pairs, alibi_pvalues_singletons, must_include       # noqa: E402

ALPHA, D, L = 0.1, 30, 10
allp = np.array(list(itertools.combinations(range(D), 2)))
res = dict(alpha=ALPHA, d=D, L=L, k=2, rows=[])
t0 = time.time()
for models_kind in ("known", "fitted"):
    stats = {m: [] for m in (1, 2, 3)}
    for seed in range(SEEDS):
        rng = np.random.default_rng(4400 + seed)
        sysm = synth.make_system(D, rng)
        X = synth.simulate_lin_fast(sysm, 200 + 3000 + 4000, rng)[200:]
        models = synth.oracle_models(sysm) if models_kind == "known" else None
        sc = synth.Scorer(sysm, X[:3000], X[3000:], sysm["parents"], "lin", L, models=models, support=True)
        P_cal = sc.P_cal
        t_empty = P_cal.min(axis=1)
        regions = [frozenset({j} | synth.descendants(sysm["parents"], j)) for j in range(D)] + [frozenset(range(D))]
        trng = np.random.default_rng(8800 + seed)
        for m in (1, 2, 3):
            for _ in range(N_TEST):
                ivs = synth.random_incident(sysm, trng, L, n_roots=m)
                pre, win = synth.run_incident(sysm, trng, L, "lin", "gauss", 0.0, ivs)
                pc, _ = sc.window(pre, win)
                A = frozenset(iv["root"] for iv in ivs)
                p0 = (1 + (t_empty <= pc.min()).sum()) / (len(t_empty) + 1)
                C = set(np.where(alibi_pvalues_singletons(P_cal, pc) > ALPHA)[0].tolist())
                p2 = alibi_pvalues_pairs(P_cal, pc, allp)
                S2 = [frozenset(x) for x, pv in zip(allp.tolist(), p2) if pv > ALPHA]
                M = set(must_include(pc, P_cal, ALPHA).tolist())
                Sacc = ([frozenset()] if p0 > ALPHA else []) + [frozenset({i}) for i in C] + S2
                khat = 0 if p0 > ALPHA else (1 if C else (2 if S2 else 3))
                if Sacc:
                    fail = any(len(A & R) < min(len(S & R) for S in Sacc) for R in regions)
                else:
                    fail = False                                  # no footprint of size <= k accepted: bound k+1
                stats[m].append(dict(fwer=not M <= A, hitM=len(M & A) / len(A), exactM=M == A,
                                     covS=(A in Sacc) if m <= 2 else None, khat_ok=khat <= m,
                                     simult_fail=fail, sizeM=len(M), khat=khat,
                                     covC=(next(iter(A)) in C) if m == 1 else None))
    for m, v in stats.items():
        row = dict(models=models_kind, roots=m, n=len(v), fwer_M=float(np.mean([x["fwer"] for x in v])),
                   power_M=float(np.mean([x["hitM"] for x in v])), exact_M=float(np.mean([x["exactM"] for x in v])),
                   size_M=float(np.mean([x["sizeM"] for x in v])),
                   cov_S=float(np.mean([x["covS"] for x in v])) if m <= 2 else None,
                   khat_valid=float(np.mean([x["khat_ok"] for x in v])),
                   khat_dist={k: float(np.mean([x["khat"] == k for x in v])) for k in range(4)},
                   simult_fail=float(np.mean([x["simult_fail"] for x in v])),
                   cov_C=float(np.mean([x["covC"] for x in v])) if m == 1 else None)
        res["rows"].append(row)
        print(models_kind, m, {k: (round(x, 3) if isinstance(x, float) else x) for k, x in row.items()
                               if k not in ("models", "roots", "khat_dist")}, "%.0fs" % (time.time() - t0), flush=True)
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
