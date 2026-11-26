"""v18c: Schkoda & Janzing (S&J, e-BH at alpha = 0.1) on exactly the test incidents of synth.py's main experiment
(same seeds and draw order as v14/bonferroni_synth.py: the 200 labeled incidents that evaluate() draws first are
drawn and discarded). S&J uses no graph and no labels. Writes per-setting coverage of the culprit, coverage by
incident type, mean set size, empty and singleton rates.
Usage: CULPRIT_OFFICIAL=0 python3 -I sj_synth.py CODE_DIR OUT.json [n_seeds]"""
import json
import os
import sys

import numpy as np

CODE, OUT = sys.argv[1], sys.argv[2]
N_SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, "v18c"))
os.environ.setdefault("CULPRIT_OFFICIAL", "0")
import synth  # noqa: E402
from sj import SJ  # noqa: E402

ALPHA = synth.ALPHA
settings = [("well-specified", "lin", "gauss", 0.0), ("saturating", "sat", "gauss", 0.0),
            ("heavy tails t(3)", "lin", "t3", 0.0), ("autocorrelated noise", "lin", "gauss", 0.5)]
out = {}
for name, gk, nz, rho in settings:
    rows, kinds = [], []
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(100 + seed)
        sysm = synth.make_system(30, rng)
        X = synth.simulate(sysm, 200 + 3000 + 4000, rng, gk, nz, rho)[200:]
        X_tr = X[:3000]
        sj = SJ(X_tr, lags=2)
        d = sysm["d"]
        erng = np.random.default_rng(5000 + seed)
        for _ in range(200):                     # labeled incidents drawn first by evaluate(): discard
            ivs = synth.random_incident(sysm, erng, 10)
            synth.run_incident(sysm, erng, 10, gk, nz, rho, ivs)
        for _ in range(200):
            ivs = synth.random_incident(sysm, erng, 10)
            r, kind = ivs[0]["root"], ivs[0]["kind"]
            pre, win = synth.run_incident(sysm, erng, 10, gk, nz, rho, ivs)
            S = set(sj.select(pre, win, ALPHA))
            rows.append((r in S, len(S), len(S) == 0, len(S) == 1, len(S - {r})))
            kinds.append(kind)
    a = np.array(rows, dtype=float)
    k = np.array(kinds)
    ne = a[:, 2] == 0
    out[name] = dict(n=len(a), cov=float(a[:, 0].mean()), size=float(a[:, 1].mean()),
                     size_nonempty=float(a[ne, 1].mean()) if ne.any() else None, empty=float(a[:, 2].mean()),
                     singleton=float(a[:, 3].mean()),
                     false_share=float(np.mean([f / s for f, s in zip(a[:, 4], a[:, 1]) if s > 0])) if ne.any() else 0.0,
                     by_kind={kk: float(a[k == kk, 0].mean()) for kk in sorted(set(kinds))})
    o = out[name]
    print("%-22s cov %.3f size %.2f (non-empty %s) empty %.3f single %.3f FDP %.3f by kind %s" % (
        name, o["cov"], o["size"], "%.2f" % o["size_nonempty"] if o["size_nonempty"] else "-", o["empty"],
        o["singleton"], o["false_share"], {kk: round(v, 3) for kk, v in o["by_kind"].items()}), flush=True)
json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
