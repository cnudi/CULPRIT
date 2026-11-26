"""v16 sensitivity to the level alpha on the synthetic benchmark (no change to synth.py; its ALPHA is set here).

Usage: CULPRIT_OFFICIAL=0 python3 -I alpha_synth.py CODE_DIR OUT.json [n_seeds]

For alpha = 0.05, 0.1 and 0.2, the four settings of the main experiment run as in synth.exp_main, with the model
class picked on normal data ("agent"), the same seeds and the same draw order; alpha = 0.1 reproduces
synth_main.json. Recorded per setting: CULPRIT's coverage, its worst incident type, mean set size, empty share and
singleton share.
"""
import json
import os
import sys

import numpy as np

CODE, OUT = sys.argv[1], sys.argv[2]
N_SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
sys.path.insert(0, os.path.abspath(CODE))
os.environ.setdefault("CULPRIT_OFFICIAL", "0")
import synth  # noqa: E402

SETTINGS = [("well-specified", "lin", "gauss", 0.0), ("saturating", "sat", "gauss", 0.0),
            ("heavy tails t(3)", "lin", "t3", 0.0), ("autocorrelated noise", "lin", "gauss", 0.5)]


def run(gk, nz, rho):
    agg = []
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(100 + seed)
        sysm = synth.make_system(30, rng)
        X = synth.simulate(sysm, 200 + 3000 + 4000, rng, gk, nz, rho)[200:]
        X_tr, X_cal = X[:3000], X[3000:]
        pick = synth.pick_model_class(X_tr, sysm["parents"])
        agg.append(synth.evaluate(sysm, synth.Scorer(sysm, X_tr, X_cal, sysm["parents"], pick, 10),
                                  np.random.default_rng(5000 + seed), 10, gk, nz, rho, n_lab=200, n_test=200,
                                  official=False))
    m = synth.merge_runs(agg)
    c = m["culprit"]
    return dict(cov=c["cov"], size=c["size"], empty=c["empty"], singleton=c.get("singleton"),
                worst_type=min(m["cov_by_kind"]["culprit"].values()))


res = dict(n_seeds=N_SEEDS, alpha={})
for a in (0.05, 0.1, 0.2):
    synth.ALPHA = a
    res["alpha"][str(a)] = {}
    for name, gk, nz, rho in SETTINGS:
        res["alpha"][str(a)][name] = run(gk, nz, rho)
        print("alpha=%g %s" % (a, name), res["alpha"][str(a)][name], flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
print("DONE", flush=True)
