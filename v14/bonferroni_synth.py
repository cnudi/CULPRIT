"""v14 ablation: joint calibration of the alibi statistic (CULPRIT) versus a Bonferroni correction, on exactly the
test incidents of synth.py's main experiment (same seeds and draw order; the 200 labeled incidents that evaluate()
draws first are drawn and discarded so that the test incidents coincide). Read-only on results; writes OUT.

Usage: CULPRIT_OFFICIAL=0 python3 -I bonferroni_synth.py CODE_DIR OUT.json [n_seeds]"""
import json
import os
import sys

import numpy as np

CODE, OUT = sys.argv[1], sys.argv[2]
N_SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
sys.path.insert(0, CODE)
os.environ.setdefault("CULPRIT_OFFICIAL", "0")
import synth  # noqa: E402
from culprit_core import alibi_pvalues_singletons  # noqa: E402

ALPHA = synth.ALPHA
settings = [("well-specified", "lin", "gauss", 0.0), ("saturating", "sat", "gauss", 0.0),
            ("heavy tails t(3)", "lin", "t3", 0.0), ("autocorrelated noise", "lin", "gauss", 0.5)]
out = {}
for name, gk, nz, rho in settings:
    rows = {"joint": [], "bonferroni": []}
    kinds = []
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(100 + seed)
        sysm = synth.make_system(30, rng)
        X = synth.simulate(sysm, 200 + 3000 + 4000, rng, gk, nz, rho)[200:]
        X_tr, X_cal = X[:3000], X[3000:]
        pick = synth.pick_model_class(X_tr, sysm["parents"])
        robust = False
        if name == "heavy tails t(3)":          # as in the paper: the tails run, where the agent picks clipped statistics
            robust = synth.pick_statistic(X_tr, sysm["parents"], pick)[0] == "robust"
        scorer = synth.Scorer(sysm, X_tr, X_cal, sysm["parents"], pick, 10, robust=robust)
        d = sysm["d"]
        erng = np.random.default_rng(5000 + seed)
        for _ in range(200):                     # labeled incidents drawn first by evaluate(): discard
            ivs = synth.random_incident(sysm, erng, 10)
            synth.run_incident(sysm, erng, 10, gk, nz, rho, ivs)
        for _ in range(200):
            ivs = synth.random_incident(sysm, erng, 10)
            r, kind = ivs[0]["root"], ivs[0]["kind"]
            pre, win = synth.run_incident(sysm, erng, 10, gk, nz, rho, ivs)
            pc, _ = scorer.window(pre, win)
            C = set(np.where(alibi_pvalues_singletons(scorer.P_cal, pc) > ALPHA)[0].tolist())
            o = np.sort(pc)
            T = np.where(pc == o[0], o[1], o[0])           # smallest stage-1 p-value outside each candidate
            Cb = set(np.where(np.minimum(1.0, (d - 1) * T) > ALPHA)[0].tolist())
            for key, S in (("joint", C), ("bonferroni", Cb)):
                rows[key].append((r in S, len(S), len(S) == 0, len(S) == 1, len(S) == d))
            kinds.append(kind)
    out[name] = {}
    for key, v in rows.items():
        a = np.array(v, dtype=float)
        ne = a[:, 2] == 0
        by_kind = {k: float(a[np.array(kinds) == k, 0].mean()) for k in sorted(set(kinds))}
        out[name][key] = dict(n=len(a), cov=a[:, 0].mean(), size=a[:, 1].mean(), size_nonempty=a[ne, 1].mean(),
                              empty=a[:, 2].mean(), singleton=a[:, 3].mean(), all=a[:, 4].mean(), by_kind=by_kind)
        print("%-22s %-10s cov %.3f size %.2f non-empty %.2f empty %.3f single %.3f all %.3f min-kind %.3f" % (
            name, key, a[:, 0].mean(), a[:, 1].mean(), a[ne, 1].mean(), a[:, 2].mean(), a[:, 3].mean(), a[:, 4].mean(),
            min(by_kind.values())), flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
