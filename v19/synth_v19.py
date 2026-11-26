"""v19: per-incident records of the synthetic main experiment, for per-incident analyses.

Exactly the incidents of synth.py's main experiment and of v14/bonferroni_synth.py (same seeds and draw order: the
200 labeled incidents that evaluate() draws first, then the 200 test incidents, per setting and seed). For each it
stores the stage-1 p-values with the paper's parametric laws (support rule on test windows), the same p-values
rank-calibrated against 3,991 overlapping reference windows of a separate normal run of 4,000 steps (a second, fresh
simulation from its own seed, so the incident draws are unchanged), the calibration windows' p-values in both forms,
and the culprit's rank under the graph-pivotal ranking (unmasked scores, as the paper's baseline). Nothing is
evaluated here; v19/synth_v19_analyze.py reads the records.

Usage: CULPRIT_OFFICIAL=0 python3 -I synth_v19.py CODE_DIR OUT.npz [n_seeds]
"""
import os
import sys
import time

import numpy as np

CODE, OUT = sys.argv[1], sys.argv[2]
N_SEEDS = int(sys.argv[3]) if len(sys.argv) > 3 else 10
sys.path.insert(0, CODE)
os.environ.setdefault("CULPRIT_OFFICIAL", "0")
import synth  # noqa: E402
from culprit_core import window_pvalues_pred, t_minus_set  # noqa: E402

L = 10
N_REF = 4000
settings = [("well-specified", "lin", "gauss", 0.0), ("saturating", "sat", "gauss", 0.0),
            ("heavy tails t(3)", "lin", "t3", 0.0), ("autocorrelated noise", "lin", "gauss", 0.5)]
rec = {}
t0 = time.time()
for si, (name, gk, nz, rho) in enumerate(settings):
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(100 + seed)
        sysm = synth.make_system(30, rng)
        X = synth.simulate(sysm, 200 + 3000 + 4000, rng, gk, nz, rho)[200:]
        X_tr, X_cal = X[:3000], X[3000:]
        pick = synth.pick_model_class(X_tr, sysm["parents"])
        robust = False
        if name == "heavy tails t(3)":
            robust = synth.pick_statistic(X_tr, sysm["parents"], pick)[0] == "robust"
        scorer = synth.Scorer(sysm, X_tr, X_cal, sysm["parents"], pick, L, robust=robust)
        # reference windows for rank-calibrated stage 1: a separate normal run (own seed), overlapping windows
        rrng = np.random.default_rng(90000 + 1000 * si + seed)
        X_ref = synth.simulate(sysm, 200 + N_REF + 1, rrng, gk, nz, rho)[200:]
        P_ref = np.stack([window_pvalues_pred(X_ref[s0:s0 + L], sysm["parents"], scorer.models, pick,
                                              x_init=X_ref[s0 - 1], stat="both", var="mahal", rob=scorer.rob)
                          for s0 in range(1, X_ref.shape[0] - L + 1)])
        P_ref_sorted = np.sort(P_ref, axis=0)
        n_ref = P_ref.shape[0]

        def rank_cal(P):
            P = np.atleast_2d(P)
            cnt = np.stack([np.searchsorted(P_ref_sorted[:, j], P[:, j], side="right") for j in range(P.shape[1])],
                           axis=1)
            return (1 + cnt) / (n_ref + 1)

        erng = np.random.default_rng(5000 + seed)
        lab = dict(kind=[], root=[], rank_c=[], T=[], T_rank=[])
        for _ in range(200):                     # the labeled incidents evaluate() draws first
            ivs = synth.random_incident(sysm, erng, L)
            r = ivs[0]["root"]
            pre, win = synth.run_incident(sysm, erng, L, gk, nz, rho, ivs)
            pc, _ = scorer.window(pre, win)
            pcu = scorer.last_unmasked if scorer.last_unmasked is not None else pc
            lab["kind"].append(ivs[0]["kind"])
            lab["root"].append(r)
            lab["rank_c"].append(synth.rank_of(pcu, r))
            lab["T"].append(t_minus_set(pc, [r]))
            lab["T_rank"].append(t_minus_set(rank_cal(pc)[0], [r]))
        test = dict(kind=[], root=[], rank_c=[], pc=[], pc_rank=[])
        for _ in range(200):
            ivs = synth.random_incident(sysm, erng, L)
            r = ivs[0]["root"]
            pre, win = synth.run_incident(sysm, erng, L, gk, nz, rho, ivs)
            pc, _ = scorer.window(pre, win)
            pcu = scorer.last_unmasked if scorer.last_unmasked is not None else pc
            test["kind"].append(ivs[0]["kind"])
            test["root"].append(r)
            test["rank_c"].append(synth.rank_of(pcu, r))
            test["pc"].append(pc)
            test["pc_rank"].append(rank_cal(pc)[0])
        key = "%d_%d" % (si, seed)
        rec[key + "_P_cal"] = scorer.P_cal
        rec[key + "_P_cal_rank"] = rank_cal(scorer.P_cal)
        for k, v in lab.items():
            rec[key + "_lab_" + k] = np.array(v)
        for k, v in test.items():
            rec[key + "_test_" + k] = np.array(v)
        print("%-22s seed %d  n_ref %d  P_cal %s  %.0fs" % (name, seed, n_ref, scorer.P_cal.shape, time.time() - t0),
              flush=True)
rec["settings"] = np.array([s[0] for s in settings])
rec["n_seeds"] = np.array(N_SEEDS)
np.savez_compressed(OUT, **rec)
print("wrote", OUT)
