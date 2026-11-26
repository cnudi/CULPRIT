"""v15 sensitivity analyses on the synthetic benchmark (no change to synth.py; the Scorer is patched here).

Usage: CULPRIT_OFFICIAL=0 python3 -I sensitivity_synth.py CODE_DIR OUT.json [n_seeds]

* box: the support rule's box is the [q, 1-q] quantile range of each training signal instead of [min, max]
  (q = 0.001, 0.01), in the saturating setting of the main experiment, with the linear model (where the rule
  matters) and with the features picked on normal data;
* ncal: the first n of the 200 calibration windows (n = 25, 50, 100), well-specified and saturating settings.
The incidents replay exp_main's (same seeds and draw order), so q = 0 / n = 200 reproduce synth_main.json.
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

PATCH = dict(q=0.0, n=None)
_init = synth.Scorer.__init__


def _patched(self, sysm, X_tr, X_cal, *a, **k):
    _init(self, sysm, X_tr, X_cal, *a, **k)
    if PATCH["q"] > 0:
        self.lo = np.quantile(X_tr, PATCH["q"], axis=0)
        self.hi = np.quantile(X_tr, 1 - PATCH["q"], axis=0)
    if PATCH["n"] is not None:
        self.P_cal = self.P_cal[:PATCH["n"]]


synth.Scorer.__init__ = _patched
SETTINGS = {"well-specified": ("lin", "gauss", 0.0), "saturating": ("sat", "gauss", 0.0)}


def run(setting, kinds):
    """kinds: 'lin' (forced linear) and/or 'pick' (class picked on normal data), as in synth.exp_main."""
    gk, nz, rho = SETTINGS[setting]
    agg = {k: [] for k in kinds}
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(100 + seed)
        sysm = synth.make_system(30, rng)
        X = synth.simulate(sysm, 200 + 3000 + 4000, rng, gk, nz, rho)[200:]
        X_tr, X_cal = X[:3000], X[3000:]
        pick = synth.pick_model_class(X_tr, sysm["parents"])
        for k in kinds:
            cls = "lin" if k == "lin" else pick
            agg[k].append(synth.evaluate(sysm, synth.Scorer(sysm, X_tr, X_cal, sysm["parents"], cls, 10),
                                         np.random.default_rng(5000 + seed), 10, gk, nz, rho, n_lab=200,
                                         n_test=200, official=False))
    out = {}
    for k in kinds:
        m = synth.merge_runs(agg[k])["culprit"]
        out[k] = dict(cov=m["cov"], size=m["size"], empty=m["empty"], singleton=m.get("singleton"),
                      worst_type=min(synth.merge_runs(agg[k])["cov_by_kind"]["culprit"].values()))
    return out


res = dict(box={}, ncal={}, n_seeds=N_SEEDS)
for q in (0.0, 0.001, 0.01):
    PATCH.update(q=q, n=None)
    res["box"][str(q)] = run("saturating", ("lin", "pick"))
    print("box q=%g" % q, res["box"][str(q)], flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
for n in (25, 50, 100):
    PATCH.update(q=0.0, n=n)
    res["ncal"][str(n)] = {s: run(s, ("pick",))["pick"] for s in SETTINGS}
    print("n=%d" % n, res["ncal"][str(n)], flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
print("DONE", flush=True)
