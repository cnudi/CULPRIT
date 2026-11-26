"""Figure data (pgfplots coordinate macros), from the v17 result files only.

  fig_threshold_data.tex  Theorem 3: P(C = {r*}) against lambda, d = 30 and 1000 (CULPRIT and Theorem 3's lower bound
                          1 - alpha - Phi(c - lambda)), with the critical value c
  fig_robust_data.tex     Theorem 2 / Proposition 2: coverage against N, kink mechanisms (linear inside the normal
                          range) with and without the support rule; saturating mechanisms fit linear (wrong inside)
  numbers_v17.json        numbers quoted in the text (PAC quantiles, separation, threshold, scaling)

Usage: python3 -I make_figs_v17.py RESULTS_DIR OUT_DIR
"""
import json
import os
import sys

import numpy as np

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
nums = {}

# ---- threshold
pt = json.load(open(os.path.join(RES, "v17", "phase_transition.json")))
lines = []
for d in ("30", "1000"):
    rows = pt["mean"][d]["rows"]
    co = lambda key: " ".join("(%.3f,%.4f)" % (r["lam"], r[key]) for r in rows if r.get(key) is not None)
    tag = {"30": "A", "1000": "B"}[d]
    lines.append("\\def\\thr%s{%s}" % (tag, co("singleton")))
    lines.append("\\def\\thrLB%s{%s}" % (tag, co("thm3_singleton_lb")))
    lines.append("\\def\\thrC%s{%.3f}" % (tag, pt["mean"][d]["c"]))
    nums["threshold_d%s" % d] = {"%.3f" % r["x"]: dict(P1=round(r["singleton"], 3),
                                                      UB=round(r["oracle_singleton_ub"], 3),
                                                      LB=round(r["thm3_singleton_lb"], 3),
                                                      cov=round(r["cov"], 3), size=round(r["size"], 1))
                                 for r in rows}
open(os.path.join(OUT, "fig_threshold_data.tex"), "w").write("\n".join(lines) + "\n")

# ---- robustness against N
sep = json.load(open(os.path.join(RES, "v17", "robust_sep.json")))
rr = json.load(open(os.path.join(RES, "v17", "robust_rate.json")))
lines = []
for sup, tag in ((True, "KR"), (False, "KN")):
    pts = [(r["N"], r["cov"]) for r in sep["rows"] if r["support"] == sup]
    lines.append("\\def\\rob%s{%s}" % (tag, " ".join("(%d,%.4f)" % p for p in pts)))
for sup, tag in ((True, "SR"), (False, "SN")):
    pts = [(r["N"], r["cov"]) for r in rr["rows"] if r["sweep"] == "N" and r["mech"] == "sat" and r["support"] == sup]
    lines.append("\\def\\rob%s{%s}" % (tag, " ".join("(%d,%.4f)" % p for p in pts)))
open(os.path.join(OUT, "fig_robust_data.tex"), "w").write("\n".join(lines) + "\n")
nums["separation"] = [dict(N=r["N"], rule=r["support"], cov=round(r["cov"], 3), cov_kink=round(r["cov_kink"], 3),
                           kink_share=round(r["kink_share"], 3), bound=round(r["bound"], 3), size=round(r["size"], 2))
                      for r in sep["rows"]]
nums["robust_rate"] = [dict(sweep=r["sweep"], N=r["N"], L=r["L"], mech=r["mech"], rule=r["support"],
                            cov=round(r["cov"], 3), size=round(r["size"], 2), empty=round(r["empty"], 3))
                       for r in rr["rows"]]

# ---- PAC
pac = json.load(open(os.path.join(RES, "v17", "pac_calibration.json")))
nums["pac"] = {"beta": pac["beta_reference"]}
for variant in ("oracle_norule", "oracle_rule", "fitted_rule"):
    v = {}
    for n in map(str, pac["ns"]):
        fixed = np.concatenate([np.array(sy["variants"][variant][n][k]) for sy in pac["systems"]
                                for k in sy["variants"][variant][n] if k != "random"])
        rnd = np.concatenate([np.array(sy["variants"][variant][n]["random"]) for sy in pac["systems"]])
        v[n] = dict(fixed_q05=round(float(np.quantile(fixed, .05)), 3), fixed_q50=round(float(np.quantile(fixed, .5)), 3),
                    fixed_q95=round(float(np.quantile(fixed, .95)), 3), fixed_sd=round(float(fixed.std()), 4),
                    rand_q05=round(float(np.quantile(rnd, .05)), 3), rand_q50=round(float(np.quantile(rnd, .5)), 3),
                    rand_sd=round(float(rnd.std()), 4), fixed_below_085=round(float((fixed < .85).mean()), 3),
                    n_fixed=int(len(fixed)), n_rand=int(len(rnd)))
    nums["pac"][variant] = v
# Beta convolved with the test-set noise of the fixed-culprit tests (1000 incidents each), for comparison
from scipy.stats import beta as B  # noqa: E402
rng = np.random.default_rng(0)
conv = {}
for n in map(str, pac["ns"]):
    k0 = int(np.floor(0.1 * (int(n) + 1)))
    c = B.rvs(int(n) + 1 - k0, k0, size=200000, random_state=rng)
    c = rng.binomial(1000, c) / 1000
    conv[n] = dict(q05=round(float(np.quantile(c, .05)), 3), q50=round(float(np.quantile(c, .5)), 3),
                   q95=round(float(np.quantile(c, .95)), 3), sd=round(float(c.std()), 4),
                   below_085=round(float((c < .85).mean()), 3))
nums["pac"]["beta_with_test_noise"] = conv

# ---- scaling (if present)
p = os.path.join(RES, "v17", "scaling.json")
if os.path.exists(p):
    nums["scaling"] = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "chosen"}
                       for r in json.load(open(p))["rows"]]
json.dump(nums, open(os.path.join(OUT, "numbers_v17.json"), "w"), indent=1)
print("wrote", OUT)
