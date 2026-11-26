"""LaTeX table bodies for the supplementary material, from the v17 result files only.

Usage: python3 -I make_supp_tables_v17.py RESULTS_DIR OUT_DIR
"""
import json
import math
import os
import sys

import numpy as np
from scipy.stats import beta as B

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(os.path.join(RES, "v17", f)))
f3 = lambda x: ("%.3f" % x).replace("0.", ".", 1) if x is not None else "--"
f2 = lambda x: ("%.2f" % x).replace("0.", ".", 1) if x is not None else "--"


def write(name, lines):
    open(os.path.join(OUT, name), "w").write("\n".join(lines) + "\n")


# ---- PAC
pac = J("pac_calibration.json")
rng = np.random.default_rng(0)
lines = []
for n in pac["ns"]:
    k0 = math.floor(0.1 * (n + 1))
    a, b = n + 1 - k0, k0
    sim = rng.binomial(1000, B.rvs(a, b, size=200000, random_state=rng)) / 1000
    row = [str(n), f3(B.ppf(0.05, a, b)), f3(np.quantile(sim, 0.05)), f3(math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))),
           f3(sim.std())]
    for variant in ("oracle_norule", "oracle_rule", "fitted_rule"):
        fixed = np.concatenate([np.array(sy["variants"][variant][str(n)][k]) for sy in pac["systems"]
                                for k in sy["variants"][variant][str(n)] if k != "random"])
        row += [f3(np.quantile(fixed, 0.05)), f3(fixed.std())]
    rnd = np.concatenate([np.array(sy["variants"]["fitted_rule"][str(n)]["random"]) for sy in pac["systems"]])
    row += [f3(np.quantile(rnd, 0.05))]
    lines.append(" & ".join(row) + r" \\")
write("supp_pac_rows.tex", lines)

# ---- threshold
pt = J("phase_transition.json")
lines = []
for d in ("10", "30", "100", "300", "1000"):
    rows = {round(r["x"], 3): r for r in pt["mean"][d]["rows"]}
    cells = [d, "%.2f" % pt["mean"][d]["c"]]
    for x in (0.5, 1.0, 1.5, 2.0):
        r = rows[x]
        cells += ["%.1f" % r["lam"], "%s / %s" % (f2(r["singleton"]), f2(r["thm3_singleton_lb"])), "%.1f" % r["size"]]
    lines.append(" & ".join(cells) + r" \\")
write("supp_threshold_rows.tex", lines)

# ---- robustness (N and L sweeps)
rr = J("robust_rate.json")
lines = []
for sweep in ("N", "L"):
    for r in [x for x in rr["rows"] if x["sweep"] == sweep and x["support"]]:
        off = next(x for x in rr["rows"] if x["sweep"] == sweep and x["N"] == r["N"] and x["L"] == r["L"]
                   and x["mech"] == r["mech"] and not x["support"])
        lines.append(" & ".join([sweep, str(r["N"]), str(r["L"]), "linear" if r["mech"] == "lin" else "saturating",
                                 f3(r["cov"]), "%.2f" % r["size"], f3(off["cov"]), "%.2f" % off["size"],
                                 "%.3g" % r["eta_rms_sum2"]]) + r" \\")
    if sweep == "N":
        lines.append(r"\midrule")
write("supp_robust_rows.tex", lines)
sep = J("robust_sep.json")
lines = []
for N in sorted({r["N"] for r in sep["rows"]}):
    on = next(r for r in sep["rows"] if r["N"] == N and r["support"])
    off = next(r for r in sep["rows"] if r["N"] == N and not r["support"])
    lines.append(" & ".join([str(N), f3(on["cov"]), f3(on["cov_kink"]), "%.2f" % on["bound"], f3(off["cov"]),
                             f3(off["cov_kink"]), "%.2f" % off["bound"], f2(on["kink_share"])]) + r" \\")
write("supp_sep_rows.tex", lines)

# ---- scaling
sc = J("scaling.json")
name = {"scale": "scale", "graph": "scale-free graph", "nonlin": "saturating", "t3": "$t(3)$ noise",
        "hetero": "heterosc.\\ noise"}
lines = []
for r in sc["rows"]:
    lines.append(" & ".join([name[r["name"]], str(r["d"]), str(r["n"]), f3(r["cov"]), f3(r["min_kind"]),
                             "%.1f" % r["size_nonempty"], f2(r["empty"]), f2(r["singleton"]), f2(r["normal_flagged"]),
                             "%.1f" % r["stage1_ms"], "%.2f" % r["alibi_ms"]]) + r" \\")
write("supp_scaling_rows.tex", lines)

# ---- multi-root
mr = J("multiroot.json")
lines = []
for r in mr["rows"]:
    lines.append(" & ".join([r["models"], str(r["roots"]), f3(1 - r["fwer_M"]), f3(r["power_M"]), f3(r["exact_M"]),
                             "%.2f" % r["size_M"], f3(r["cov_S"]), f3(r["khat_valid"]),
                             f2(r["khat_dist"][str(r["roots"])])]) + r" \\")   # v20: Pr[k_hat = |A*|]
write("supp_multiroot_rows.tex", lines)
print("wrote", OUT)
