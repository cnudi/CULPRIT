"""v14 ablation: CULPRIT's alibi test with a Bonferroni correction instead of joint calibration, on the stored
held-out plant runs (read-only). For unit u, T_{-u}(W) is the smallest stage-1 p-value outside u (stored per window
as T[u]); Bonferroni keeps u if min(1, m_u T_{-u}) > alpha, m_u = number of signals outside u. The stage-1 p-values
are rank p-values against reference normal windows, so they are valid p-values and Bonferroni is valid as well.

Usage: python3 -I bonferroni_real.py CODE_DIR RESULTS_DIR OUT.json [WADI_ATTACK.npz]
(the optional WADI file only re-derives WADI's unit sizes, which are also stored below)"""
import json
import os
import sys

import numpy as np

CODE, RES, OUT = sys.argv[1:4]
WADI_NPZ = sys.argv[4] if len(sys.argv) > 4 else None
ALPHA = 0.1
sys.path.insert(0, os.path.join(CODE, "itrust"))
from swat_spec import STAGES  # noqa: E402
from wadi_spec import DROP, UNITS, unit_of  # noqa: E402

sizes = {"hai": {"P1-main": 21, "P1-heat": 12, "P2-rotor": 12, "P3": 5, "P4-STM": 4, "P4-HTM": 4, "P4-grid": 1}}
sizes["swat"] = {u: len(ps) for u, ps in dict(STAGES).items()}
# WADI: signals per unit after wadi_spec.DROP, as wadi_eval.py builds them from the attack file's columns
sizes["wadi"] = {"P1": 20, "P2-supply": 25, "P2-consumers": 55, "P2A": 4, "P2B": 4, "P3": 15}
if WADI_NPZ:
    cols_all = [str(c) for c in np.load(WADI_NPZ)["columns"]]
    cols = [c for c in cols_all if c not in DROP]
    derived = {u: sum(unit_of(c) == u for c in cols) for u in UNITS}
    assert derived == sizes["wadi"], derived
files = {"hai": "hai2007_L%d_unit_v9.json", "swat": os.path.join("swat", "swat_L%d_v9.json"),
         "wadi": os.path.join("wadi", "wadi_L%d_v9.json")}
out = {}
for ds, pat in files.items():
    d = sum(sizes[ds].values())
    rows = {"joint": [], "bonferroni": []}
    for L in (10, 30, 60):
        x = json.load(open(os.path.join(RES, pat % L)))
        U = x["components"]
        assert set(U) == set(sizes[ds]), (ds, U, sizes[ds])
        for r in x["by_attack"]:
            if r["n_roots"] != 1:
                continue
            truth = r["ctrls"][0]
            Cb = [u for u in U if min(1.0, (d - sizes[ds][u]) * r["T"][u]) > ALPHA]
            for key, C in (("joint", r["C"]), ("bonferroni", Cb)):
                rows[key].append((truth in C, len(C), len(C) == 0, len(C) == 1, len(C) == len(U)))
    out[ds] = {}
    for key, v in rows.items():
        a = np.array(v, dtype=float)
        ne = a[:, 2] == 0
        out[ds][key] = dict(n=len(a), cov=a[:, 0].mean(), size_nonempty=a[ne, 1].mean() if ne.any() else None,
                            empty=a[:, 2].mean(), singleton=a[:, 3].mean(), all_units=a[:, 4].mean())
        print("%-5s %-10s n=%d cov %.3f |C| non-empty %.2f empty %.2f single %.2f all %.2f" % (
            ds, key, len(a), out[ds][key]["cov"], out[ds][key]["size_nonempty"] or float("nan"), out[ds][key]["empty"],
            out[ds][key]["singleton"], out[ds][key]["all_units"]))
out["sizes"] = sizes
json.dump(out, open(OUT, "w"), indent=1)
