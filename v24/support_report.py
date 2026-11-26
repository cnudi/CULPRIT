"""v24: support-rule scope on SWaT, WADI. Usage: python3 -I support_report.py RESULTS_DIR"""
import json, os, sys
import numpy as np
RES = sys.argv[1]
def w(p):
    if not os.path.exists(p): return None
    x = json.load(open(p)); one = [r for r in x["by_attack"] if r.get("n_roots") == 1 and "C" in r]
    cov = np.array([r["ctrls"][0] in r["C"] for r in one]); sz = np.array([len(r["C"]) for r in one]); fl = np.array([r["p0"] <= 0.1 for r in one])
    return dict(cov=cov.mean(), size=sz[sz > 0].mean(), empty=(sz == 0).mean(), single=(sz == 1).mean(),
                right=cov[sz == 1].mean() if (sz == 1).any() else float("nan"), unfl=int((~fl).sum()), n=len(one),
                covfl=cov[fl].mean() if fl.any() else float("nan"), nflag=x.get("normal_windows", {}).get("flag"))
for ds in ("swat", "wadi"):
    for s in ("parents", "anc2", "anc", "all"):
        ws = [w(os.path.join(RES, "v20/%s_L%d_frozen_M.json" % (ds, L)) if s == "parents" else os.path.join(RES, "v24/support/%s_L%d_%s.json" % (ds, L, s))) for L in (10, 30, 60)]
        if any(v is None for v in ws): print(ds, s, "missing"); continue
        m = {k: float(np.nanmean([v[k] for v in ws])) for k in ("cov", "size", "empty", "single", "right", "covfl")}
        print("%-5s %-8s cov %.2f |C| %.1f empty %.2f single %.2f right %.2f cov|flagged %.2f unflagged %d/%d  per-L cov %s normal-flag %s" % (
            ds, s, m["cov"], m["size"], m["empty"], m["single"], m["right"], m["covfl"], sum(v["unfl"] for v in ws), sum(v["n"] for v in ws),
            [round(float(v["cov"]), 2) for v in ws], [None if v["nflag"] is None else round(v["nflag"], 3) for v in ws]))
