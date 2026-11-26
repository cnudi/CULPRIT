"""v17: confirmed culprits M (Proposition 1) on SWaT and WADI, including the multi-stage attacks, without changing the
frozen evaluators: itrust/swat_eval.py or itrust/wadi_eval.py is read, one line adds the unit-level set
M = {u : (1 + #{l : T_empty(W_l) <= min_{j in u} pi_j(W)}) / (n + 1) <= alpha} to every attack record, and the result
runs as __main__ with the evaluator's own arguments. Everything else (sets, footprints, k_hat) is unchanged, so the
records' C, S2 and khat must equal the stored v9 runs.

Usage: CULPRIT_OFFICIAL=0 python3 -I itrust_M.py CODE_DIR swat|wadi <evaluator arguments...>
"""
import json
import os
import sys

CODE, WHICH = sys.argv[1], sys.argv[2]
path = os.path.join(os.path.abspath(CODE), "itrust", "%s_eval.py" % WHICH)
src = open(path).read()
a = "    khat = 0 if p0 > ALPHA else (1 if C else (2 if S2 else 3))\n"
assert src.count(a) == 1
src = src.replace(a, a + "    Mset = [g for g in gnames if pval(T_cal_empty, float(pc[gidx[g]].min())) <= ALPHA]\n")
b = "T=T, C=C, S2=[list(x) for x in S2], khat=khat, p0=p0,"
assert src.count(b) == 1
src = src.replace(b, b + " M=Mset,")
sys.argv = [path] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(path))
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path, "json": json})
