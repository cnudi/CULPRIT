"""v18b ablations on SWaT and WADI without changing the frozen evaluators: itrust/swat_eval.py or itrust/wadi_eval.py
is read and run as __main__ with the evaluator's own arguments, with two switches read from the environment:
  CULPRIT_SUPPORT=off   attack and check windows are scored without the support rule (test_pvalues(support=False));
  CULPRIT_DUMP_UNITS=1  every attack record also stores the per-unit alibi p-values p_{-u} (C = {u : p_{-u} > alpha}),
                        each unit's own conformal p-value (its smallest stage-1 value against the calibration windows'
                        smallest values for that unit) and the pair p-values, and the result stores the empty-set p-values of the normal check
                        windows, so that the sets at any alpha can be read off without rerunning.
With the switches off, nothing changes; with only the dump on, C, S2 and k_hat must equal the stored v9 runs.
Usage: CULPRIT_OFFICIAL=0 python3 -I itrust_abl.py CODE_DIR swat|wadi <evaluator arguments...>
"""
import json
import os
import sys

CODE, WHICH = sys.argv[1], sys.argv[2]
path = os.path.join(os.path.abspath(CODE), "itrust", "%s_eval.py" % WHICH)
src = open(path).read()


def sub(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old)
    src = src.replace(old, new)


if os.environ.get("CULPRIT_SUPPORT", "on") == "off":
    sub("    return stage1(window_pvalues(Z, starts, support=True))",
        "    return stage1(window_pvalues(Z, starts, support=False))")
if os.environ.get("CULPRIT_DUMP_UNITS", "0") == "1":
    sub("T=T, C=C, S2=[list(x) for x in S2], khat=khat, p0=p0,",
        "T=T, C=C, S2=[list(x) for x in S2], khat=khat, p0=p0,"
        " alibi_p={g: float(pval(T_cal[g], T[g])) for g in gnames},"
        " own_p={g: float(pval(P_cal[:, gidx[g]].min(1), float(pc[gidx[g]].min()))) for g in gnames},"
        " pair_p={'|'.join(pr): float(pval(T_cal_pair[pr], float(pc[masks[pr[0]] & masks[pr[1]]].min())))"
        " for pr in pairs},")
    sub('res["normal_test_windows"] = dict(', 'res["null_p0"] = [float(v) for v in null_p0]\nres["normal_test_windows"] = dict(')
sys.argv = [path] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(path))
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path, "json": json})
