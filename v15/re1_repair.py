"""v15, post hoc: RE1-OB with a label-free graph repair (run after the frozen RE1-OB result, reported as such).

The frozen graph gives every cpu and mem signal no parents (RE1-OB has no workload metrics). The repair proposes,
from the documented call graph, an edge from each callee's latency to its caller's cpu and mem, and keeps a proposal
if adding it to the caller signal's model lowers that model's mean squared error on held-out normal data by more
than 1% (fit on the first 80% of each case's training third, scored on its last 20%): the rule of Section 3
("graph repairs, edges kept if they lower the loss on normal data"). Fault windows and labels are never used to
choose edges. Everything else is rcaeval_eval.py unchanged, which this script reads and runs with the repair block
inserted before the models are fit.

Usage: CULPRIT_OFFICIAL=0 python3 -I re1_repair.py CODE_DIR RE1_DIR OUT.json L
"""
import json
import os
import sys

CODE, RE1, OUT, L = sys.argv[1:5]
path = os.path.join(os.path.abspath(CODE), "rcaeval", "rcaeval_eval.py")
src = open(path).read()
anchor = "\nmodels = []\nfor j in range(d):"
assert src.count(anchor) == 1
block = r'''
# ---- v15 repair (inserted by v15/re1_repair.py; fault data and labels are not used) ----------------------------
from rcaeval_spec import CALLS as _CALLS


def _design(Z, j, plist):
    f = [np.ones(len(Z) - K0), lag(Z, 1, j), lag(Z, 2, j)]
    for p in plist:
        f += [lag(Z, k, p) for k in range(1, LAGP + 1)]
    return np.column_stack(f)


def _heldout_mse(j, plist):
    As, ys, Ao, yo = [], [], [], []
    for Z in train.values():
        cut = int(0.8 * len(Z))
        if cut <= K0 + 1 or len(Z) - cut < 5:
            continue
        Zf, Zo = Z[:cut], Z[cut - K0:]
        As.append(_design(Zf, j, plist)); ys.append(Zf[K0:, j])
        Ao.append(_design(Zo, j, plist)); yo.append(Zo[K0:, j])
    A, y = np.vstack(As), np.concatenate(ys)
    beta = np.linalg.solve(A.T @ A + RIDGE * np.eye(A.shape[1]), A.T @ y)
    r = np.concatenate(yo) - np.vstack(Ao) @ beta
    return float(np.mean(r ** 2))


_props = []
for _caller, _callees in _CALLS.items():
    for _callee in _callees:
        for _m in ("cpu", "mem"):
            _a, _b = _callee + "_latency", _caller + "_" + _m
            if _a in cols and _b in cols and _a not in parents[_b]:
                _props.append((_a, _b))
_kept, _report = [], []
for _a, _b in _props:
    _j = cols.index(_b)
    _base = _heldout_mse(_j, par_idx[_j])
    _with = _heldout_mse(_j, par_idx[_j] + [cols.index(_a)])
    _gain = 1 - _with / max(_base, 1e-12)
    _report.append(dict(edge=[_a, _b], heldout_mse=_base, heldout_mse_with=_with, gain=_gain, kept=_gain > 0.01))
    if _gain > 0.01:
        _kept.append((_a, _b))
for _a, _b in _kept:
    parents[_b].append(_a)
    EDGES.append((_a, _b))
par_idx = [[cols.index(p) for p in parents[c]] for c in cols]
print("repair: %d proposals, %d kept: %s" % (len(_props), len(_kept), _kept), flush=True)
json.dump(dict(proposals=_report, kept=_kept), open(sys.argv[2] + ".repair.json", "w"), indent=1)
'''
src = src.replace(anchor, "\n" + block + anchor)
sys.argv = [path, RE1, OUT, L]
sys.path.insert(0, os.path.dirname(path))
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path, "json": json})
