"""v17: CULPRIT on RCAEval RE1-OB, RE1-SS or RE1-TT with the frozen RE1-OB evaluator.

This script reads rcaeval_eval.py (frozen; never edited) and runs it with four changes, all made before any run on
RE1-SS or RE1-TT data:
  1. the specification module is rcaeval_spec.py (OB), rcaeval_spec_ss.py (SS) or rcaeval_spec_tt.py (TT);
  2. the spec's select_columns, if it has one, picks the metric columns (one latency signal per service);
  3. GRAPH chooses the graph:
       base      the spec's documented graph (for OB this is the frozen run, reproduced exactly);
       repair    Algorithm 1's label-free repair: propose callee latency -> caller cpu and mem, and keep a proposal if
                 it lowers the caller signal's held-out loss on normal data by more than 1% (fit on the first 80% of
                 each case's training third, scored on its last 20%); fault windows and labels are never used;
       resource  every proposal kept, unscreened (an ablation: more masking, wider sets);
  4. the result names the dataset and the graph variant.
Everything else (models, statistics, rank stage 1, calibration and check windows, the support rule, alpha = 0.1,
k <= 2) is rcaeval_eval.py unchanged.

Usage: python3 -I rcaeval_eval_v17.py SYSTEM DATA_DIR OUT.json L [GRAPH]
  SYSTEM in {ob, ss, tt}; DATA_DIR holds <service>_<fault>/<rep>/data.csv and inject_time.txt (read as data only).
"""
import json
import os
import sys

SYSTEM, DATA, OUT, L = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
GRAPH = sys.argv[5] if len(sys.argv) > 5 else "base"
assert SYSTEM in ("ob", "ss", "tt"), SYSTEM
assert GRAPH in ("base", "repair", "resource"), GRAPH
HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = {"ob": "rcaeval_spec", "ss": "rcaeval_spec_ss", "tt": "rcaeval_spec_tt"}[SYSTEM]
NAME = {"ob": "RE1-OB", "ss": "RE1-SS", "tt": "RE1-TT"}[SYSTEM]
path = os.path.join(HERE, "rcaeval_eval.py")
src = open(path).read()


def sub(old, new):
    global src
    assert src.count(old) == 1, old
    src = src.replace(old, new)


# 1. specification module
sub("from rcaeval_spec import FAULTS, GAP, PRE, edges, is_dag, service_of",
    "from %s import FAULTS, GAP, PRE, edges, is_dag, service_of\nimport %s as _SPEC" % (SPEC, SPEC))
# 2. column rules
line = 'common = sorted(set.intersection(*[set(c["df"].columns) - {"time"} for c in cases]))'
sub(line, line + '\nif hasattr(_SPEC, "select_columns"):\n    common = _SPEC.select_columns(common)')
# 3. graph variant, inserted before the models are fit
block = r'''
# ---- v17 graph variant (inserted by rcaeval_eval_v17.py; fault data and labels are not used) ---------------------
_GRAPH = %r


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


if hasattr(_SPEC, "resource_proposals"):
    _props = [(a, b) for a, b in _SPEC.resource_proposals(cols) if a not in parents[b]]
else:                                    # RE1-OB: the proposals of v15/re1_repair.py, in the same order
    _props = []
    for _caller, _callees in _SPEC.CALLS.items():
        for _callee in _callees:
            for _m in ("cpu", "mem"):
                _a, _b = _callee + "_latency", _caller + "_" + _m
                if _a in cols and _b in cols and _a not in parents[_b]:
                    _props.append((_a, _b))
_kept, _report = [], []
if _GRAPH != "base":
    for _a, _b in _props:
        _j = cols.index(_b)
        _base = _heldout_mse(_j, par_idx[_j])
        _with = _heldout_mse(_j, par_idx[_j] + [cols.index(_a)])
        _gain = 1 - _with / max(_base, 1e-12)
        _keep = _GRAPH == "resource" or _gain > 0.01
        _report.append(dict(edge=[_a, _b], heldout_mse=_base, heldout_mse_with=_with, gain=_gain, kept=_keep))
        if _keep:
            _kept.append((_a, _b))
    for _a, _b in _kept:
        parents[_b].append(_a)
        EDGES.append((_a, _b))
    assert is_dag(EDGES, cols)
    par_idx = [[cols.index(p) for p in parents[c]] for c in cols]
print("graph %%s: %%d proposals, %%d kept" %% (_GRAPH, len(_props), len(_kept)), flush=True)
json.dump(dict(graph=_GRAPH, proposals=_report, kept=_kept, n_edges=len(EDGES), units=units, n_points=d),
          open(sys.argv[2] + ".graph.json", "w"), indent=1)
''' % GRAPH
sub("\nmodels = []\nfor j in range(d):", "\n" + block + "\nmodels = []\nfor j in range(d):")
# 4. names
sub('res = dict(dataset="RCAEval RE1-OB", ', 'res = dict(dataset="RCAEval %s", graph=%r, ' % (NAME, GRAPH))

sys.argv = [path, DATA, OUT, L]
sys.path.insert(0, HERE)
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path, "json": json})
