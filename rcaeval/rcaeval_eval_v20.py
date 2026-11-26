"""v20: the frozen RE1-OB evaluator (rcaeval_eval.py, never edited; hashes checked) plus
diagnostics that never change C, S2, k_hat or p0:

  M            confirmed culprits, {u : p-value of min_{j in u} pi_j against the calibration windows' T_{-empty}
               <= alpha} (Proposition 1; the stored runs kept each unit's p-value against its own minima instead);
  pre-onset    the culprit's alibi p-value p_{-r} on the window of L seconds that ends at the injection, scored like
               a fault window (support rule on); <= alpha means another service already looked broken before the fault;
  offender     the metric outside the culprit service with the smallest stage-1 value (the one that sets T_{-r}),
               whether the graph places it downstream of a culprit metric, and the largest absolute correlation of
               its training residuals with those of a culprit metric (pooled training thirds, normal operation);
  edge repair  for every miss, an oracle repair: the culprit's metrics become parents of the offender (at lag one),
               the offender's model is refit on the training thirds and its stage-1 values recomputed on the
               reference, calibration and fault windows; repeated on the next offender up to three times. Two
               variants: "model" keeps the support rule on the documented parents only, so the culprit is covered
               only if the fitted relation explains the offender's deviation (a relation the graph misses that
               normal data show); "rule" also lets the rule check the added parents, as a documented edge would,
               which drops the offender's steps whenever the culprit leaves its range (covers, at a cost in size).
Everything is computed after the frozen fault loop from its own variables; the sets in the output are the frozen
ones. Usage: python3 -I rcaeval_eval_v20.py RE1_OB_DIR OUT.json L   (run with CULPRIT_OFFICIAL=0)
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = {"rcaeval_eval.py": "04e5670e8dc0c42aa91e2166362359ea810321a4c3e52778f83266926181b408",
          "rcaeval_spec.py": "578d20adaeee5ac2707e8a825ff54c4f3ab586a97bab5c554883c98e0132dc8d"}
for f, h in FROZEN.items():
    assert hashlib.sha256(open(os.path.join(HERE, f), "rb").read()).hexdigest() == h, "frozen file changed: " + f
assert os.environ.get("CULPRIT_OFFICIAL", "0") != "1", "run v20 with CULPRIT_OFFICIAL=0"
path = os.path.join(HERE, "rcaeval_eval.py")
src = open(path).read()


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old[:80])
    src = src.replace(old, new)


# the frozen window statistic for one metric, made from the frozen text (same arithmetic, one column)
i0 = src.index("def window_pvalues(Z, starts, support=False):")
one = src[i0:src.index("\n\n\n", i0)]
for a, b, k in (("def window_pvalues(Z, starts, support=False):", "def _wp_one(Z, starts, _J, support=False, _SM=None):", 1),
                ("SM = step_mask(Z) if support else None", "SM = _SM if _SM is not None else (step_mask(Z) if support else None)", 1),
                ("P = np.empty((len(starts), d))", "P = np.empty((len(starts), 1))", 1),
                ("for j in range(d):", "for j in [_J]:", 1), ("P[:, j] =", "P[:, 0] =", 2)):
    assert one.count(a) == k, (a, one.count(a))
    one = one.replace(a, b)

DIAG = r'''
# ---- v20 diagnostics (inserted by rcaeval_eval_v20.py; C, S2, k_hat and p0 above are untouched) ------------------
_t20 = time.time()
''' + one + r'''


_ch = {j: [] for j in range(d)}
for _a, _b in EDGES:
    _ch[cols.index(_a)].append(cols.index(_b))


def _desc(start):
    seen, stack = set(start), list(start)
    while stack:
        u = stack.pop()
        for v in _ch[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


_R = []
for _Z in train.values():
    if len(_Z) > K0 + 1:
        _R.append(np.column_stack([_Z[K0:, j] - design(_Z, j) @ models[j]["beta"] for j in range(d)]))
_R = np.vstack(_R)
_R = (_R - _R.mean(0)) / np.where(_R.std(0) < 1e-12, 1.0, _R.std(0))
_CORR = np.nan_to_num(np.corrcoef(_R.T))
del _R


def _fit_one(j, plist):
    old = par_idx[j]
    par_idx[j] = plist
    try:
        As, ys = [], []
        for Z in train.values():
            if len(Z) > K0 + 1:
                As.append(design(Z, j))
                ys.append(Z[K0:, j])
        A, y = np.vstack(As), np.concatenate(ys)
        G = np.linalg.inv(A.T @ A + RIDGE * np.eye(A.shape[1]))
        beta = G @ A.T @ y
        r = y - A @ beta
        s = max(r.std(), 1e-6)
        e = r / s
        kurt = float(np.mean((e - e.mean()) ** 4) / max(np.var(e), 1e-12) - 3) if r.std() > 1e-9 else 0.0
        psi = np.clip(e, -CLIP, CLIP)
        q = np.minimum(e ** 2, CLIP ** 2)
        return dict(beta=beta, G=G, Ginv=np.linalg.inv(G), s=s, robust=kurt > 1,
                    m_psi2=max(float(np.mean(psi ** 2)), 1e-6), m_q=float(np.mean(q)), v_q=max(float(np.var(q)), 1e-6))
    finally:
        par_idx[j] = old


_cal_by_case = {}
for (_cid, _s), _l3 in zip(owner, lab3):
    if _l3 == 1:
        _cal_by_case.setdefault(_cid, []).append(_s)
_cal_order = [(_cid, _s) for (_cid, _s), _l3 in zip(owner, lab3) if _l3 == 1]


def _column(j):
    """Stage-1 inputs of metric j under the current models/par_idx: reference and calibration raw p-values."""
    ref = []
    for c in cases:
        rs = np.arange(max(c["t1"], K0 + 1), c["t2"] - L + 1, 1, dtype=int)
        if len(rs):
            ref.append(_wp_one(Zc[c["id"]], rs, j)[:, 0])
    raw = {}
    for cid, sts in _cal_by_case.items():
        for s_, v in zip(sts, _wp_one(Zc[cid], np.array(sts, dtype=int), j)[:, 0]):
            raw[(cid, s_)] = v
    return np.concatenate(ref), np.array([raw[k] for k in _cal_order])


def _rank(ref_col, x):
    rs_ = np.sort(-np.log(np.maximum(ref_col, 1e-300)))
    s_ = -np.log(np.maximum(np.atleast_1d(x), 1e-300))
    return (1 + len(rs_) - np.searchsorted(rs_, s_, side="left")) / (len(rs_) + 1)


_case = {c["id"]: c for c in cases}
_n_rep = 0
for rec in recs:
    if rec.get("n_roots") != 1:
        continue
    c = _case[rec["id"]]
    Z = Zc[c["id"]]
    s0 = c["s_inj"]
    r = rec["ctrls"][0]
    pc = test_pvalues(Z, [s0])[0]
    rec["M"] = [g for g in gnames if pval(T_cal_empty, float(pc[gidx[g]].min())) <= ALPHA]
    if r not in gnames:
        rec["v20"] = dict(note="culprit service has no metrics")
        continue
    p_r = float(pval(T_cal[r], float(pc[masks[r]].min())))
    assert (p_r > ALPHA) == (r in rec["C"]), "v20 recomputation differs from the frozen sets"
    info = dict(p_alibi=p_r)
    if s0 - L >= K0 + 1:
        pre = test_pvalues(Z, [s0 - L])[0]
        info["p_alibi_pre"] = float(pval(T_cal[r], float(pre[masks[r]].min())))
        info["p0_pre"] = float(pval(T_cal_empty, float(pre.min())))
    jo = int(np.where(masks[r])[0][np.argmin(pc[masks[r]])])
    culp = gidx[r]
    info.update(offender=cols[jo], offender_unit=comp_of[cols[jo]], offender_pi=float(pc[jo]),
                offender_downstream=bool(jo in _desc(culp)),
                offender_masked=bool(step_mask(Z)[s0 - K0:s0 - K0 + L, jo].any()),
                corr_max=float(np.abs(_CORR[jo, culp]).max()) if culp else 0.0,
                corr_with=cols[culp[int(np.argmax(np.abs(_CORR[jo, culp])))]] if culp else None)
    if p_r <= ALPHA and culp:                                      # a miss: oracle edge repairs
        SM0 = step_mask(Z)                                         # the frozen rule (documented parents only)
        for mode in ("model", "rule"):
            steps, P_new, pc_new, saved = [], P_cal.copy(), pc.copy(), {}
            try:
                for it in range(3):
                    jo = int(np.where(masks[r])[0][np.argmin(pc_new[masks[r]])])
                    add = [k for k in culp if k not in par_idx[jo]]
                    if not add:
                        steps.append(dict(offender=cols[jo], added=[], note="culprit metrics already parents"))
                        break
                    saved.setdefault(jo, (models[jo], list(par_idx[jo])))
                    models[jo] = _fit_one(jo, par_idx[jo] + add)
                    par_idx[jo] = par_idx[jo] + add
                    ref_col, cal_col = _column(jo)
                    P_new[:, jo] = _rank(ref_col, cal_col)
                    x_ = _wp_one(Z, [s0], jo, support=True, _SM=SM0 if mode == "model" else None)[0, 0]
                    pc_new[jo] = _rank(ref_col, x_)[0]
                    p_new = float(pval(P_new[:, masks[r]].min(1), float(pc_new[masks[r]].min())))
                    steps.append(dict(offender=cols[jo], added=[cols[k] for k in add], p_alibi=p_new))
                    _n_rep += 1
                    if p_new > ALPHA:
                        break
            finally:
                for jo_, (m_, p_) in saved.items():
                    models[jo_], par_idx[jo_] = m_, p_
            info["repair_" + mode] = dict(steps=steps, covered=bool(steps and steps[-1].get("p_alibi", 0) > ALPHA),
                                          covered_first=bool(steps and steps[0].get("p_alibi", 0) > ALPHA))
    rec["v20"] = info
print("v20 diagnostics: %d repairs, %.0fs" % (_n_rep, time.time() - _t20), flush=True)
'''
sub('print("faults scored %.0fs" % (time.time() - t0), flush=True)\n',
    'print("faults scored %.0fs" % (time.time() - t0), flush=True)\n' + DIAG)

SUMMARY = r'''
_one = [x for x in recs if x.get("n_roots") == 1 and "v20" in x and "p_alibi" in x["v20"]]
_miss = [x for x in _one if x["ctrls"][0] not in x["C"]]
res["v20"] = dict(
    n=len(_one), n_miss=len(_miss),
    M_within=float(np.mean([set(x["M"]) <= set(x["ctrls"]) for x in recs if x.get("n_roots") == 1])),
    M_names=float(np.mean([x["ctrls"][0] in x["M"] for x in recs if x.get("n_roots") == 1])),
    miss_pre_onset=int(sum(x["v20"].get("p_alibi_pre", 1.0) <= ALPHA for x in _miss)),
    miss_downstream=int(sum(x["v20"]["offender_downstream"] for x in _miss)),
    miss_repaired_model=int(sum(x["v20"].get("repair_model", {}).get("covered", False) for x in _miss)),
    miss_repaired_model_first=int(sum(x["v20"].get("repair_model", {}).get("covered_first", False) for x in _miss)),
    miss_repaired_rule=int(sum(x["v20"].get("repair_rule", {}).get("covered", False) for x in _miss)),
    covered_pre_onset_fail=int(sum(x["v20"].get("p_alibi_pre", 1.0) <= ALPHA for x in _one
                                   if x["ctrls"][0] in x["C"])))
res["by_attack"] = recs
'''
sub('res["by_attack"] = recs\n', SUMMARY)
sub('res = dict(dataset="RCAEval RE1-OB", ', 'res = dict(dataset="RCAEval RE1-OB", evaluator="v20", ')
sub('    if k not in ("by_attack", "edges", "points"):', '    if k not in ("by_attack", "edges", "points", "robust_points"):')

if os.environ.get("CULPRIT_DUMP_SRC"):
    open(os.environ["CULPRIT_DUMP_SRC"], "w").write(src)
sys.argv = [path] + sys.argv[1:]
sys.path.insert(0, HERE)
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path, "json": json})
