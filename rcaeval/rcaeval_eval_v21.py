"""v21: the frozen RE1-OB evaluator (rcaeval_eval.py, never edited; hashes checked) with the graph G swapped after
the models are fit and before anything is scored, as v20/plant_buffer.py does for the plants:

  doc      the frozen documented graph (call graph and metric template of rcaeval_spec.py; reproduces the stored runs)
  empty    no graph: every metric predicted from its own lags 1-2 only
  learned  parents picked from the pooled training thirds only (no documentation, no calibration or fault windows):
           own lags 1-2 partialled out, LassoLarsIC (BIC) over every other metric at lag 1, the KMAX = 4 largest
           standardized coefficients kept
  union    the documented parents plus the learned ones
Models are refit with the evaluator's own formula (checked: on the doc graph the refit equals the frozen models);
the support rule then checks the new parents. Everything after the swap is the frozen code.
Usage: CULPRIT_GRAPH=empty python3 -I rcaeval_eval_v21.py RE1_OB_DIR OUT.json L   (CULPRIT_OFFICIAL=0)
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
assert os.environ.get("CULPRIT_OFFICIAL", "0") != "1", "run v21 with CULPRIT_OFFICIAL=0"
GRAPH = os.environ.get("CULPRIT_GRAPH", "doc")
assert GRAPH in ("doc", "empty", "learned", "union"), GRAPH
path = os.path.join(HERE, "rcaeval_eval.py")
src = open(path).read()


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old[:80])
    src = src.replace(old, new)


SWAP = r'''
# ---- v21 graph swap (inserted by rcaeval_eval_v21.py; everything below is the frozen code) ----------------------
_GRAPH = os.environ.get("CULPRIT_GRAPH", "doc")
_KMAX = int(os.environ.get("CULPRIT_KMAX", "4"))


def _fit_models():
    out = []
    for j in range(d):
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
        out.append(dict(beta=beta, G=G, Ginv=np.linalg.inv(G), s=s, robust=kurt > 1,
                        m_psi2=max(float(np.mean(psi ** 2)), 1e-6), m_q=float(np.mean(q)),
                        v_q=max(float(np.var(q)), 1e-6)))
    return out


_ref = _fit_models()
assert all(np.allclose(a["beta"], b["beta"], atol=1e-8) and abs(a["s"] - b["s"]) < 1e-8
           for a, b in zip(_ref, models)), "refit does not reproduce the frozen models"
_doc_edges = {(p, c) for c in cols for p in parents[c]}
if _GRAPH != "doc":
    _new = {c: [] for c in cols}
    if _GRAPH in ("learned", "union"):
        from sklearn.linear_model import LassoLarsIC
        _blocks = [Z for Z in train.values() if len(Z) > K0 + 1]
        for j in range(d):
            y = np.concatenate([Z[K0:, j] for Z in _blocks])
            own = np.column_stack([np.ones(len(y)), np.concatenate([lag(Z, 1, j) for Z in _blocks]),
                                   np.concatenate([lag(Z, 2, j) for Z in _blocks])])
            cand = [c for c in range(d) if c != j]
            X = np.column_stack([np.concatenate([lag(Z, 1, c) for Z in _blocks]) for c in cand])
            co = np.linalg.lstsq(own, np.column_stack([y, X]), rcond=None)[0]
            R = np.column_stack([y, X]) - own @ co
            yr, Xr = R[:, 0], R[:, 1:]
            sdx = Xr.std(0)
            ok = sdx > 1e-6
            if yr.std() < 1e-9 or not ok.any():
                continue
            m_ = LassoLarsIC(criterion="bic", fit_intercept=False).fit(Xr[:, ok] / sdx[ok], yr)
            sc = {cand[a]: abs(float(b)) for a, b in zip(np.where(ok)[0], m_.coef_) if b != 0}
            _new[cols[j]] = [cols[c] for c in sorted(sorted(sc, key=lambda c: -sc[c])[:_KMAX])]
        if _GRAPH == "union":
            _new = {c: sorted(set(parents[c]) | set(_new[c]), key=cols.index) for c in cols}
    for c in cols:
        parents[c] = list(_new[c])
    par_idx[:] = [[cols.index(p) for p in parents[c]] for c in cols]
    models[:] = _fit_models()
    EDGES = [(p, c) for c in cols for p in parents[c]]
_new_edges = {(p, c) for c in cols for p in parents[c]}
_graph_info = dict(graph=_GRAPH, kmax=_KMAX, n_doc_edges=len(_doc_edges), n_edges=len(_new_edges),
                   shared_with_doc=len(_new_edges & _doc_edges), parents={c: parents[c] for c in cols})
print("graph %s: %d edges (doc %d, shared %d)" % (_GRAPH, len(_new_edges), len(_doc_edges),
                                                 len(_new_edges & _doc_edges)), flush=True)
# v22: sensitivity runs. CULPRIT_RIDGE / CULPRIT_CLIP replace the frozen ridge (1e-3) and clipping point (2.5).
_SENS = {k: float(os.environ[e]) for k, e in (("RIDGE", "CULPRIT_RIDGE"), ("CLIP", "CULPRIT_CLIP")) if e in os.environ}
if _SENS:
    RIDGE, CLIP = _SENS.get("RIDGE", RIDGE), _SENS.get("CLIP", CLIP)
    models[:] = _fit_models()
    print("sensitivity:", _SENS, flush=True)
# v31: shape of the support box. CULPRIT_BOX=q<x>: training quantiles x and 1 - x in place of [min, max];
# CULPRIT_BOX=m<x>: [min, max] widened by x training standard deviations on each side. Default: the frozen [min, max].
_BOX = os.environ.get("CULPRIT_BOX", "")
if _BOX:
    _x = float(_BOX[1:])
    if _BOX[0] == "q":
        zlo, zhi = np.quantile(fit_raw, _x, axis=0), np.quantile(fit_raw, 1 - _x, axis=0)
    else:
        assert _BOX[0] == "m"
        zlo, zhi = fit_raw.min(0) - _x * fit_raw.std(0), fit_raw.max(0) + _x * fit_raw.std(0)
    print("support box %s" % _BOX, flush=True)
# v24: scope of the support rule. parents = the frozen rule; anc = every ancestor of the metric in G.
_SUPPORT = os.environ.get("CULPRIT_SUPPORT", "parents")
assert _SUPPORT in ("parents", "anc")
_sup_idx = [list(x) for x in par_idx]
if _SUPPORT == "anc":
    _pi = [set(x) for x in par_idx]
    _sup_idx = []
    for j in range(d):
        seen, front = set(_pi[j]), set(_pi[j])
        while front:
            front = set().union(*[_pi[c] for c in front]) - seen - {j}
            seen |= front
        _sup_idx.append(sorted(seen - {j}))
    print("support scope anc: mean metrics checked %.1f (parents %.1f)" % (
        np.mean([len(x) for x in _sup_idx]), np.mean([len(x) for x in _pi])), flush=True)
# v26: stage-1 variants. CULPRIT_H0=1: statistics of Theorem 2 (no coefficient-error correction). CULPRIT_MEAN=kept:
# the mean test runs on the steps the support rule keeps. CULPRIT_MODEL=gbm: gradient-boosted trees on the same
# inputs replace least squares (fit on the first 80% of the pooled training rows, moments on the last 20%).
_H0 = os.environ.get("CULPRIT_H0", "0") == "1"
_MEAN_KEPT = os.environ.get("CULPRIT_MEAN", "off") == "kept"
_MODEL = os.environ.get("CULPRIT_MODEL", "linear")
assert _MODEL in ("linear", "gbm")
if _H0:
    for _m in models:
        _k = _m["G"].shape[0]
        _m["G"], _m["Ginv"] = 1e-12 * np.eye(_k), 1e12 * np.eye(_k)


_RC = {}


def _resid(Z, j, A):
    # with tree models, the residuals of an array are computed once per metric and reused by later calls on it
    m = models[j]
    if "pred" not in m:
        return Z[K0:, j] - A @ m["beta"]
    key = (id(Z), j)
    if key not in _RC:
        _RC[key] = (Z, Z[K0:, j] - m["pred"](A))
    return _RC[key][1]


def _Lm(mw):
    return np.maximum((~mw).sum(1), 1) if (_MEAN_KEPT and mw is not None) else L


if _MODEL == "gbm":
    from sklearn.ensemble import HistGradientBoostingRegressor
    _rng = np.random.default_rng(0)
    for _j in range(d):
        _As, _ys = [], []
        for _Z in train.values():
            if len(_Z) > K0 + 1:
                _As.append(design(_Z, _j))
                _ys.append(_Z[K0:, _j])
        _A, _y = np.vstack(_As), np.concatenate(_ys)
        _perm = _rng.permutation(len(_y))
        _fit_i, _mom_i = _perm[:int(0.8 * len(_y))][:60000], _perm[int(0.8 * len(_y)):]
        if _y[_fit_i].std() < 1e-9:
            _pred = (lambda c: (lambda A_: np.full(len(A_), c)))(float(_y[_fit_i].mean()))
        else:
            _pred = HistGradientBoostingRegressor(max_iter=60, max_depth=4, learning_rate=0.15, random_state=0).fit(_A[_fit_i], _y[_fit_i]).predict
        _r = _y[_mom_i] - _pred(_A[_mom_i])
        _s = max(_r.std(), 1e-6)
        _e = _r / _s
        _psi, _q = np.clip(_e, -CLIP, CLIP), np.minimum(_e ** 2, CLIP ** 2)
        models[_j].update(pred=_pred, s=_s, robust=True, m_psi2=max(float(np.mean(_psi ** 2)), 1e-6),
                          m_q=float(np.mean(_q)), v_q=max(float(np.var(_q)), 1e-6))
print("stage-1 variant: H0 %s, mean %s, model %s" % (_H0, "kept" if _MEAN_KEPT else "off", _MODEL), flush=True)
'''
anchor = ('print("fit %.0fs on %d rows; robust statistics for %d of %d metrics" % (\n'
          '    time.time() - t0, len(fit_raw), sum(m["robust"] for m in models), d), flush=True)\n')
sub(anchor, anchor + SWAP)
sub('        r = Z[K0:, j] - A @ m["beta"]\n', '        r = _resid(Z, j, A)\n')
sub('            h = np.einsum("ti,ij,tj->t", A, m["G"], A)\n', '            h = 0.0 if "pred" in m else np.einsum("ti,ij,tj->t", A, m["G"], A)\n')
sub('            zm = np.clip(e, -CLIP, CLIP).sum(1) / math.sqrt(L * m["m_psi2"])\n', '            zm = np.clip(e, -CLIP, CLIP).sum(1) / np.sqrt(_Lm(mw) * m["m_psi2"])\n')
sub('            zm = rw.sum(1) / (m["s"] * np.sqrt(L + np.einsum("ni,ij,nj->n", one, m["G"], one)))\n',
    '            zm = rw.sum(1) / (m["s"] * np.sqrt(_Lm(mw) + np.einsum("ni,ij,nj->n", one, m["G"], one)))\n')
sub('                pmean = np.where(mw.any(1), 1.0, pmean)\n', '                pmean = np.where(mw.all(1) if _MEAN_KEPT else mw.any(1), 1.0, pmean)\n', count=2)
sub("""    for j in range(d):
        for p in par_idx[j]:
            for k in range(0, LAGP + 1):
                M[:, j] |= o[K0 - k:len(Z) - k, p]
    return M
""", """    for j in range(d):
        for p in _sup_idx[j]:
            for k in range(0, LAGP + 1):
                M[:, j] |= o[K0 - k:len(Z) - k, p]
    return M
""")
SJ_BLOCK = r"""
# v28: common-threshold inversion (one threshold, from the calibration values of the global statistic, for every candidate)
for _r in recs:
    if "T" in _r:
        _r["C_common"] = [g_ for g_ in gnames if pval(T_cal_empty, _r["T"][g_]) > ALPHA]
# v27: the S&J baseline (sj.py) on the same windows; a service is selected when one of its metrics is. Label-free.
if os.environ.get("CULPRIT_SJ") == "1":
    import sj as _sjm
    _LAGS, _D = 2, d * 3
    _St = np.vstack([_sjm.stack(_Zt, _LAGS) for _Zt in train.values() if len(_Zt) > _LAGS + 1])
    _mu = _St.mean(0)
    _C = np.cov(_St, rowvar=False)
    _C += 1e-6 * np.trace(_C) / _D * np.eye(_D)
    _sj = _sjm.SJ.__new__(_sjm.SJ)
    _sj.lags, _sj.d, _sj.mu, _sj.Theta = _LAGS, d, _mu, np.linalg.inv(_C)
    _sj.diag = np.diag(_sj.Theta)[:d]
    _sj.xm, _sj.xs = _mu[:d], np.sqrt(np.maximum(np.diag(_C)[:d], 1e-12))
    _unit_of = {int(k_): g_ for g_ in gnames for k_ in np.where(~masks[g_])[0]}
    _s_inj = {c_["id"]: c_["s_inj"] for c_ in cases}
    for _r in recs:
        _Z, _s0 = Zc[_r["id"]], _s_inj[_r["id"]]
        if "C" in _r and _s0 >= _LAGS and _s0 + L <= len(_Z):
            _sel = _sj.select(_Z[_s0 - _LAGS:_s0], _Z[_s0:_s0 + L], alpha=ALPHA)
            _r["sj"] = sorted({_unit_of[k_] for k_ in _sel if k_ in _unit_of})
    print("S&J: mean services selected %.2f" % np.mean([len(_r["sj"]) for _r in recs if "sj" in _r]), flush=True)
"""
sub('res["by_attack"] = recs\n', SJ_BLOCK + 'res["graph_info"] = _graph_info\nres["sens"] = _SENS\nres["support_scope"] = _SUPPORT\nres["support_box"] = _BOX or "minmax"\nres["stage1_variant"] = dict(h0=_H0, mean="kept" if _MEAN_KEPT else "off", model=_MODEL)\nres["by_attack"] = recs\n')
sub('res = dict(dataset="RCAEval RE1-OB", ', 'res = dict(dataset="RCAEval RE1-OB", evaluator="v21", ')
sub('    if k not in ("by_attack", "edges", "points"):',
    '    if k not in ("by_attack", "edges", "points", "robust_points", "graph_info", "sens", "support_scope", "support_box", "stage1_variant"):')

if os.environ.get("CULPRIT_DUMP_SRC"):
    open(os.environ["CULPRIT_DUMP_SRC"], "w").write(src)
sys.argv = [path] + sys.argv[1:]
sys.path.insert(0, HERE)
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path, "json": json})
