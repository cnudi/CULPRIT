"""v19: rcaeval_eval_v18b.py plus one more switch, read from the environment like v18b's:
  CULPRIT_ALARM=det     windows a detector opens, as on the plants (itrust/swat_eval.py ALARM=det): the detector
                        fires at the first step from the injection at which max_j |z_j| exceeds its 99.9% quantile on
                        the pooled training thirds (z standardized as the evaluator does); the window starts at the
                        step after the alarm. An incident without an alarm within DET_H = 600 s of the injection is
                        undetected and not scored. False alarms are counted on the held-out normal span of every
                        run (its reference and check thirds, which the detector never saw) as threshold crossings
                        at least L + GAP apart whose window fits before the injection; the share that CULPRIT flags
                        (p_{-emptyset} <= alpha) is measured on those inside the check third, since the reference
                        third ranks stage 1. Use it with CULPRIT_OFFICIAL=0: the authors' CIRCA and BARO read history
                        up to the window start, which would then include post-injection rows.
  Without the switch the program is rcaeval_eval_v18b.py exactly.

v18b: rcaeval_eval_v18.py plus two switches for the RE1-OB ablations and case study, read from the
environment so that the command line stays v18's:
  CULPRIT_SUPPORT=off   fault and check windows are scored without the support rule (Algorithm 1 applies the rule to
                        test windows only; calibration windows never use it), i.e. test_pvalues(support=False);
  CULPRIT_DUMP_UNITS=1  every fault-window record also stores, per unit, the alibi p-value p_{-u} (the number the
                        set C thresholds at alpha), the unit's own conformal p-value (its smallest stage-1 value
                        against the calibration windows' smallest values for that unit) and the pair p-values; the
                        result also stores the empty-set p-values of the normal check windows. Nothing else changes:
                        C, S2, k_hat and every reported number are computed exactly as in v18.

v18: CULPRIT on RCAEval RE1-OB, RE1-SS or RE1-TT with the frozen RE1-OB evaluator.

Like rcaeval_eval_v17.py, this script reads rcaeval_eval.py (frozen; never edited) and runs it with changes made as
text substitutions, all fixed before any v18 run:
  1. specification: rcaeval_spec.py (OB), rcaeval_spec_ss_v2.py (SS) or rcaeval_spec_tt_v2.py (TT); a v2 spec's
     prepare() turns RE1-SS/TT's raw cAdvisor and Istio columns into one series per signal and container, from column
     names and training thirds only (rcaeval_prep_v2.py);
  2. graph variant: base / repair / resource, exactly as in rcaeval_eval_v17.py;
  3. TAIL = ext (default): window p-values are computed in log space (norm.logsf, chi2.logsf) instead of being
     clipped at 1e-300 (chi2.logsf continued by its asymptotic series where scipy underflows), and beyond the most extreme reference window the stage-1 value keeps decreasing with the
     statistic, pi_j = 1 / ((n_ref + 1)(1 + s_j - s_max,j)) with s = -log p, instead of staying at the floor
     1 / (n_ref + 1). This breaks ties at the floor; stage 1 is still one fixed map applied alike to calibration,
     check and fault windows, so the validity argument (exchangeable windows) is unchanged.
     TAIL = floor keeps the frozen stage 1 (with OB, the run reproduces rcaeval_eval_v17.py's exactly);
  4. a matrix inverse that numpy reports singular is replaced by the pseudo-inverse, and a batched linear solve in
     the window statistics that fails (singular or non-finite) is redone with a pseudo-inverse of the same matrix
     built from A'A + ridge I (mathematically equal to the frozen inv(inv(.))); the frozen path is used whenever it
     succeeds, so runs that never failed are unchanged;
  5. diagnostics (reported only, never used by the method): the share of calibration windows at or below the rank
     floor, the metrics most often there, the number of windows that needed step 4, and the v2 column report.
Everything else (models, statistics, calibration and check windows, the support rule, alpha = 0.1, k <= 2) is
rcaeval_eval.py unchanged.

Usage: python3 -I rcaeval_eval_v18.py SYSTEM DATA_DIR OUT.json L [GRAPH] [TAIL]
  SYSTEM in {ob, ss, tt}; GRAPH in {base, repair, resource} (default base); TAIL in {ext, floor} (default ext).
  DATA_DIR holds <service>_<fault>/<rep>/data.csv and inject_time.txt (read as data only).
"""
import json
import os
import sys

SYSTEM, DATA, OUT, L = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
GRAPH = sys.argv[5] if len(sys.argv) > 5 else "base"
TAIL = sys.argv[6] if len(sys.argv) > 6 else "ext"
assert SYSTEM in ("ob", "ss", "tt"), SYSTEM
assert GRAPH in ("base", "repair", "resource"), GRAPH
assert TAIL in ("ext", "floor"), TAIL
HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = {"ob": "rcaeval_spec", "ss": "rcaeval_spec_ss_v2", "tt": "rcaeval_spec_tt_v2"}[SYSTEM]
NAME = {"ob": "RE1-OB", "ss": "RE1-SS", "tt": "RE1-TT"}[SYSTEM]
path = os.path.join(HERE, "rcaeval_eval.py")
src = open(path).read()


def sub(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old)
    src = src.replace(old, new)


# 1. specification module and its column rules
sub("from rcaeval_spec import FAULTS, GAP, PRE, edges, is_dag, service_of",
    "from %s import FAULTS, GAP, PRE, edges, is_dag, service_of\nimport %s as _SPEC" % (SPEC, SPEC))
line = 'common = sorted(set.intersection(*[set(c["df"].columns) - {"time"} for c in cases]))'
sub(line, line + '\nif hasattr(_SPEC, "prepare"):\n    common = _SPEC.prepare(cases, common)\n'
                 'elif hasattr(_SPEC, "select_columns"):\n    common = _SPEC.select_columns(common)')
# 2. graph variant, inserted before the models are fit (verbatim from rcaeval_eval_v17.py)
block = r'''
# ---- graph variant (inserted by rcaeval_eval_v18.py; fault data and labels are not used) ---------------------------
_GRAPH = %r
_INV_FALLBACK = [0]


def _inv(Mx):
    """np.linalg.inv, or the pseudo-inverse when inv reports a singular matrix (never needed on RE1-OB)."""
    try:
        return np.linalg.inv(Mx)
    except np.linalg.LinAlgError:
        _INV_FALLBACK[0] += 1
        return np.linalg.pinv(Mx)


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
json.dump(dict(graph=_GRAPH, proposals=_report, kept=_kept, n_edges=len(EDGES), units=units, n_points=d,
               spec_report=getattr(_SPEC, "REPORT", {})),
          open(sys.argv[2] + ".graph.json", "w"), indent=1)
''' % GRAPH
sub("\nmodels = []\nfor j in range(d):", "\n" + block + "\nmodels = []\nfor j in range(d):")
# 4. safe solve: keep A'A + ridge I with each model; use it only when the frozen solve fails
sub("    G = np.linalg.inv(A.T @ A + RIDGE * np.eye(A.shape[1]))", "    G = _inv(A.T @ A + RIDGE * np.eye(A.shape[1]))")
sub('models.append(dict(beta=beta, G=G, Ginv=np.linalg.inv(G), s=s, robust=kurt > 1,',
    'models.append(dict(beta=beta, G=G, Ginv=_inv(G), M=A.T @ A + RIDGE * np.eye(A.shape[1]), s=s,\n'
    '                       robust=kurt > 1,')
solve_def = r'''
_FALLBACK = [0]
_TAIL = %r
_LOG2 = math.log(2.0)


def _chi2_logsf(Q, k):
    """chi2.logsf(Q, k), continued where scipy underflows to -inf by the asymptotic series of the upper incomplete
    gamma function, log Gamma(a, y) = (a-1) log y - y + log(1 + (a-1)/y + (a-1)(a-2)/y^2) + ..., a = k/2, y = Q/2."""
    out = np.asarray(chi2.logsf(Q, k), dtype=float).copy()
    bad = ~np.isfinite(out)
    if bad.any():
        a, y = k / 2.0, np.minimum(np.asarray(Q, dtype=float)[bad], 1e300) / 2.0
        out[bad] = (a - 1) * np.log(y) - y - math.lgamma(a) + np.log1p((a - 1) / y + (a - 1) * (a - 2) / y ** 2)
    return out


def _solve(m, Aw, Atr):
    B = np.einsum("nlp,nlq->npq", Aw, Aw)
    try:
        K = np.linalg.solve(m["Ginv"][None] + B, Atr[..., None])[..., 0]
        if np.all(np.isfinite(K)):
            return K
    except np.linalg.LinAlgError:
        pass
    _FALLBACK[0] += len(Aw)
    return np.einsum("npq,nq->np", np.linalg.pinv(m["M"][None] + B), Atr)


def window_pvalues(Z, starts, support=False):''' % TAIL
sub("\ndef window_pvalues(Z, starts, support=False):", solve_def)
sub('            K = np.linalg.solve(m["Ginv"][None] + np.einsum("nlp,nlq->npq", Aw, Aw), Atr[..., None])[..., 0]',
    '            K = _solve(m, Aw, Atr)')
# 3. stage-1 tail: log-space window p-values and a continuous extension below the rank floor
if TAIL == "ext":
    sub("pmean = 2 * norm.sf(np.abs(zm))", "pmean = _LOG2 + norm.logsf(np.minimum(np.abs(zm), 1e150))", count=2)
    sub("pmean = np.where(mw.any(1), 1.0, pmean)", "pmean = np.where(mw.any(1), 0.0, pmean)", count=2)
    sub("P[:, j] = np.minimum(1, 2 * np.minimum(pmean, norm.sf(zv)))",
        "P[:, j] = np.minimum(0.0, _LOG2 + np.minimum(pmean, norm.logsf(zv)))")
    sub("P[:, j] = np.minimum(1, 2 * np.minimum(pmean, chi2.sf(Q, L)))",
        "P[:, j] = np.minimum(0.0, _LOG2 + np.minimum(pmean, _chi2_logsf(Q, L)))")
    sub("ref_sorted = np.sort(-np.log(np.maximum(ref_raw, 1e-300)), axis=0)", "ref_sorted = np.sort(-ref_raw, axis=0)")
    sub("    s_ = -np.log(np.maximum(Praw, 1e-300))", "    s_ = np.nan_to_num(-Praw, nan=0.0)")
    sub("    return (1 + ge) / (len(ref_sorted) + 1)",
        "    over = np.maximum(s_ - ref_sorted[-1][None, :], 0.0)\n"
        "    return np.where(ge == 0, 1.0 / ((len(ref_sorted) + 1) * (1.0 + over)), (1 + ge) / (len(ref_sorted) + 1))")
# 5. diagnostics (calibration windows are normal operation; nothing here feeds back into the method)
sub("T_cal_empty = P_cal.min(1)\n",
    "T_cal_empty = P_cal.min(1)\n"
    "_floor = 1.0 / (len(ref_sorted) + 1)\n"
    "_at = P_cal <= _floor * (1 + 1e-9)\n"
    "_DIAG = dict(cal_any_metric_at_floor=float(_at.any(1).mean()),\n"
    "             cal_units_at_floor_mean=float(np.mean([(np.array([T_cal[g][i] for g in gnames]) <= _floor * (1 + 1e-9)).sum()\n"
    "                                                 for i in range(n)])),\n"
    "             cal_top_floor_metrics={cols[k]: float(_at[:, k].mean()) for k in np.argsort(-_at.mean(0))[:15]\n"
    "                                    if _at[:, k].any()})\n"
    "print('diag: calibration windows with a metric at the rank floor %.3f' % _DIAG['cal_any_metric_at_floor'], flush=True)\n")
sub('res["by_attack"] = recs\n',
    'res["diag"] = dict(_DIAG, solve_fallback_windows=int(_FALLBACK[0]), inv_fallbacks=int(_INV_FALLBACK[0]), tail=_TAIL,\n'
    '                   spec_report=getattr(_SPEC, "REPORT", {}))\n'
    'res["by_attack"] = recs\n')
# names
sub('if k not in ("by_attack", "edges", "points"):', 'if k not in ("by_attack", "edges", "points", "robust_points", "diag"):')
sub('print("done %.0fs" % (time.time() - t0))',
    'print("diag", {k: v for k, v in res["diag"].items() if k != "spec_report"})\nprint("done %.0fs" % (time.time() - t0))')
sub('res = dict(dataset="RCAEval RE1-OB", ', 'res = dict(dataset="RCAEval %s", graph=%r, evaluator="v19", tail=%r, '
                                            'support=%r, alarm=%r, ' % (NAME, GRAPH, TAIL, os.environ.get("CULPRIT_SUPPORT", "on"),
                                                                        os.environ.get("CULPRIT_ALARM", "onset")))
# v18b switches
if os.environ.get("CULPRIT_SUPPORT", "on") == "off":
    sub("    return stage1(window_pvalues(Z, starts, support=True))",
        "    return stage1(window_pvalues(Z, starts, support=False))")
if os.environ.get("CULPRIT_DUMP_UNITS", "0") == "1":
    sub("        offender=off, masked=[cols[k] for k in np.where(msk)[0]], **extra,",
        "        offender=off, masked=[cols[k] for k in np.where(msk)[0]], **extra,\n"
        "        alibi_p={g: float(pval(T_cal[g], T[g])) for g in gnames},\n"
        "        own_p={g: float(pval(P_cal[:, gidx[g]].min(1), float(pc[gidx[g]].min()))) for g in gnames},\n"
        "        pair_p={'|'.join(pr): float(pval(T_cal_pair[pr], float(pc[masks[pr[0]] & masks[pr[1]]].min())))\n"
        "                for pr in pairs},")
    sub('res["by_attack"] = recs\n', 'res["null_p0"] = [float(v) for v in null_p0]\nres["by_attack"] = recs\n')

if os.environ.get("CULPRIT_ALARM", "onset") == "det":
    assert os.environ.get("CULPRIT_OFFICIAL", "0") != "1", "run the detector variant with CULPRIT_OFFICIAL=0"
    sub("fit_raw = np.vstack(list(train.values()))\nzlo, zhi = fit_raw.min(0), fit_raw.max(0)\n",
        "fit_raw = np.vstack(list(train.values()))\nzlo, zhi = fit_raw.min(0), fit_raw.max(0)\n"
        "C_DET = float(np.quantile(np.abs(fit_raw).max(axis=1), 0.999))     # v19 detector threshold\n"
        "DET_H = int(round(600 / max(step, 1e-9)))\n")
    sub("recs = []\nfor c in cases:\n    Z = Zc[c[\"id\"]]\n    s0 = c[\"s_inj\"]\n",
        "recs = []\nundetected, delays = [], []\nfor c in cases:\n    Z = Zc[c[\"id\"]]\n    s0 = c[\"s_inj\"]\n"
        "    _hits = np.where(np.abs(Z[s0:s0 + DET_H]).max(1) > C_DET)[0]\n"
        "    if len(_hits) == 0:\n"
        "        undetected.append(c[\"id\"])\n"
        "        continue\n"
        "    delays.append(int(_hits[0]))\n"
        "    s0 = s0 + int(_hits[0]) + 1\n")
    sub("null_p0 = []\n",
        "fa_p0, fa_n, fa_secs = [], 0, 0.0\n"
        "for c in cases:\n"
        "    Zf = Zc[c[\"id\"]]\n"
        "    zm = np.abs(Zf).max(1)\n"
        "    fa_secs += (c[\"s_inj\"] - c[\"t1\"]) * step\n"
        "    nxt = max(c[\"t1\"], K0 + 1)\n"
        "    for t in np.where(zm[c[\"t1\"]:c[\"s_inj\"]] > C_DET)[0] + c[\"t1\"]:\n"
        "        if t >= nxt and t + 1 + L <= c[\"s_inj\"]:\n"
        "            fa_n += 1\n"
        "            if t + 1 >= c[\"t2\"]:\n"
        "                fa_p0.append(pval(T_cal_empty, float(test_pvalues(Zf, [int(t) + 1])[0].min())))\n"
        "            nxt = t + L + GAP\n"
        "null_p0 = []\n")
    sub('res["normal_test_windows"] = dict(',
        'res["alarm"] = dict(mode="det", threshold=C_DET, horizon_s=600, n_events=len(cases), '
        'n_undetected=len(undetected), undetected=undetected, '
        'median_delay=float(np.median(delays)) if delays else 0.0, delays=delays)\n'
        'res["false_alarm_windows"] = dict(n=fa_n, per_hour=fa_n / max(fa_secs / 3600, 1e-9), n_flag_checked=len(fa_p0), '
        'reject_empty_rate=float(np.mean(np.array(fa_p0) <= ALPHA)) if fa_p0 else None)\n'
        'res["normal_test_windows"] = dict(')

if os.environ.get("CULPRIT_DUMP_SRC"):                  # the exact program that runs, for the record
    open(os.environ["CULPRIT_DUMP_SRC"], "w").write(src)
sys.argv = [path, DATA, OUT, L]
sys.path.insert(0, HERE)
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path, "json": json})
