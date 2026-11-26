"""v30: the root-cause ranking of Schkoda and Janzing (AISTATS 2026) on RE1-OB, with the authors' code
(github.com/DanielaSchkoda/CyclicRCA, Apache-2.0, pinned commit in the notebook; installed as a package, never edited).

Each case is processed as the authors' experiments/run_on_rcaeval_benchmark.py does it: time index, inf to NaN,
forward fill, zeros; DropConstantColumns(1e-10), DropDuplicateColumns, Standardize fitted on the normal rows;
CyclicRCAScorer.score(normal, anomalous); a service's score is the largest score of its metrics over the anomalous
rows; services are ranked by score (their ranking averages ties; the rank stored here is that average rounded up, so a
tie never counts in the method's favour or against it by more than the tie). The scorer runs with each of the
precision estimators their script uses: ShrunkCovariance ("sjshrunk"), EmpiricalCovariance ("sjemp"),
GraphicalLassoWithFallback ("sjglasso").
Windows: L<k> = the 600 rows before the injection and the first k after it, as the other ranking baselines here;
"full" = every row before and after the injection, the authors' own protocol.
Records follow rcaeval_baselines_v17.py, so summarize_v17.py gives AC@k and the label-calibrated cut. No data values
are written. With CULPRIT_LOCAL_TEST=1 and the package missing, a z-score stub runs instead (status "stub"; not results).

Usage: python -I sj_rank.py DATA_DIR OUT_DIR PROTOCOLS [BUDGET_MIN]      (PROTOCOLS e.g. L10,L30,L60,full)
"""
import glob
import json
import math
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

DATA, OUT = sys.argv[1], sys.argv[2]
PROTOCOLS = sys.argv[3].split(",")
BUDGET = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
PRE_ROWS = 600
os.makedirs(OUT, exist_ok=True)
warnings.filterwarnings("ignore")

try:
    from sklearn.covariance import EmpiricalCovariance, ShrunkCovariance
    from cyclic_root_cause_analysis.precision_estimators import GraphicalLassoWithFallback
    from cyclic_root_cause_analysis.preprocessing import (DropConstantColumns, DropDuplicateColumns,
                                                          PreprocessingPipeline, Standardize)
    from cyclic_root_cause_analysis.root_cause_scorers import CyclicRCAScorer
    HAVE = True
    METHODS = {"sjshrunk": lambda: CyclicRCAScorer(precision_learner=ShrunkCovariance()),
               "sjemp": lambda: CyclicRCAScorer(precision_learner=EmpiricalCovariance()),
               "sjglasso": lambda: CyclicRCAScorer(precision_learner=GraphicalLassoWithFallback())}
except ImportError:
    HAVE = False
    assert os.environ.get("CULPRIT_LOCAL_TEST") == "1", "the authors' package is required (see the notebook)"
    METHODS = {"sjshrunk": None}


def load_case(p):
    """The authors' loading steps (run_on_rcaeval_benchmark.py, process_folder), in their order."""
    with open(os.path.join(os.path.dirname(p), "inject_time.txt")) as f:
        inject = int(f.readlines()[0].strip())
    data = pd.read_csv(p)
    data = data.set_index("time")
    data = data.drop(columns=[c for c in data.columns if c.lower().startswith("time")], errors="ignore")
    data = data.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    return data, inject


def service_scores(make, normal, anomal):
    if not HAVE:                                            # local stub: largest absolute z-score
        sd = normal.std().replace(0, np.nan)
        scores = ((anomal - normal.mean()) / sd).abs().fillna(0)
    else:
        pre = PreprocessingPipeline([DropConstantColumns(1e-10), DropDuplicateColumns(), Standardize()])
        normal = pre.fit_transform(normal)
        anomal = pre.transform(anomal)
        scores = make().score(normal.copy(), anomal.copy())
    best = {}
    for c in scores.columns:
        u = str(c).replace("-db", "").split("_", 1)[0]
        best[u] = max(best.get(u, -np.inf), float(scores[c].max()))
    return best, int(normal.shape[1])


paths = sorted(glob.glob(os.path.join(DATA, "**", "data.csv"), recursive=True))
assert paths, "no data.csv under " + DATA
t_start = time.time()
for name, make in METHODS.items():
    for proto in PROTOCOLS:
        out_path = os.path.join(OUT, "ob_%s_%s.jsonl" % (name, proto))
        done = set()
        if os.path.exists(out_path):
            done = {r["id"] for r in map(json.loads, filter(str.strip, open(out_path)))
                    if r.get("status") != "not_run_budget"}
        t0, n_new = time.time(), 0
        for p in paths:
            rep_dir = os.path.dirname(p)
            service, fault = os.path.basename(os.path.dirname(rep_dir)).rsplit("_", 1)
            cid = "%s_%s_%s" % (service, fault, os.path.basename(rep_dir))
            if cid in done:
                continue
            if (time.time() - t0) / 60 > BUDGET:
                with open(out_path, "a") as fh:
                    fh.write(json.dumps(dict(id=cid, service=service, fault=fault, status="not_run_budget")) + "\n")
                continue
            rec = dict(id=cid, service=service, fault=fault)
            ts = time.time()
            try:
                data, inject = load_case(p)
                normal, anomal = data[data.index < inject], data[data.index >= inject]
                if proto != "full":
                    normal, anomal = normal.tail(PRE_ROWS), anomal.head(int(proto[1:]))
                best, n_feat = service_scores(make, normal, anomal)
                units = {str(c).replace("-db", "").split("_", 1)[0] for c in data.columns}
                s = pd.Series(best)
                avg_rank = float(s.rank(ascending=False)[service]) if service in s.index else len(units) + 1.0
                top = list(s.sort_values(ascending=False, kind="stable").index[:10])
                rec.update(status="ok" if HAVE else "stub", rank=int(math.ceil(avg_rank)), avg_rank=avg_rank,
                           top=top, n_services=len(units), n_features=n_feat, post_rows=int(len(anomal)),
                           all_zero=bool((s <= 0).all()))
            except Exception as e:                       # noqa: BLE001  (a failure is recorded, not fatal)
                rec.update(status="error", error="%s: %s" % (type(e).__name__, str(e)[:300]))
            rec["seconds"] = round(time.time() - ts, 3)
            with open(out_path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            n_new += 1
        print("%s %s: %d new cases in %.0fs (total %.0fs)" % (name, proto, n_new, time.time() - t0,
                                                            time.time() - t_start), flush=True)
