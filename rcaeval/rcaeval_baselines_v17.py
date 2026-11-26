"""v17: RCAEval's metric-based RCA methods on RE1-OB, RE1-SS and RE1-TT, with RCAEval's own code.

Each method is called exactly as RCAEval's main.py calls it (same preprocessing, arguments and service mapping), on
one of two windows:
  default   RCAEval's protocol (main.py --length 20): the 600 rows before the injection and the 600 after it;
  L<k>      the 600 rows before the injection and the first k after it: the information CULPRIT uses (k = 10, 30, 60).
A method's ranking of metrics becomes a ranking of services with RCAEval's to_service (first occurrence kept).
RCAEval's @rca wrapper silently returns the column order when a method fails; such cases are caught and marked
failed instead of being scored.

Results are appended case by case to OUT_DIR/<system>_<method>_<protocol>.jsonl (a rerun resumes), one line per
case: id, root service, fault, rank of the root service (n_services + 1 if absent), top-10 services, seconds,
and status. No data values are written. summarize_v17.py turns these files into AC@k and label-calibrated sets.

With CULPRIT_CASES=rep1, only the first repetition of each (service, fault) pair runs (25 of 125 cases), for the
slow methods; the output file name then ends in _rep1.

Usage: python3 -I rcaeval_baselines_v17.py SYSTEM DATA_DIR OUT_DIR METHODS PROTOCOLS [BUDGET_MIN]
  SYSTEM in {ob, ss, tt}; METHODS and PROTOCOLS comma-separated (e.g. baro,circa  L10,L30,L60,default);
  BUDGET_MIN caps the minutes per (method, protocol); cases left over are reported as not run.
"""
import argparse
import contextlib
import glob
import io
import json
import os
import sys
import time

import numpy as np
import pandas as pd

SYSTEM, DATA, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
METHODS = sys.argv[4].split(",")
PROTOCOLS = sys.argv[5].split(",")
BUDGET = float(sys.argv[6]) if len(sys.argv) > 6 else 1e9
DATASET = {"ob": "re1-ob", "ss": "re1-ss", "tt": "re1-tt"}[SYSTEM]
# the entry service's latency (RCAEval's sli.py; its path markers do not match the Zenodo folder names, so it is
# given here); only MicroCause and CloudRanger use it
SLI = {"ob": ["frontend_latency", "frontend_1"], "ss": ["front-end_istio-latency-90", "front-end_lat_90"],
       "tt": ["ts-ui-dashboard_latency"]}[SYSTEM]
PRE_ROWS = 600
os.makedirs(OUT, exist_ok=True)

if os.environ.get("RCAEVAL_SRC"):                          # local tests only: a source checkout, appended last
    sys.path.append(os.environ["RCAEVAL_SRC"])
    sys.path.append(os.environ.get("TQDM_SRC", ""))
import RCAEval.e2e as E2E                                  # noqa: E402  (installed package, pinned in the notebook)
from RCAEval.benchmark.scoring import to_service           # noqa: E402


def service_ranks(ranks):
    out = []
    for r in ranks:
        s = to_service(str(r))
        if s not in out:
            out.append(s)
    return out


def load_case(p):
    """main.py's preprocessing, in its order, up to the split at the injection."""
    data = pd.read_csv(p)
    if "time.1" in data:
        data = data.drop(columns=["time.1"])
    data = data.loc[:, ~data.columns.str.endswith("_latency-50")]
    data = data.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    rep_dir = os.path.dirname(p)
    inject = int(open(os.path.join(rep_dir, "inject_time.txt")).readlines()[0].strip())
    return data, inject


paths = sorted(glob.glob(os.path.join(DATA, "**", "data.csv"), recursive=True))
assert paths, "no data.csv under " + DATA
if os.environ.get("CULPRIT_CASES") == "rep1":               # the first repetition of every (service, fault) pair
    paths = [p for p in paths if os.path.basename(os.path.dirname(p)) == "1"]
t_start = time.time()
for method in METHODS:
    if not hasattr(E2E, method):
        print("method %s is not available in this RCAEval install; skipped" % method, flush=True)
        continue
    func = getattr(E2E, method)
    for proto in PROTOCOLS:
        post = PRE_ROWS if proto == "default" else int(proto[1:])
        tag = "_rep1" if os.environ.get("CULPRIT_CASES") == "rep1" else ""
        out_path = os.path.join(OUT, "%s_%s_%s%s.jsonl" % (SYSTEM, method, proto, tag))
        done = set()
        if os.path.exists(out_path):
            done = {r["id"] for r in map(json.loads, filter(str.strip, open(out_path)))
                    if r.get("status") != "not_run_budget"}
        t0 = time.time()
        n_new = 0
        for p in paths:
            rep_dir = os.path.dirname(p)
            sf = os.path.basename(os.path.dirname(rep_dir))
            service, fault = sf.rsplit("_", 1)
            cid = "%s_%s_%s" % (service, fault, os.path.basename(rep_dir))
            if cid in done:
                continue
            if (time.time() - t0) / 60 > BUDGET:
                with open(out_path, "a") as f:
                    f.write(json.dumps(dict(id=cid, service=service, fault=fault, status="not_run_budget")) + "\n")
                continue
            data, inject = load_case(p)
            normal_df = data[data["time"] < inject].tail(PRE_ROWS)
            anomal_df = data[data["time"] >= inject].head(post)
            data = pd.concat([normal_df, anomal_df], ignore_index=True)
            num_node = len(data.columns) - 1
            data = data.rename(columns={c: c.replace("_latency-90", "_latency") for c in data.columns
                                        if c.endswith("_latency-90")})
            sli = next((c for c in SLI if c in data.columns), None)
            n_services = len({to_service(c) for c in data.columns if c != "time"})
            run_args = argparse.Namespace(root_path=os.getcwd(), data_path=p)
            rec = dict(id=cid, service=service, fault=fault, n_services=n_services, post_rows=int(len(anomal_df)))
            err = io.StringIO()
            ts = time.time()
            try:
                with contextlib.redirect_stderr(err):
                    out = func(data, inject, dataset=DATASET, anomalies=None, dk_select_useful=False, sli=sli,
                               verbose=False, n_iter=num_node, args=run_args)
                ranks = service_ranks(out.get("ranks") or [])
                msg = err.getvalue()
                failed = "returning the unranked column order" in msg
                rec.update(status="fallback" if failed else "ok",
                           rank=(ranks.index(service) + 1) if service in ranks else n_services + 1,
                           top=ranks[:10], stderr=msg[-300:] if failed else "")
            except Exception as e:                   # noqa: BLE001  (a method's failure is recorded, not fatal)
                rec.update(status="error", error="%s: %s" % (type(e).__name__, str(e)[:300]))
            rec["seconds"] = round(time.time() - ts, 3)
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            n_new += 1
        print("%s %s %s: %d new cases in %.0fs (total %.0fs)" % (SYSTEM, method, proto, n_new, time.time() - t0,
                                                                time.time() - t_start), flush=True)
