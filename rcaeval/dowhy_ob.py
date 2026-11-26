"""v19: Budhathoki et al. (ICML 2022) on RE1-OB with DoWhy's gcm module (the authors' implementation).

For each case, an invertible structural causal model on CULPRIT's documented metric graph (rcaeval_spec.edges: callee
latency and error to the caller's, caller workload to the callee's, a service's workload to its cpu, memory, latency
and error, and cpu and memory to latency) is fit on the 600 rows before the injection: additive-noise models with
linear regressors for nodes with parents (CULPRIT's model class) and empirical distributions for the others. As in
DoWhy's microservice example, the target is the entry service's latency (frontend_latency); gcm.attribute_anomalies
attributes its information-theoretic outlier score, on up to MAX_ROWS evenly spaced rows of the window (the first L
rows from the injection), to the noise terms of its ancestors by Shapley values. A metric's score is its mean
attribution over those rows; a service's score is the largest score of its metrics; services are ranked by score
(services with no ancestor of the target last, by name). Records follow rcaeval_baselines_v17.py (method "dowhy"),
so summarize_v17.py gives AC@k and the label-calibrated cuts. No data values are written.

Shapley values are estimated by DoWhy's permutation method with N_PERM permutations (default 10) and the target's
score distribution from N_DIST samples (default 1000), to keep a case near a minute on a CPU; DoWhy's defaults
(early stopping up to 25 permutations, 3000 samples) take several minutes per case on 30-odd ancestors.

Usage: python3 -I dowhy_ob.py DATA_DIR OUT_DIR PROTOCOLS [BUDGET_MIN] [MAX_ROWS] [N_PERM] [N_DIST]
  PROTOCOLS comma-separated from L10, L30, L60; the code directory (rcaeval_spec.py) is this file's directory.
"""
import glob
import json
import os
import sys
import time
import warnings

import networkx as nx
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rcaeval_spec import FAULTS, edges, service_of  # noqa: E402

DATA, OUT = sys.argv[1], sys.argv[2]
PROTOCOLS = sys.argv[3].split(",")
BUDGET = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
MAX_ROWS = int(sys.argv[5]) if len(sys.argv) > 5 else 10
N_PERM = int(sys.argv[6]) if len(sys.argv) > 6 else 10
N_DIST = int(sys.argv[7]) if len(sys.argv) > 7 else 1000
PRE_ROWS = 600
TARGET = "frontend_latency"
os.makedirs(OUT, exist_ok=True)
warnings.filterwarnings("ignore")
os.environ.setdefault("TQDM_DISABLE", "1")

import dowhy.gcm as gcm  # noqa: E402
from dowhy.gcm.config import disable_progress_bars  # noqa: E402
from dowhy.gcm.shapley import ShapleyApproximationMethods, ShapleyConfig  # noqa: E402

disable_progress_bars()


def read_case(path):
    """RCAEval's preprocessing, as rcaeval_eval.py."""
    df = pd.read_csv(path)
    if "time.1" in df:
        df = df.drop(columns=["time.1"])
    df = df.loc[:, ~df.columns.str.endswith("_latency-50")]
    df = df.rename(columns={c: c.replace("_latency-90", "_latency") for c in df.columns if c.endswith("_latency-90")})
    return df.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)


paths = sorted(glob.glob(os.path.join(DATA, "**", "data.csv"), recursive=True))
assert paths, "no data.csv under " + DATA
for proto in PROTOCOLS:
    L = int(proto[1:])
    out_path = os.path.join(OUT, "ob_dowhy_%s.jsonl" % proto)
    done = set()
    if os.path.exists(out_path):
        done = {r["id"] for r in map(json.loads, filter(str.strip, open(out_path))) if r.get("status") != "not_run_budget"}
    t0 = time.time()
    n_new = 0
    for p in paths:
        rep_dir = os.path.dirname(p)
        service, fault = os.path.basename(os.path.dirname(rep_dir)).rsplit("_", 1)
        assert fault in FAULTS
        cid = "%s_%s_%s" % (service, fault, os.path.basename(rep_dir))
        if cid in done:
            continue
        if (time.time() - t0) / 60 > BUDGET:
            with open(out_path, "a") as f:
                f.write(json.dumps(dict(id=cid, service=service, fault=fault, status="not_run_budget")) + "\n")
            continue
        df = read_case(p)
        inject = int(open(os.path.join(rep_dir, "inject_time.txt")).read().split()[0])
        cols = [c for c in df.columns if c != "time" and df[c].std() > 0]      # constant metrics carry no evidence
        services = sorted({service_of(c) for c in df.columns if c != "time"})
        rec = dict(id=cid, service=service, fault=fault, n_services=len(services), post_rows=L)
        ts = time.time()
        try:
            normal = df[df["time"] < inject].tail(PRE_ROWS)[cols]
            window = df[df["time"] >= inject].head(L)[cols]
            if TARGET not in cols:
                raise ValueError("target %s missing or constant" % TARGET)
            g = nx.DiGraph()
            g.add_nodes_from(cols)
            g.add_edges_from(edges(cols))
            scm = gcm.InvertibleStructuralCausalModel(g)
            for node in g.nodes:
                if g.in_degree(node) == 0:
                    scm.set_causal_mechanism(node, gcm.EmpiricalDistribution())
                else:
                    scm.set_causal_mechanism(node, gcm.AdditiveNoiseModel(gcm.ml.create_linear_regressor()))
            gcm.fit(scm, normal)
            rows = np.unique(np.linspace(0, len(window) - 1, min(MAX_ROWS, len(window))).round().astype(int))
            cfg = ShapleyConfig(approximation_method=ShapleyApproximationMethods.PERMUTATION, num_permutations=N_PERM,
                                n_jobs=1)
            np.random.seed(int(time.time()) % 2 ** 31 if os.environ.get("DOWHY_RANDOM") else 2027)
            att = gcm.attribute_anomalies(scm, target_node=TARGET, anomaly_samples=window.iloc[rows],
                                          num_distribution_samples=N_DIST, shapley_config=cfg)
            node_score = {n: float(np.mean(v)) for n, v in att.items()}
            svc_score = {}
            for n, v in node_score.items():
                s = service_of(n)
                svc_score[s] = max(svc_score.get(s, -np.inf), v)
            ranked = sorted(svc_score, key=lambda s: (-svc_score[s], s))
            ranked += [s for s in services if s not in ranked]
            rec.update(status="ok", rank=(ranked.index(service) + 1) if service in ranked else len(services) + 1,
                       top=ranked[:10], n_scored=len(node_score), n_rows=int(len(rows)))
        except Exception as e:  # noqa: BLE001  (a failure is recorded, not fatal)
            rec.update(status="error", error="%s: %s" % (type(e).__name__, str(e)[:300]))
        rec["seconds"] = round(time.time() - ts, 2)
        with open(out_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        n_new += 1
        print("%s %s %s rank %s %.1fs" % (proto, cid, rec["status"], rec.get("rank"), rec["seconds"]), flush=True)
    print("dowhy %s: %d new cases in %.0fs" % (proto, n_new, time.time() - t0), flush=True)
