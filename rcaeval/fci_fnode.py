"""v29: an FCI-based ranking with an F-node on RE1-OB. Our own simplified variant in the spirit of PAG-RCA
(Caetano et al., arXiv:2606.20912), for which no code is public. It is NOT their method: the identification step
(CIDP) and the partial-identification bounds (Partial-CIDP) are replaced by a conditional contrast; see step 4.

Per case, on the 600 rows before the injection (F = 0) and the first L rows after it (F = 1), as the other ranking
baselines here (rcaeval_baselines_v17.py):
  1. preprocessing as RCAEval's RCD: columns constant in the joint data are dropped, the others are discretized into
     BINS = 5 ordinal bins (k-means), fitted on the joint data;
  2. an auxiliary binary column F is appended; background knowledge forbids every edge into F;
  3. FCI (causal-learn) with the chi-squared test at alpha = 0.05 (the paper's test and level), conditioning sets up
     to DEPTH = 2, returns a PAG over the metrics and F;
  4. score of a metric X: with Z the possible parents of X in the PAG without F (at most MAXZ = 2, those with the
     largest mutual information with X on the normal rows, to keep cells populated),
         score(X) = sum_z P(z | F = 1) * TV( P(X | F = 0, z), P(X | F = 1, z) ),
     with P(X | F = 0, z) replaced by P(X | F = 0) when z never occurs in the normal rows. A metric with no possibly
     directed path from F in the PAG gets score 0 (ties among those are broken by the same contrast).
  5. a service's score is the largest score of its metrics; services are ranked by score.
If causal-learn is missing (local tests only), step 3 is skipped (no parents, every metric a possible descendant) and
the status is "nopag"; such records are not results.

Records follow rcaeval_baselines_v17.py (method "fcif"), so summarize_v17.py gives AC@k and the label-calibrated cut.
No data values are written.

Usage: python3 -I fci_fnode.py DATA_DIR OUT_DIR PROTOCOLS [BUDGET_MIN]      (PROTOCOLS e.g. L10,L30,L60)
"""
import glob
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

DATA, OUT = sys.argv[1], sys.argv[2]
PROTOCOLS = sys.argv[3].split(",")
BUDGET = float(sys.argv[4]) if len(sys.argv) > 4 else 1e9
PRE_ROWS, BINS, ALPHA, DEPTH, MAXZ = 600, 5, 0.05, 2, 2
os.makedirs(OUT, exist_ok=True)
warnings.filterwarnings("ignore")

try:
    from causallearn.graph.Endpoint import Endpoint
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.search.ConstraintBased.FCI import fci
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
    HAVE_CL = True
except ImportError:
    HAVE_CL = False
    assert os.environ.get("CULPRIT_LOCAL_TEST") == "1", "causal-learn is required (pip install causal-learn)"


def service_of(col):
    """RCAEval's unit of a metric column (RCAEval/benchmark/scoring.py: to_service)."""
    return col.split("_")[0].replace("-db", "")


def load_case(p):
    """RCAEval main.py's preprocessing, in its order, up to the split at the injection."""
    data = pd.read_csv(p)
    if "time.1" in data:
        data = data.drop(columns=["time.1"])
    data = data.loc[:, ~data.columns.str.endswith("_latency-50")]
    data = data.replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
    inject = int(open(os.path.join(os.path.dirname(p), "inject_time.txt")).readlines()[0].strip())
    return data, inject


def pag(D):
    """FCI on the integer matrix D whose last column is F. Returns (possible parents without F, possible descendants
    of F) as index lists, and the number of metrics adjacent to F."""
    d = D.shape[1]
    if not HAVE_CL:
        return [[] for _ in range(d - 1)], set(range(d - 1)), -1
    names = ["X%d" % (i + 1) for i in range(d)]
    bk = BackgroundKnowledge()
    for i in range(d - 1):
        bk.add_forbidden_by_node(GraphNode(names[i]), GraphNode(names[d - 1]))
    out = fci(D, "chisq", ALPHA, depth=DEPTH, max_path_length=3, verbose=False, background_knowledge=bk,
              show_progress=False)
    g = out[0]
    nodes = g.get_nodes()
    idx = {n.get_name(): i for i, n in enumerate(nodes)}
    assert sorted(idx) == sorted(names), "unexpected node names from causal-learn"
    pos = {n.get_name(): names.index(n.get_name()) for n in nodes}

    def may_point(a, b):          # an edge a *-* b that can be a -> b: no arrowhead at a, no tail at b
        if not g.is_adjacent_to(a, b):
            return False
        return g.get_endpoint(b, a) != Endpoint.ARROW and g.get_endpoint(a, b) != Endpoint.TAIL

    by_pos = {pos[n.get_name()]: n for n in nodes}
    poss_pa = [[j for j in range(d - 1) if j != i and may_point(by_pos[j], by_pos[i])] for i in range(d - 1)]
    reach, stack = set(), [d - 1]
    while stack:
        a = stack.pop()
        for b in range(d - 1):
            if b not in reach and may_point(by_pos[a], by_pos[b]):
                reach.add(b)
                stack.append(b)
    n_adj = sum(g.is_adjacent_to(by_pos[d - 1], by_pos[i]) for i in range(d - 1))
    return poss_pa, reach, int(n_adj)


def mutual_info(a, b):
    c = np.zeros((BINS, BINS))
    np.add.at(c, (a, b), 1)
    c /= c.sum()
    pa, pb = c.sum(1, keepdims=True), c.sum(0, keepdims=True)
    nz = c > 0
    return float((c[nz] * np.log(c[nz] / (pa @ pb)[nz])).sum())


def hist(x):
    h = np.bincount(x, minlength=BINS).astype(float)
    return h / h.sum()


def contrast(X0, X1, i, Z):
    """sum_z P(z | F=1) TV(P(x | F=0, z), P(x | F=1, z)); the marginal normal law where z is unseen in normal rows."""
    if not Z:
        return 0.5 * float(np.abs(hist(X0[:, i]) - hist(X1[:, i])).sum())
    k0 = (X0[:, Z] * (BINS ** np.arange(len(Z)))).sum(1)
    k1 = (X1[:, Z] * (BINS ** np.arange(len(Z)))).sum(1)
    marg = hist(X0[:, i])
    s = 0.0
    for z in np.unique(k1):
        m1 = k1 == z
        m0 = k0 == z
        p0 = hist(X0[m0, i]) if m0.any() else marg
        s += m1.mean() * 0.5 * float(np.abs(p0 - hist(X1[m1, i])).sum())
    return s


def rank_case(data, inject, post):
    normal = data[data["time"] < inject].tail(PRE_ROWS)
    anomal = data[data["time"] >= inject].head(post)
    joint = pd.concat([normal, anomal], ignore_index=True).drop(columns=["time"])
    joint = joint.loc[:, joint.nunique() > 1]
    cols = list(joint.columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        X = KBinsDiscretizer(n_bins=BINS, encode="ordinal", strategy="kmeans").fit_transform(joint.values).astype(int)
    f = np.r_[np.zeros(len(normal), int), np.ones(len(anomal), int)]
    poss_pa, reach, n_adj = pag(np.c_[X, f])
    X0, X1 = X[f == 0], X[f == 1]
    score = np.zeros(len(cols))
    for i in range(len(cols)):
        Z = sorted(poss_pa[i], key=lambda j: -mutual_info(X0[:, i], X0[:, j]))[:MAXZ]
        c = contrast(X0, X1, i, Z)
        score[i] = (1.0 + c) if i in reach else 1e-3 * c      # possible descendants of F first
    best = {}
    for c, s in zip(cols, score):
        u = service_of(c)
        best[u] = max(best.get(u, -1.0), float(s))
    ranks = sorted(best, key=lambda u: (-best[u], u))
    info = dict(n_metrics=len(cols), n_adjacent_F=n_adj, n_reach_F=len(reach), post_rows=int(len(anomal)))
    return ranks, info, {service_of(c) for c in data.columns if c != "time"}


paths = sorted(glob.glob(os.path.join(DATA, "**", "data.csv"), recursive=True))
assert paths, "no data.csv under " + DATA
t_start = time.time()
for proto in PROTOCOLS:
    post = int(proto[1:])
    out_path = os.path.join(OUT, "ob_fcif_%s.jsonl" % proto)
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
            ranks, info, units = rank_case(data, inject, post)
            rec.update(info, n_services=len(units), status="ok" if HAVE_CL else "nopag",
                       rank=(ranks.index(service) + 1) if service in ranks else len(units) + 1, top=ranks[:10])
        except Exception as e:                       # noqa: BLE001  (a failure is recorded, not fatal)
            rec.update(status="error", error="%s: %s" % (type(e).__name__, str(e)[:300]))
        rec["seconds"] = round(time.time() - ts, 3)
        with open(out_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        n_new += 1
        if n_new % 25 == 0:
            print("  %s: %d cases, %.0fs" % (proto, n_new, time.time() - t0), flush=True)
    print("fcif %s: %d new cases in %.0fs (total %.0fs)" % (proto, n_new, time.time() - t0, time.time() - t_start),
          flush=True)
