"""RCAEval RE1-SS (Sock Shop): graph and column rules, written from source code BEFORE any method ran on RE1-SS data
(frozen in rcaeval_spec_v17_frozen.sha256). The protocol is RE1-OB's (rcaeval_spec.py), unchanged.

Sources (read with grep, never executed):
  * microservices-demo/front-end @ 52dee65, api/endpoints.js: the front-end calls catalogue, carts, orders and user
    (customers, addresses, cards, login, register); sessions live in session-db.
  * microservices-demo/orders @ 546a10c, OrdersController.java: an order fetches the customer, address and card from
    user and the items from carts, then posts to payment and shipping; orders-db stores it.
  * microservices-demo/shipping @ 9c0fbfa and queue-master @ 7dc3372: shipping publishes "shipping-task" to rabbitmq,
    which queue-master consumes (asynchronous: no reply, so no latency flows back).
  * carts, catalogue and user keep their state in carts-db, catalogue-db and user-db.
  * RCAEval (phamquiluan/RCAEval @ 90b63a4): RE1-SS records Istio latency as <service>_istio-latency-90 (sli.py,
    tests/test_sli.py); main.py's preprocessing is applied as for RE1-OB (rcaeval_eval.read_case).

Column rules (select_columns): one latency signal per service, the first present among
  latency (RCAEval's rename of latency-90), istio-latency-90, lat_90;
other latency quantiles (latency-50 / -99 variants) are alternative summaries of the same quantity and are dropped.
cpu, mem, workload and error signals are kept; any other column is kept with no parents (own lags only).

Units are services (RCAEval's to_service: the prefix before "_", "-db" folded in, so carts-db belongs to carts).
Metric edges follow rcaeval_spec.py: callee latency/error -> caller latency/error, caller workload -> callee workload,
within a service workload -> cpu, mem, latency, error and cpu, mem -> latency; asynchronous links carry workload only.
"""
from rcaeval_spec import GAP, PRE, FAULTS, is_dag, service_of  # noqa: F401  (same protocol and unit mapping)

SYSTEM = "RE1-SS"
CALLS = {
    "front-end": ["catalogue", "carts", "orders", "user", "session-db"],
    "orders": ["carts", "user", "payment", "shipping", "orders-db"],
    "carts": ["carts-db"],
    "catalogue": ["catalogue-db"],
    "user": ["user-db"],
}
ASYNC = {"shipping": ["rabbitmq"], "rabbitmq": ["queue-master"]}
LATENCY_PREF = ("latency", "istio-latency-90", "lat_90")


def metric_of(col):
    return col.split("_", 1)[1] if "_" in col else ""


def kind_of(col):
    m = metric_of(col)
    if m in LATENCY_PREF:
        return "latency"
    if "latency" in m or m.startswith("lat_"):
        return "latency_other"
    if m in ("cpu", "mem"):
        return m
    if m in ("workload", "istio-workload", "requests", "istio-requests", "istio-request"):
        return "workload"
    if m in ("error", "errors", "istio-error", "istio-errors"):
        return "error"
    return "other"


def select_columns(cols):
    """Keep one latency signal per service (LATENCY_PREF order) and drop the other latency quantiles."""
    keep, best = [], {}
    for c in cols:
        if kind_of(c) == "latency":
            s = c.split("_")[0]
            rank = LATENCY_PREF.index(metric_of(c))
            if s not in best or rank < best[s][0]:
                best[s] = (rank, c)
    lat = {v[1] for v in best.values()}
    for c in cols:
        k = kind_of(c)
        if k == "latency_other" or (k == "latency" and c not in lat):
            continue
        keep.append(c)
    return sorted(keep)


def _by_kind(cols):
    out = {}
    for c in cols:
        out[(c.split("_")[0], kind_of(c))] = c
    return out


def edges(cols, calls=None, async_calls=None):
    calls = CALLS if calls is None else calls
    async_calls = ASYNC if async_calls is None else async_calls
    K = _by_kind(cols)
    E = set()

    def add(a, b):
        if a is not None and b is not None and a != b:
            E.add((a, b))
    for caller, callees in calls.items():
        for callee in callees:
            add(K.get((callee, "latency")), K.get((caller, "latency")))
            add(K.get((callee, "error")), K.get((caller, "error")))
            add(K.get((caller, "workload")), K.get((callee, "workload")))
    for caller, callees in async_calls.items():
        for callee in callees:
            add(K.get((caller, "workload")), K.get((callee, "workload")))
    for s in sorted({c.split("_")[0] for c in cols}):
        for m in ("cpu", "mem", "latency", "error"):
            add(K.get((s, "workload")), K.get((s, m)))
        add(K.get((s, "cpu")), K.get((s, "latency")))
        add(K.get((s, "mem")), K.get((s, "latency")))
    return sorted(E)


def resource_proposals(cols, calls=None):
    """Edges a caller's cpu and mem may need (blocked threads, buffers): callee latency -> caller cpu, mem."""
    calls = CALLS if calls is None else calls
    K = _by_kind(cols)
    out = []
    for caller, callees in calls.items():
        for callee in callees:
            a = K.get((callee, "latency"))
            for m in ("cpu", "mem"):
                b = K.get((caller, m))
                if a is not None and b is not None:
                    out.append((a, b))
    return sorted(set(out))
