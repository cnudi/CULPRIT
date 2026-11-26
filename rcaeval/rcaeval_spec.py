"""RCAEval RE1-OB (Online Boutique): graph and protocol, written from documentation BEFORE any method runs on fault data.

Sources (read, never executed):
  * Online Boutique kubernetes-manifests (GoogleCloudPlatform/microservices-demo @ c7cb6d5): each service's *_ADDR
    environment variables name the services it calls.
      frontend        -> ad, cart, checkout, currency, productcatalog, recommendation, shipping (+ shoppingassistant)
      checkoutservice -> cart, currency, email, payment, productcatalog, shipping
      recommendation  -> productcatalog
      cartservice     -> redis-cart
      loadgenerator   -> frontend
  * RCAEval (phamquiluan/RCAEval @ 90b63a4): RE1 metrics are cpu, mem, workload, latency and error per service
    (RCAEval/benchmark/scoring.py); main.py drops "time.1" and the *_latency-50 columns, renames *_latency-90 to
    *_latency, maps +-inf to NaN, forward-fills and fills the rest with 0; a case directory is
    <service>_<fault>/<rep>/ with data.csv (unix seconds in "time") and inject_time.txt.

Units are services (RCAEval's own mapping: the column prefix before "_", "-db" folded in).
Metric-level edges (a parent -> child; the model reads parents at lag one, the support rule checks lags 0 and 1):
  calls caller -> callee:  callee_latency -> caller_latency, callee_error -> caller_error,
                           caller_workload -> callee_workload       (requests flow down, delays and errors flow up)
  within a service s:      s_workload -> s_cpu, s_mem, s_latency, s_error;  s_cpu -> s_latency;  s_mem -> s_latency
These edges form a DAG (workload follows the call DAG, latency and error run against it, cpu and mem sit between a
service's workload and its latency). Any other column has no parents (its own lags only).

Protocol (HAI's frozen settings otherwise: rank stage 1, own two lags + parents at lag one, ridge 1e-3, clipped
statistics when training residuals have excess kurtosis > 1, support rule "step", alpha = 0.1, k <= 2):
  normal data   the PRE = 600 s before each injection (RCAEval's own normal span), in thirds: the first trains the
                models; the second gives the stage-1 reference windows, overlapping (1 s apart), because a rank
                p-value floors at 1/(n_ref + 1) and the minimum over ~50 metrics needs n_ref >> 50 / alpha, which
                non-overlapping windows of 10 normal minutes per case cannot give; the third gives windows L + 60 s
                apart, alternately stage-2 calibration and held-out check. Each case is centred on its own training
                third and all cases share one scale (the pooled within-case standard deviation): every case is its
                own run of the system
  test window   L = 10, 30 or 60 s from the injection time on
  truth         the injected service (single root); faults cpu, mem, disk, delay, loss
  baselines     as on HAI/SWaT/WADI; CIRCA's tau_max picked by top-1 over the cases (uses labels); BARO and CIRCA learn
                on the 600 s before the injection
"""

CALLS = {
    "frontend": ["adservice", "cartservice", "checkoutservice", "currencyservice", "productcatalogservice",
                 "recommendationservice", "shippingservice", "shoppingassistantservice"],
    "checkoutservice": ["cartservice", "currencyservice", "emailservice", "paymentservice", "productcatalogservice",
                        "shippingservice"],
    "recommendationservice": ["productcatalogservice"],
    "cartservice": ["redis-cart", "redis"],
    "loadgenerator": ["frontend"],
}
PRE, GAP = 600, 60
FAULTS = ("cpu", "mem", "disk", "delay", "loss")


def service_of(col):
    """RCAEval's unit of a metric column (RCAEval/benchmark/scoring.py: to_service)."""
    return col.split("_")[0].replace("-db", "")


def metric_of(col):
    return col.split("_", 1)[1] if "_" in col else ""


def edges(cols):
    """Documented metric edges among the given columns, as (parent, child) pairs."""
    have = set(cols)
    E = set()

    def add(a, b):
        if a in have and b in have and a != b:
            E.add((a, b))
    for caller, callees in CALLS.items():
        for callee in callees:
            add(callee + "_latency", caller + "_latency")
            add(callee + "_error", caller + "_error")
            add(caller + "_workload", callee + "_workload")
    for s in sorted({service_of(c) for c in cols}):
        for m in ("cpu", "mem", "latency", "error"):
            add(s + "_workload", s + "_" + m)
        add(s + "_cpu", s + "_latency")
        add(s + "_mem", s + "_latency")
    return sorted(E)


def is_dag(E, cols):
    ch = {c: [] for c in cols}
    indeg = {c: 0 for c in cols}
    for a, b in E:
        ch[a].append(b)
        indeg[b] += 1
    stack = [c for c in cols if indeg[c] == 0]
    seen = 0
    while stack:
        c = stack.pop()
        seen += 1
        for b in ch[c]:
            indeg[b] -= 1
            if indeg[b] == 0:
                stack.append(b)
    return seen == len(cols)
