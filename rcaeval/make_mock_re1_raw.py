"""Mock RCAEval RE1-SS / RE1-TT archive with RE1's raw cAdvisor and Istio column names, for testing v18 outside Colab.

Columns per container mimic what RE1-SS/TT ship (names only; the values are synthetic): cumulative cpu counters
updated every 15 s, eight memory gauges (working set with a GC saw-tooth), configuration constants, fs counters for
databases, Istio byte quantiles, latency-90 and a cumulative request counter for services, and pod-level network
counters keyed by the pod's first token (TT: "ts"; SS: "front", "queue", ...). A fault after the injection raises
the culprit's cpu (cpu), memory (mem), disk writes (disk) or latency (delay, loss). No real data is involved; results
on it mean nothing.

Usage: python3 -I make_mock_re1_raw.py SYSTEM OUT_DIR [reps]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SYSTEM, OUT = sys.argv[1], sys.argv[2]
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
spec = __import__({"ss": "rcaeval_spec_ss_v2", "tt": "rcaeval_spec_tt_v2"}[SYSTEM])
ROOTS = {"ss": ["carts", "catalogue", "orders", "payment", "user"],
         "tt": ["ts-auth-service", "ts-order-service", "ts-route-service", "ts-train-service", "ts-travel-service"]}
names = sorted(set(spec.CALLS) | {s for v in spec.CALLS.values() for s in v} | set(spec.ASYNC)
               | {s for v in spec.ASYNC.values() for s in v})
if SYSTEM == "tt":
    names = [s for s in names if s != "ts-gateway-service"]          # v0.2.1 deploys no gateway
DBS = [s for s in names if s.endswith(("-db", "-mongo", "-mysql"))]
SERVICES = [s for s in names if s not in DBS and s not in ("rabbitmq",)]
CPU = ["container-cpu-system-seconds-total", "container-cpu-usage-seconds-total", "container-cpu-user-seconds-total"]
MEM = ["container-memory-cache", "container-memory-failures-total", "container-memory-mapped-file",
       "container-memory-max-usage-bytes", "container-memory-rss", "container-memory-swap",
       "container-memory-usage-bytes", "container-memory-working-set-bytes"]
SPEC = ["container-spec-cpu-quota", "container-spec-memory-limit-bytes"]
FS = ["container-fs-reads-bytes-total", "container-fs-reads-total", "container-fs-writes-bytes-total",
      "container-fs-writes-total"]
IST = ["istio-bytes-50", "istio-bytes-90", "istio-bytes-95", "istio-bytes-99", "istio-latency-90",
       "istio-request-total"]
NET = ["container-network-%s-%s" % (d, k) for d in ("receive", "transmit")
       for k in ("bytes-total", "errors-total", "packets-dropped-total", "packets-total")]
if SYSTEM == "tt":
    pods = ["ts"]
else:
    pods = sorted({s.split("-")[0] for s in names})
cols = []
for s in names:
    cols += [s + "_" + m for m in CPU + MEM + SPEC]
    if s in DBS:
        cols += [s + "_" + m for m in FS]
    if s in SERVICES:
        cols += [s + "_" + m for m in IST]
    if s == names[-1] or s.endswith("ui-dashboard") or s == "front-end":
        cols.append(s + "_istio-error-total")
cols += [p + "_" + m for p in pods for m in NET]
cols = sorted(set(cols))
ci = {c: i for i, c in enumerate(cols)}
rng = np.random.default_rng(1)
T, INJ, SCRAPE = 900, 650, 15


def ar(n, phi=0.7, sd=1.0):
    e = rng.standard_normal(n) * sd
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return x


def scrape(x):
    """A value read every SCRAPE seconds and held in between (what a 1 s query of a 15 s scrape returns)."""
    return x[(np.arange(len(x)) // SCRAPE) * SCRAPE]


for root in ROOTS[SYSTEM]:
    for fault in spec.FAULTS:
        for rep in range(1, REPS + 1):
            d = os.path.join(OUT, "%s_%s" % (root, fault), str(rep))
            os.makedirs(d, exist_ok=True)
            X = np.zeros((T, len(cols)))
            load = 20 + ar(T, 0.95, 0.5)
            lat = {s: 0.05 + 0.01 * np.abs(ar(T)) for s in SERVICES}
            for s in names:
                cpu_rate = 0.05 * (1 + 0.02 * load) + 0.005 * np.abs(ar(T))
                ws = 2e8 + np.cumsum(np.abs(rng.standard_normal(T)) * 2e4)
                ws -= 3e6 * (np.arange(T) // 120)                  # GC every two minutes
                fsw = np.abs(ar(T)) * 1e3 if s in DBS else None
                if s == root and rep > 0 and np.arange(T)[-1] >= INJ:
                    if fault == "cpu":
                        cpu_rate[INJ:] += 0.5
                    elif fault == "mem":
                        ws[INJ:] += np.cumsum(np.full(T - INJ, 5e5))
                    elif fault in ("delay", "loss") and s in lat:
                        lat[s][INJ:] += 0.2
                    elif fault == "disk":
                        cpu_rate[INJ:] += 0.1
                for m, v in (("container-cpu-usage-seconds-total", scrape(np.cumsum(cpu_rate))),
                             ("container-cpu-system-seconds-total", scrape(np.cumsum(0.3 * cpu_rate))),
                             ("container-cpu-user-seconds-total", scrape(np.cumsum(0.7 * cpu_rate))),
                             ("container-memory-working-set-bytes", scrape(ws)),
                             ("container-memory-usage-bytes", scrape(ws * 1.1)),
                             ("container-memory-rss", scrape(ws * 0.8)),
                             ("container-memory-cache", scrape(ws * 0.2)),
                             ("container-memory-mapped-file", np.full(T, 1e6)),
                             ("container-memory-max-usage-bytes", np.maximum.accumulate(scrape(ws * 1.1))),
                             ("container-memory-swap", np.zeros(T)),
                             ("container-memory-failures-total", scrape(np.cumsum(rng.poisson(2, T)))),
                             ("container-spec-cpu-quota", np.full(T, 1e5)),
                             ("container-spec-memory-limit-bytes", np.full(T, 1e9))):
                    X[:, ci[s + "_" + m]] = v
                if fsw is not None:
                    X[:, ci[s + "_container-fs-writes-bytes-total"]] = scrape(np.cumsum(fsw))
                    X[:, ci[s + "_container-fs-writes-total"]] = scrape(np.cumsum(fsw > 500))
                    X[:, ci[s + "_container-fs-reads-bytes-total"]] = 0.0
                    X[:, ci[s + "_container-fs-reads-total"]] = 0.0
            for s in SERVICES:                                     # latency flows from callees to callers
                for callee in spec.CALLS.get(s, []):
                    if callee in lat:
                        lat[s] = lat[s] + 0.3 * np.concatenate([[0], lat[callee][:-1]])
            for s in SERVICES:
                X[:, ci[s + "_istio-latency-90"]] = lat[s]
                X[:, ci[s + "_istio-request-total"]] = scrape(np.cumsum(load * (0.5 + rng.random())))
                for q, f in (("50", 1.0), ("90", 1.5), ("95", 1.7), ("99", 2.0)):
                    X[:, ci[s + "_istio-bytes-" + q]] = 500 * f + ar(T) * 10
            for c in cols:
                if c.endswith("_istio-error-total"):
                    X[:, ci[c]] = scrape(np.cumsum(rng.poisson(0.01, T)))
            for p in pods:
                for m in NET:
                    X[:, ci[p + "_" + m]] = scrape(np.cumsum(np.abs(ar(T)) * 1e3 + load * 10))
            X[:30, ci[cols[0]]] = 0.0                              # a leading run of RCAEval's zero fill
            t0 = 1700000000 + int(rng.integers(0, 10 ** 6))
            with open(os.path.join(d, "data.csv"), "w") as f:
                f.write(",".join(["time"] + cols) + "\n")
                for t in range(T):
                    f.write(",".join([str(t0 + t)] + ["%.6g" % v for v in X[t]]) + "\n")
            open(os.path.join(d, "inject_time.txt"), "w").write(str(t0 + INJ) + "\n")
print("mock raw", SYSTEM, "->", OUT, len(cols), "columns;", len(names), "containers;", "pods", pods)
