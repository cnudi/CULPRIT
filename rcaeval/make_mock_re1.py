"""Mock RCAEval RE1 archive with the real folder layout, for testing the v17 notebook outside Colab only.

It writes <service>_<fault>/<rep>/data.csv and inject_time.txt for the system's five RE1 root-cause services, with
columns named as RCAEval names them (OB: latency-50/-90; SS: istio-latency-50/-90; TT: latency-50/-90) for every
service of the spec's call graph. Values are AR(1) noise with a step in the culprit's cpu, mem or latency after the
injection. No real data is involved; results on it mean nothing.

Usage: python3 -I make_mock_re1.py SYSTEM OUT_DIR [reps]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SYSTEM, OUT = sys.argv[1], sys.argv[2]
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
spec = __import__({"ob": "rcaeval_spec", "ss": "rcaeval_spec_ss", "tt": "rcaeval_spec_tt"}[SYSTEM])
ROOTS = {"ob": ["adservice", "cartservice", "checkoutservice", "currencyservice", "productcatalogservice"],
         "ss": ["carts", "catalogue", "orders", "payment", "user"],
         "tt": ["ts-auth-service", "ts-order-service", "ts-route-service", "ts-train-service", "ts-travel-service"]}
LAT = {"ob": ("latency-50", "latency-90"), "ss": ("istio-latency-50", "istio-latency-90"),
       "tt": ("latency-50", "latency-90")}
services = sorted(set(spec.CALLS) | {s for v in spec.CALLS.values() for s in v})
cols = []
for s in services:
    cols += [s + "_cpu", s + "_mem"]
    if not s.endswith(("-db", "mongo", "mysql")) and s not in ("redis-cart", "redis", "rabbitmq"):
        cols += [s + "_" + m for m in LAT[SYSTEM]]
rng = np.random.default_rng(0)
T, INJ = 900, 600
for root in ROOTS[SYSTEM]:
    for fault in spec.FAULTS:
        for rep in range(1, REPS + 1):
            d = os.path.join(OUT, "%s_%s" % (root, fault), str(rep))
            os.makedirs(d, exist_ok=True)
            X = np.zeros((T, len(cols)))
            e = rng.standard_normal((T, len(cols)))
            for t in range(1, T):
                X[t] = 0.5 * X[t - 1] + e[t]
            X += 10.0
            target = root + ("_cpu" if fault in ("cpu", "disk") else "_mem" if fault == "mem" else "_" + LAT[SYSTEM][1])
            if target in cols:
                X[INJ:, cols.index(target)] += 6.0
            t0 = 1700000000 + rng.integers(0, 10 ** 6)
            with open(os.path.join(d, "data.csv"), "w") as f:
                f.write(",".join(["time"] + cols) + "\n")
                for t in range(T):
                    f.write(",".join([str(t0 + t)] + ["%.4f" % v for v in X[t]]) + "\n")
            open(os.path.join(d, "inject_time.txt"), "w").write(str(t0 + INJ) + "\n")
print("mock", SYSTEM, "->", OUT, len(cols), "columns")
