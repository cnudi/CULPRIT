"""Spec v2 column rules and edge templates for RCAEval RE1-SS and RE1-TT (shared by rcaeval_spec_ss_v2.py and
rcaeval_spec_tt_v2.py).

Why v2. The v17 specs (rcaeval_spec_ss.py, rcaeval_spec_tt.py) assumed RE1-OB's columns (cpu, mem, latency per
service). RE1-SS and RE1-TT ship raw cAdvisor and Istio series instead (16-20 per container: cpu system, user and usage
counters, eight memory gauges, configuration constants, file-system counters, Istio byte quantiles, request
counters). The first run (v17, Colab, November 2026) failed on that naming: on RE1-SS every run stopped in a singular
solve, and on RE1-TT 99 of 125 fault windows had every unit's alibi statistic at the rank floor, so no unit could be
excluded. v2 was written after that failure from the column names and the training third of each case only; no v2
run, fault window, label, calibration or check window was used to write it.

Rules, applied in this order:
 1. Signals. RCAEval's own RE2/RE3 query set (docs/examples/prometheus_queries.json, phamquiluan/RCAEval @ 90b63a4),
    read off RE1's raw names; one series per signal and container:
        cpu         container-cpu-usage-seconds-total         (rate)
        mem         container-memory-working-set-bytes        (rate)
        disk-read   container-fs-reads-bytes-total            (rate)
        disk-write  container-fs-writes-bytes-total           (rate)
        workload    istio-request-total                       (rate)
        error       istio-error-total                         (rate)
        latency     latency (RCAEval's rename of latency-90), else istio-latency-90, else lat_90
        net-rx      container-network-receive-bytes-total     (rate)   RCAEval's set has no network series; these are
        net-tx      container-network-transmit-bytes-total    (rate)   kept when they name one container (rule 4)
    Every other series is another summary of one of these (cpu system and user time; memory usage, rss, cache,
    mapped-file, swap and failures; the running maximum max-usage-bytes; Istio byte quantiles; packet, error and drop
    counts) or a configuration constant (container-spec-*), and is not used.
 2. Rates. Series that integrate over time enter as their rate over the last 60 s, (x_t - x_{t-60 s}) / 60, as
    RCAEval's queries use rate(...[1m]): Prometheus counters (a "-total" series that never decreases over the
    training thirds, at least 99% of steps, and rises somewhere) and the memory working set, a gauge that integrates
    allocations and frees and so trends within a case (heap growth, page cache); as a level, the support rule would
    read such a trend as its parent leaving the fitted range (differencing an integrated series, as in Box-Jenkins
    modelling). A rate needs a full window (at least 54 of the 60 s); leading zeros (RCAEval's fill of missing
    values) and counter resets are missing. Missing rates take the last value before them; leading ones take the
    first rate of the case if it falls in the training third and 0 otherwise, so no value after the training third
    is ever moved earlier. A "-total" series that does decrease is already a rate and is used as it is.
 3. Near-constant series are dropped as RCAEval's preprocessing drops them (RCAEval/io/time_series.py: drop_constant,
    drop_near_constant with threshold 0.1), the share of values that differ from the first value being computed on
    each case's training third and averaged over cases.
 4. Units are RCAEval's to_service (the prefix before "_", "-db" folded in). A prefix with no cpu, memory, disk or
    Istio series of its own is a pod-level network aggregate named by the pod's first token (on RE1-TT, "ts"); its
    series go to the one container whose name starts with that token and a dash, and are dropped when there is not
    exactly one such container ("ts" matches every RE1-TT container).

Edge templates: rcaeval_spec_ss.py's, unchanged (callee latency/error -> caller latency/error, caller workload ->
callee workload, within a container workload -> cpu, mem, latency, error and cpu, mem -> latency; asynchronous links
carry workload only). The added disk and network series are children of their container's workload, and a callee
with no workload series of its own (a database) has its cpu, memory, disk and network driven by the caller's
workload.
"""
import numpy as np

RATE_WINDOW_S = 60.0
NEAR_CONSTANT = 0.1
COUNTER_SHARE = 0.99
SIGNALS = (
    ("cpu", ("container-cpu-usage-seconds-total", "cpu")),
    ("mem", ("container-memory-working-set-bytes", "mem")),
    ("disk-read", ("container-fs-reads-bytes-total",)),
    ("disk-write", ("container-fs-writes-bytes-total",)),
    ("workload", ("istio-request-total", "istio-requests-total", "workload")),
    ("error", ("istio-error-total", "istio-errors-total", "error")),
    ("latency", ("latency", "istio-latency-90", "lat_90")),
    ("net-rx", ("container-network-receive-bytes-total",)),
    ("net-tx", ("container-network-transmit-bytes-total",)),
)
RESOURCES = ("cpu", "mem", "disk-read", "disk-write", "net-rx", "net-tx")
LATENCY_PARENTS = ("cpu", "mem")                               # rcaeval_spec_ss.py's resources -> latency
RATE_GAUGES = ("container-memory-working-set-bytes",)
OWN = ("cpu", "mem", "disk-read", "disk-write", "workload", "error", "latency")
REPORT = {}


def split(col):
    return tuple(col.split("_", 1)) if "_" in col else (col, "")


def choose(common):
    """Rules 1 and 4, by name only: {(container, signal): raw column}, folded prefixes, dropped prefixes."""
    by_prefix = {}
    for c in common:
        p, m = split(c)
        by_prefix.setdefault(p, {})[m] = c
    chosen = {}
    for p, ms in sorted(by_prefix.items()):
        for sig, names in SIGNALS:
            for nm in names:
                if nm in ms:
                    chosen[(p, sig)] = ms[nm]
                    break
    own = sorted({p for (p, s) in chosen if s in OWN})
    fold, dropped = {}, []
    for p in sorted({p for (p, s) in chosen} - set(own)):
        cands = [q for q in own if q.startswith(p + "-")]
        if len(cands) == 1:
            fold[p] = cands[0]
        else:
            dropped.append(p)
    out = {k: v for k, v in chosen.items() if k[0] in own}
    for (p, s), c in sorted(chosen.items()):
        if p in fold and (fold[p], s) not in out:          # a container's own series beat a pod aggregate
            out[(fold[p], s)] = c
    return out, fold, dropped


def _train_slices(cases, pre):
    """The training third of each case, as rcaeval_eval.py computes it."""
    out = []
    for c in cases:
        t = c["df"]["time"].values
        s_inj = int(np.searchsorted(t, c["inject"], side="left"))
        s_pre = int(np.searchsorted(t, c["inject"] - pre, side="left"))
        out.append((s_pre, s_pre + (s_inj - s_pre) // 3))
    return out


def _is_counter(cases, sl, col):
    nonneg = steps = rises = 0
    for c, (a, b) in zip(cases, sl):
        dx = np.diff(c["df"][col].values[a:b].astype(float))
        dx = dx[np.isfinite(dx)]
        nonneg += int((dx >= 0).sum())
        rises += int((dx > 0).sum())
        steps += len(dx)
    return steps > 0 and rises > 0 and nonneg >= COUNTER_SHARE * steps


def _rate(t, x, counter=True):
    """(x_t - x_s) / (t - s) with s the earliest valid point in the last RATE_WINDOW_S seconds; NaN where undefined.
    A counter's negative change is a reset (NaN); a gauge's is a release and is kept."""
    t = t.astype(float)
    x = x.astype(float).copy()
    nz = np.flatnonzero(x != 0)
    if len(nz) == 0:
        return np.zeros_like(x)
    x[:nz[0]] = np.nan                                         # leading zeros: RCAEval's fill of missing values
    first = nz[0]
    s = np.maximum(np.searchsorted(t, t - RATE_WINDOW_S, side="left"), first)
    dt = t - t[s]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (x - x[s]) / dt
    r[(dt < 0.9 * RATE_WINDOW_S) | ~np.isfinite(r) | ((r < 0) & counter)] = np.nan   # short window, or a reset
    return r


def _fill(r, train_end):
    """Carry the last rate forward; leading missing rates take the first rate if it lies in the training third
    (index < train_end), else 0, so nothing after the training third is moved earlier."""
    ok = np.isfinite(r)
    if not ok.any():
        return np.zeros_like(r)
    first = int(np.flatnonzero(ok)[0])
    idx = np.where(ok, np.arange(len(r)), first)
    np.maximum.accumulate(idx, out=idx)
    out = r[idx]
    if first >= train_end:
        out[:first] = 0.0
    return out


def prepare(cases, common, pre, system):
    """Apply rules 1-4 to every case (in place) and return the new metric columns, named <container>_<signal>."""
    import pandas as pd
    chosen, fold, dropped = choose(common)
    sl = _train_slices(cases, pre)
    counters = sorted({c for c in chosen.values() if split(c)[1].endswith("-total") and _is_counter(cases, sl, c)})
    already_rates = sorted({c for c in chosen.values() if split(c)[1].endswith("-total")} - set(counters))
    gauges = sorted({c for c in chosen.values() if split(c)[1] in RATE_GAUGES})
    new = {}
    for c, (a, b) in zip(cases, sl):
        t = c["df"]["time"].values
        cols = {}
        for (p, s), raw in sorted(chosen.items()):
            x = c["df"][raw].values.astype(float)
            if raw in counters:
                x = _fill(_rate(t, x), b)
            elif raw in gauges:
                x = _fill(_rate(t, x, counter=False), b)
            cols[p + "_" + s] = x
        new[c["id"]] = cols
    names = sorted(new[cases[0]["id"]])
    share = {}
    for nm in names:
        v = []
        for c, (a, b) in zip(cases, sl):
            x = new[c["id"]][nm][a:b]
            v.append(float(np.mean(x != x[0])) if len(x) else 0.0)
        share[nm] = float(np.mean(v))
    keep = [nm for nm in names if share[nm] > NEAR_CONSTANT]
    for c in cases:
        df = pd.DataFrame({nm: new[c["id"]][nm] for nm in keep})
        df.insert(0, "time", c["df"]["time"].values)
        c["df"] = df
    REPORT.clear()
    REPORT.update(system=system, raw_columns=len(common), chosen={"%s_%s" % k: v for k, v in sorted(chosen.items())},
                  folded=fold, dropped_prefixes=dropped, counters_to_rates=counters, gauges_to_rates=gauges,
                  total_not_counter=already_rates,
                  near_constant_dropped={nm: share[nm] for nm in names if nm not in keep}, kept=keep)
    print("spec v2 (%s): %d raw columns -> %d signals chosen -> %d kept; 60 s rates of %d counters and %d memory "
          "gauges; %d '-total' series are not counters; folded %s; dropped prefixes %s; near-constant dropped %d" % (
              system, len(common), len(chosen), len(keep), len(counters), len(gauges), len(already_rates), fold,
              dropped, len(names) - len(keep)), flush=True)
    return keep


def edges(cols, calls, async_calls):
    K = {split(c): c for c in cols}
    E = set()

    def add(a, b):
        if a is not None and b is not None and a != b:
            E.add((a, b))

    def drive(caller, callee):
        w = K.get((caller, "workload"))
        if (callee, "workload") in K:
            add(w, K[(callee, "workload")])
        else:                                                   # a database: the caller's requests drive its resources
            for r in RESOURCES:
                add(w, K.get((callee, r)))

    for caller, callees in calls.items():
        for callee in callees:
            add(K.get((callee, "latency")), K.get((caller, "latency")))
            add(K.get((callee, "error")), K.get((caller, "error")))
            drive(caller, callee)
    for caller, callees in async_calls.items():
        for callee in callees:
            drive(caller, callee)
    for p in sorted({split(c)[0] for c in cols}):
        w = K.get((p, "workload"))
        for s in RESOURCES + ("latency", "error"):
            add(w, K.get((p, s)))
        for r in LATENCY_PARENTS:
            add(K.get((p, r)), K.get((p, "latency")))
    return sorted(E)


def resource_proposals(cols, calls):
    """Algorithm 1's proposals, as in v17: callee latency -> caller cpu and mem."""
    K = {split(c): c for c in cols}
    out = []
    for caller, callees in calls.items():
        for callee in callees:
            a = K.get((callee, "latency"))
            for m in ("cpu", "mem"):
                b = K.get((caller, m))
                if a is not None and b is not None:
                    out.append((a, b))
    return sorted(set(out))
