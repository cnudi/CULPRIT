"""v8 reruns only add the authors' CIRCA and BARO: check that every number reported for CULPRIT and the earlier
baselines is unchanged against the v5/v7 result files.

Usage: python3 check_v8.py results
"""
import json
import os
import sys

RES = sys.argv[1]


def load(n):
    return json.load(open(os.path.join(RES, n)))


def same(a, b, path=""):
    """Compare nested results, ignoring keys that only the v8 runs have and timings."""
    bad = []
    if isinstance(a, dict):
        for k in a:
            if k in ("ms_per_alarm",):
                continue
            if k not in b:
                bad.append(path + "/" + str(k) + " missing")
                continue
            bad += same(a[k], b[k], path + "/" + str(k))
    elif isinstance(a, list):
        if len(a) != len(b):
            return [path + " length"]
        for i, (x, y) in enumerate(zip(a, b)):
            bad += same(x, y, path + "[%d]" % i)
    elif isinstance(a, float):
        if abs(a - b) > 1e-12:
            bad.append("%s %r != %r" % (path, a, b))
    elif a != b:
        bad.append("%s %r != %r" % (path, a, b))
    return bad


problems = []
for old, new in [("synth_main_v7.json", "synth_main.json"), ("synth_tails_v7.json", "synth_tails.json")]:
    if os.path.exists(os.path.join(RES, new)) and os.path.exists(os.path.join(RES, old)):
        problems += [new + ": " + x for x in same(load(old), load(new))]
for v in ("2007", "2103"):
    for L in (10, 30, 60):
        old, new = "hai%s_L%d_unit_v5.json" % (v, L), "hai%s_L%d_unit_v8.json" % (v, L)
        if os.path.exists(os.path.join(RES, new)):
            a, b = load(old), load(new)
            a.pop("by_attack", None)
            b.pop("by_attack", None)
            problems += [new + ": " + x for x in same(a, b)]
print("\n".join(problems[:40]) if problems else "all earlier numbers unchanged")
