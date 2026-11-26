"""v9 reruns every experiment with the authors' CIRCA after fixing its node hashes (deterministic order).  Check that
every other number is unchanged against v8, and list what changed for CIRCA.

Usage: python3 check_v9.py results
"""
import json
import os
import sys

RES = sys.argv[1]
SKIP = ("ms_per_alarm", "ms")
CIRCA_KEYS = ("root_rank_circa", "circa_tau", "rank_circa", "rank_circa_conf", "CIRCA", "circa")


def load(n):
    return json.load(open(os.path.join(RES, n)))


def walk(a, b, path=""):
    """-> (other differences, CIRCA differences)."""
    other, circ = [], []
    if isinstance(a, dict):
        for k in a:
            if k in SKIP:
                continue
            p = path + "/" + str(k)
            if not isinstance(b, dict) or k not in b:
                other.append(p + " missing")
                continue
            o, c = walk(a[k], b[k], p)
            if any(ck in str(k) for ck in CIRCA_KEYS):
                circ += o + c
            else:
                other += o
                circ += c
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            return [path + " length"], []
        for i, (x, y) in enumerate(zip(a, b)):
            o, c = walk(x, y, path + "[%d]" % i)
            other += o
            circ += c
    elif isinstance(a, float) and isinstance(b, (int, float)):
        if abs(a - b) > 1e-12 * max(1.0, abs(a)):
            other.append("%s %r -> %r" % (path, a, b))
    elif a != b:
        other.append("%s %r -> %r" % (path, a, b))
    return other, circ


pairs = [("petshop_eval_v8.json", "petshop_eval_v9.json"), ("synth_main_v8.json", "synth_main_v9.json"),
         ("synth_tails_v8.json", "synth_tails_v9.json")]
pairs += [("hai%s_L%d_unit_v8.json" % (v, L), "hai%s_L%d_unit_v9.json" % (v, L))
          for v in ("2103", "2007") for L in (10, 30, 60)]
bad = False
for old, new in pairs:
    if not (os.path.exists(os.path.join(RES, old)) and os.path.exists(os.path.join(RES, new))):
        print("%-28s not available" % new)
        continue
    other, circ = walk(load(old), load(new))
    bad |= bool(other)
    print("%-28s other changes: %d, CIRCA changes: %d" % (new, len(other), len(circ)))
    for x in other[:10]:
        print("   OTHER", x)
    for x in [c for c in circ if "/rank_circa" in c or "/circa_tau/used" in c or "rank_circa_conf" in c][:12]:
        print("   CIRCA", x)
print("every non-CIRCA number unchanged" if not bad else "SOME NON-CIRCA NUMBERS CHANGED")
