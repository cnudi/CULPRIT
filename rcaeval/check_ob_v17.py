"""v17 regression check: RE1-OB through rcaeval_eval_v17.py must reproduce the stored runs.

  base   vs results/rcaeval/re1ob_L<L>.json          (the frozen v15 run)
  repair vs results/rcaeval/re1ob_L<L>_v16repair.json (v15/re1_repair.py)
For every case it compares the suspect set C, the footprint pairs S2 and k_hat; it prints the number of cases that
match and the stored and new coverage.

Usage: python3 -I check_ob_v17.py RESULTS_DIR
"""
import json
import os
import sys

RES = sys.argv[1]
ok_all = True
for L in (10, 30, 60):
    for graph, stored in (("base", "re1ob_L%d.json"), ("repair", "re1ob_L%d_v16repair.json")):
        new_p = os.path.join(RES, "rcaeval_v17", "ob_L%d_%s.json" % (L, graph))
        old_p = os.path.join(RES, "rcaeval", stored % L)
        if not (os.path.exists(new_p) and os.path.exists(old_p)):
            print("L=%d %-6s: not run" % (L, graph))
            continue
        new, old = json.load(open(new_p)), json.load(open(old_p))
        a = {r["id"]: r for r in old["by_attack"]}
        b = {r["id"]: r for r in new["by_attack"]}
        same = sum(1 for k in a if k in b and (a[k].get("C"), a[k].get("S2"), a[k].get("khat")) ==
                   (b[k].get("C"), b[k].get("S2"), b[k].get("khat")))
        ok = same == len(a) == len(b)
        ok_all &= ok
        print("L=%d %-6s: %d of %d cases identical; coverage stored %.3f, v17 %.3f %s" % (
            L, graph, same, len(a), old["culprit_single"]["cov"], new["culprit_single"]["cov"], "OK" if ok else "DIFF"))
print("RE1-OB reproduced" if ok_all else "RE1-OB: differences above (or runs missing)")
