"""v18 check on RE1-OB: with TAIL = floor, rcaeval_eval_v18.py must reproduce the stored runs exactly; with
TAIL = ext (ties at the rank floor broken), it reports how many cases keep the same sets.

  base   vs results/rcaeval/re1ob_L<L>.json          (the frozen v15 run)
  repair vs results/rcaeval/re1ob_L<L>_v16repair.json (v15/re1_repair.py)
For every case it compares the suspect set C, the footprint pairs S2 and k_hat.

Usage: python3 -I check_ob_v18.py RESULTS_DIR
"""
import json
import os
import sys

RES = sys.argv[1]
ok_all = True
for tail in ("floor", "ext"):
    for L in (10, 30, 60):
        for graph, stored in (("base", "re1ob_L%d.json"), ("repair", "re1ob_L%d_v16repair.json")):
            new_p = os.path.join(RES, "rcaeval_v18", "ob_L%d_%s_%s.json" % (L, graph, tail))
            old_p = os.path.join(RES, "rcaeval", stored % L)
            if not (os.path.exists(new_p) and os.path.exists(old_p)):
                print("%-5s L=%d %-6s: not run" % (tail, L, graph))
                continue
            new, old = json.load(open(new_p)), json.load(open(old_p))
            a = {r["id"]: r for r in old["by_attack"]}
            b = {r["id"]: r for r in new["by_attack"]}
            same = sum(1 for k in a if k in b and (a[k].get("C"), a[k].get("S2"), a[k].get("khat")) ==
                       (b[k].get("C"), b[k].get("S2"), b[k].get("khat")))
            ok = same == len(a) == len(b)
            if tail == "floor":
                ok_all &= ok
            print("%-5s L=%d %-6s: %d of %d cases identical; coverage %.3f -> %.3f, size %.2f -> %.2f %s" % (
                tail, L, graph, same, len(a), old["culprit_single"]["cov"], new["culprit_single"]["cov"],
                old["culprit_single"]["size"], new["culprit_single"]["size"],
                ("OK" if ok else "DIFF") if tail == "floor" else ""))
print("RE1-OB (TAIL = floor) reproduced" if ok_all else "RE1-OB (TAIL = floor): differences above (or runs missing)")
