"""v20: paired comparison of the support rule on real data: for every single-root window, covered
with the rule and without it; discordant counts and the exact two-sided McNemar p-value, per dataset (windows of the
three lengths pooled; incidents repeat across lengths, so pooled p-values are indicative) and per window length.
Usage: python3 -I mcnemar_rule.py RESULTS_DIR OUT.json"""
import json
import os
import sys

from scipy.stats import binomtest

RES, OUT = sys.argv[1:3]
OBD = os.path.join("v18b", "re1ob")
F = {"hai": ("hai2007_L%d_unit_v9.json", "hai2007_L%d_unit_v13_nosupport.json"),
     "swat": ("swat/swat_L%d_v9.json", "v18b/itrust/swat_L%d_nosupport.json"),
     "wadi": ("wadi/wadi_L%d_v9.json", "v18b/itrust/wadi_L%d_nosupport.json"),
     "re1ob": ("rcaeval/re1ob_L%d.json", os.path.join(OBD, "ob_L%d_nosupport.json"))}


def covered(path):
    x = json.load(open(os.path.join(RES, path)))
    return {r["id"]: r["ctrls"][0] in r["C"] for r in x["by_attack"] if r.get("n_roots") == 1 and "C" in r}


res = {}
for ds, (fr, fn) in F.items():
    res[ds] = {}
    tot_b = tot_c = 0
    for L in (10, 30, 60):
        a, b = covered(fr % L), covered(fn % L)
        ids = sorted(set(a) & set(b))
        only_rule = sum(a[i] and not b[i] for i in ids)
        only_none = sum(b[i] and not a[i] for i in ids)
        n_disc = only_rule + only_none
        p = binomtest(only_rule, n_disc, 0.5).pvalue if n_disc else 1.0
        res[ds][L] = dict(n=len(ids), rule_only=only_rule, none_only=only_none, p=p)
        tot_b += only_rule
        tot_c += only_none
    n_disc = tot_b + tot_c
    res[ds]["pooled"] = dict(rule_only=tot_b, none_only=tot_c,
                             p=binomtest(tot_b, n_disc, 0.5).pvalue if n_disc else 1.0)
json.dump(res, open(OUT, "w"), indent=1)
for ds, v in res.items():
    print(ds, {k: (vv["rule_only"], vv["none_only"], round(vv["p"], 3)) for k, vv in v.items()})
