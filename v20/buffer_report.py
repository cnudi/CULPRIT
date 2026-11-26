"""v20: deployment-time (buffer) calibration vs the frozen attack-free calibration, from stored runs (read-only).

Usage: python3 -I buffer_report.py RESULTS_DIR OUT.json [B_TAG] [ALARM]
Per dataset and window: single-root incidents n; coverage of C (exact 95% interval); mean |C| (empty sets count 0)
and mean non-empty |C|; empty, singleton (and how often right), all-unit shares; M naming an innocent; flags on
normal windows; for buffer runs also the incidents with a full 12 h buffer and the calibration windows' attack share.
"""
import json
import os
import sys

import numpy as np
from scipy.stats import beta

RES, OUT = sys.argv[1], sys.argv[2]
BT = sys.argv[3] if len(sys.argv) > 3 else "b12"
AL = sys.argv[4] if len(sys.argv) > 4 else "onset"
FRO = {"hai": ("hai2007_L%d_unit_v9.json", "hai2007_L%d_unit_det.json"),
       "swat": ("swat/swat_L%d_v9.json", "swat/swat_L%d_det.json"),
       "wadi": ("wadi/wadi_L%d_v9.json", "wadi/wadi_L%d_det.json")}
NU = {"hai": 7, "swat": 6, "wadi": 6}


def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return [round(float(lo), 3), round(float(hi), 3)]


def summ(recs, nu, Mkey=True):
    one = [r for r in recs if r["n_roots"] == 1]
    if not one:
        return None
    cov = np.array([r["ctrls"][0] in r["C"] for r in one])
    size = np.array([len(r["C"]) for r in one])
    sing = size == 1
    out = dict(n=len(one), cov=round(float(cov.mean()), 3), ci=cp(int(cov.sum()), len(one)),
               size=round(float(size.mean()), 2),
               size_nonempty=round(float(size[size > 0].mean()), 2) if (size > 0).any() else None,
               empty=round(float((size == 0).mean()), 2), single=round(float(sing.mean()), 2),
               single_right=round(float(cov[sing].mean()), 2) if sing.any() else None,
               all_units=round(float((size == nu).mean()), 2))
    if Mkey and all("M" in r for r in one):
        out["M_innocent"] = round(float(np.mean([bool(set(r["M"]) - set(r["ctrls"])) for r in one])), 2)
    return out


res = {}
for ds in ("hai", "swat", "wadi"):
    res[ds] = {}
    for L in (10, 30, 60):
        fpath = os.path.join(RES, FRO[ds][0 if AL.startswith("onset") else 1] % L)
        bpath = os.path.join(RES, "v20", "%s_L%d_%s_%s.json" % (ds, L, BT, AL))
        row = {}
        if os.path.exists(fpath):
            f = json.load(open(fpath))
            row["frozen"] = summ(f["by_attack"], NU[ds], Mkey=False)
            row["frozen"]["flag"] = round(f["normal_test_windows"]["reject_empty_rate"], 3)
            row["frozen"]["n_check"] = f["normal_test_windows"]["n"]
            row["frozen"]["n_cal"] = f.get("n_cal")
        if os.path.exists(bpath):
            b = json.load(open(bpath))
            hist = {r["id"]: r.get("history", 0) for r in b["by_attack"]}
            row["buffer"] = summ(b["by_attack"], NU[ds])
            row["buffer"]["flag"] = round(b["normal_windows"]["flag"], 3)
            row["buffer"]["flag_ci"] = [round(x, 3) for x in b["normal_windows"]["ci"]]
            row["buffer"]["n_check"] = b["normal_windows"]["n"]
            row["buffer"]["flag_full"] = round(b["normal_windows"]["flag_full_buffer"], 3)
            row["buffer"]["n_cal_median"] = b["single"]["n_cal_median"]
            row["buffer"]["cal_attack_mean"] = round(b["buffers"]["cal_attack_mean"], 3)
            row["buffer"]["cal_attack_max"] = round(b["buffers"]["cal_attack_max"], 3)
            row["buffer"]["no_cal"] = int(sum(1 for r in b["by_attack"] if r["n_roots"] == 1 and r["n_cal"] < 9))
            full = [r for r in b["by_attack"] if r.get("history", 0) >= b["buffer_hours"] * 3600]
            row["buffer_full"] = summ(full, NU[ds])
            ge1 = [r for r in b["by_attack"] if r.get("history", 0) >= 3600]
            row["buffer_ge1h"] = summ(ge1, NU[ds])
            if "frozen" in row:                      # the same incidents under the frozen calibration
                fr = {r["id"]: r for r in f["by_attack"]}
                row["frozen_on_full"] = summ([fr[r["id"]] for r in full if r["id"] in fr], NU[ds], Mkey=False)
                one_b = {r["id"]: r for r in b["by_attack"] if r["n_roots"] == 1}
                both = [i for i in one_b if i in fr and fr[i]["n_roots"] == 1]
                cb = np.array([one_b[i]["ctrls"][0] in one_b[i]["C"] for i in both])
                cf = np.array([fr[i]["ctrls"][0] in fr[i]["C"] for i in both])
                row["paired"] = dict(n=len(both), buffer_only=int((cb & ~cf).sum()), frozen_only=int((~cb & cf).sum()))
        res[ds][L] = row

json.dump(res, open(OUT, "w"), indent=1)
hdr = "%-5s %3s | %-38s | %-52s" % ("data", "L", "frozen: n cov [ci] |C| sing(right) all flag", "buffer: cov [ci] |C| sing(right) all flag(full) n_cal att")
print(hdr)
for ds in res:
    for L, row in res[ds].items():
        f, b = row.get("frozen"), row.get("buffer")
        fs = "%2d %.2f [%.2f,%.2f] %.1f %.2f(%s) %.2f %.3f" % (f["n"], f["cov"], f["ci"][0], f["ci"][1], f["size"], f["single"],
                                                          f["single_right"], f["all_units"], f["flag"]) if f else "-"
        bs = ("%.2f [%.2f,%.2f] %.1f %.2f(%s) %.2f %.3f(%.3f) %d %.3f nocal=%d" % (
            b["cov"], b["ci"][0], b["ci"][1], b["size"], b["single"], b["single_right"], b["all_units"], b["flag"],
            b["flag_full"], b["n_cal_median"], b["cal_attack_mean"], b["no_cal"])) if b else "-"
        print("%-5s %3d | %s | %s | paired %s" % (ds, L, fs, bs, row.get("paired")))
        if row.get("buffer_full"):
            bf, ff = row["buffer_full"], row["frozen_on_full"]
            print("        full-buffer incidents n=%d: buffer cov %.2f |C| %.1f sing %.2f | frozen on same cov %.2f |C| %.1f sing %.2f" % (
                bf["n"], bf["cov"], bf["size"], bf["single"], ff["cov"], ff["size"], ff["single"]))
