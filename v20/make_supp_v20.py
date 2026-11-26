"""v20: tables and numbers for deployment-time calibration and for confirmed culprits on real data (read-only).

Writes
  tables/supp_buffer_rows.tex   supplement table: attack-free (frozen) calibration vs the 12 h buffer (registered)
                                vs the buffer with tied stage-1 values broken (post hoc), per dataset and window
  tables/supp_bufferB_rows.tex  supplement table: buffer length 6 / 12 / 24 h and detector windows (12 h)
  tables/supp_M_rows.tex        supplement table: confirmed culprits M on real data (frozen calibration and buffer)
  tables/table_abl_buffer_row.tex  the paper's ablation-table row (means over the three windows)
  results/v20/numbers_v20.json  every number the text quotes
Usage: python3 -I make_supp_v20.py RESULTS_DIR TABLES_DIR
"""
import json
import os
import sys

import numpy as np
from scipy.stats import beta

RES, TAB = sys.argv[1:3]
DS = ("hai", "swat", "wadi")
NAME = {"hai": "HAI 20.07", "swat": "SWaT", "wadi": "WADI"}
NU = {"hai": 7, "swat": 6, "wadi": 6}
LS = (10, 30, 60)
FRO = {"hai": "hai2007_L%d_unit_v9.json", "swat": "swat/swat_L%d_v9.json", "wadi": "wadi/wadi_L%d_v9.json"}
FRO_DET = {"hai": "hai2007_L%d_unit_det.json", "swat": "swat/swat_L%d_det.json", "wadi": "wadi/wadi_L%d_det.json"}


def load(p):
    p = os.path.join(RES, p)
    return json.load(open(p)) if os.path.exists(p) else None


def cp(k, n):
    lo = 0.0 if k == 0 else beta.ppf(0.025, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(0.975, k + 1, n - k)
    return float(lo), float(hi)


def f2(x):
    if x is None:
        return "--"
    return "1.00" if x >= 0.9995 else ("%.2f" % x).lstrip("0") if x >= 0 else "%.2f" % x


def summ(recs, nu):
    one = [r for r in recs if r["n_roots"] == 1]
    cov = np.array([r["ctrls"][0] in r["C"] for r in one])
    size = np.array([len(r["C"]) for r in one])
    out = dict(n=len(one), k=int(cov.sum()), cov=float(cov.mean()), ci=cp(int(cov.sum()), len(one)),
               size_ne=float(size[size > 0].mean()) if (size > 0).any() else 0.0, empty=float((size == 0).mean()),
               single=float((size == 1).mean()), all_units=float((size == nu).mean()))
    return out


def frozen(ds, L, det=False):
    x = load((FRO_DET if det else FRO)[ds] % L)
    s = summ(x["by_attack"], NU[ds])
    s["flag"] = float(x["normal_test_windows"]["reject_empty_rate"])
    s["n_check"] = int(x["normal_test_windows"]["n"])
    s["n_cal"] = x.get("n_cal")
    return s


def buffer(ds, L, tag):
    x = load("v20/%s_L%d_%s.json" % (ds, L, tag))
    if x is None:
        return None
    s = summ(x["by_attack"], NU[ds])
    s["flag"] = float(x["normal_windows"]["flag"])
    s["flag_ci"] = list(x["normal_windows"]["ci"])
    s["n_check"] = int(x["normal_windows"]["n"])
    s["cal_attack"] = float(x["buffers"]["cal_attack_mean"])
    s["n_cal_median"] = float(x["single"]["n_cal_median"])
    s["no_cal"] = int(sum(1 for r in x["by_attack"] if r["n_roots"] == 1 and r["n_cal"] < 9))
    one = [r for r in x["by_attack"] if r["n_roots"] == 1]
    s["M_innocent"] = float(np.mean([bool(set(r["M"]) - set(r["ctrls"])) for r in x["by_attack"]]))
    s["M_names"] = float(np.mean([r["ctrls"][0] in r["M"] for r in one]))
    s["n_all"] = len(x["by_attack"])
    if x.get("false_alarm_windows"):
        s["fa_flag"] = x["false_alarm_windows"]["flag"]
        s["fa_per_hour"] = x["false_alarm_windows"]["per_hour"]
    return s


num = {}
rows, rowsB, rowsM = [], [], []
for ds in DS:
    num[ds] = {}
    for i, L in enumerate(LS):
        fr, b12, ext = frozen(ds, L), buffer(ds, L, "b12_onset"), buffer(ds, L, "b12_onset_ext")
        b6, b24 = buffer(ds, L, "b6_onset"), buffer(ds, L, "b24_onset")
        frd, bd = frozen(ds, L, det=True), buffer(ds, L, "b12_det")
        num[ds][L] = dict(frozen=fr, b12=b12, ext=ext, b6=b6, b24=b24, frozen_det=frd, b12_det=bd)
        lab = NAME[ds] if i == 0 else ""
        rows.append("%s & %d & %d & %s & %.1f & %s & %s & %s & [%s, %s] & %.1f & %s & %s & %s & %s & %.1f & %s \\\\" % (
            lab, L, fr["n"], f2(fr["cov"]), fr["size_ne"], f2(fr["single"]), f2(fr["flag"]),
            f2(b12["cov"]), f2(b12["ci"][0]), f2(b12["ci"][1]), b12["size_ne"], f2(b12["single"]), f2(b12["flag"]),
            f2(b12["cal_attack"]), f2(ext["cov"]), ext["size_ne"], f2(ext["flag"])))
        cells = []
        for b in (b6, b12, b24):
            cells.append("%s & %.1f & %s" % (f2(b["cov"]), b["size_ne"], f2(b["flag"])) if b else "\\pending & & ")
        rowsB.append("%s & %d & %s & %d & %s & %.1f & %s & %.1f & %s \\\\" % (
            lab, L, " & ".join(cells), bd["n"], f2(frd["cov"]), frd["size_ne"], f2(bd["cov"]), bd["size_ne"],
            f2(bd.get("fa_flag"))))
    num[ds]["pooled"] = {}
    for key in ("frozen", "b12", "ext", "b6", "b24", "frozen_det", "b12_det"):
        vals = [num[ds][L][key] for L in LS]
        if any(v is None for v in vals):
            continue
        num[ds]["pooled"][key] = dict(cov=float(np.mean([v["cov"] for v in vals])),
                                      size_ne=float(np.mean([v["size_ne"] for v in vals])),
                                      empty=float(np.mean([v["empty"] for v in vals])),
                                      single=float(np.mean([v["single"] for v in vals])),
                                      flag=float(np.mean([v["flag"] for v in vals])))

# confirmed culprits M: frozen calibration (stored M for SWaT/WADI, frozen-mode reruns for HAI) and the 12 h buffer
for ds in DS:
    for i, L in enumerate(LS):
        fm = load("v20/%s_L%d_frozen_M.json" % (ds, L))
        b = num[ds][L]["b12"]
        if fm:
            allr = fm["by_attack"]
            one = [r for r in allr if r["n_roots"] == 1]
            inn = float(np.mean([bool(set(r["M"]) - set(r["ctrls"])) for r in allr]))
            names = float(np.mean([r["ctrls"][0] in r["M"] for r in one]))
            sizeM = float(np.mean([len(r["M"]) for r in allr]))
            num[ds][L]["frozen_M"] = dict(n=len(allr), within=1 - inn, names=names, size=sizeM)
            fcell = "%d & %s & %s & %.2f" % (len(allr), f2(1 - inn), f2(names), sizeM)
        else:
            fcell = "\\pending & & &"
        rowsM.append("%s & %d & %s & %s & %s \\\\" % (NAME[ds] if i == 0 else "", L, fcell, f2(1 - b["M_innocent"]),
                                                     f2(b["M_names"])))

# RE1-OB: M from the v20 Colab rerun of the frozen evaluator (rcaeval_eval_v20.py; C, S2, p0 identical to the stored
# runs); fault-free calibration as in the paper, no buffer variant (--)
num["re1ob"] = {}
for i, L in enumerate(LS):
    fm = load("v20/re1ob/ob_L%d_v20.json" % L)
    if not fm:
        continue
    allr = [r for r in fm["by_attack"] if "M" in r]
    one = [r for r in allr if r["n_roots"] == 1]
    inn = float(np.mean([bool(set(r["M"]) - set(r["ctrls"])) for r in allr]))
    names = float(np.mean([r["ctrls"][0] in r["M"] for r in one]))
    sizeM = float(np.mean([len(r["M"]) for r in allr]))
    num["re1ob"][L] = {"frozen_M": dict(n=len(allr), within=1 - inn, names=names, size=sizeM)}
    rowsM.append("%s & %d & %d & %s & %s & %.2f & -- & -- \\\\" % ("RE1-OB" if i == 0 else "", L, len(allr),
                                                                  f2(1 - inn), f2(names), sizeM))

# the paper's ablation-table row: means over the three windows, mean non-empty size, dagger if >= 20% empty
cells = []
for ds in DS:
    p = num[ds]["pooled"]["b12"]
    cells.append("%s & %.1f%s" % (f2(p["cov"]), p["size_ne"], "$^\\dagger$" if p["empty"] >= 0.2 else ""))
abl_row = "\\quad recent 12\\,h, no labels & " + " & ".join(cells) + " & -- & -- \\\\"

os.makedirs(TAB, exist_ok=True)
open(os.path.join(TAB, "supp_buffer_rows.tex"), "w").write("% generated by v20/make_supp_v20.py\n" + "\n".join(rows) + "\n")
open(os.path.join(TAB, "supp_bufferB_rows.tex"), "w").write("% generated by v20/make_supp_v20.py\n" + "\n".join(rowsB) + "\n")
open(os.path.join(TAB, "supp_M_rows.tex"), "w").write("% generated by v20/make_supp_v20.py\n" + "\n".join(rowsM) + "\n")
open(os.path.join(TAB, "table_abl_buffer_row.tex"), "w").write("% generated by v20/make_supp_v20.py\n" + abl_row + "\n")
json.dump(num, open(os.path.join(RES, "v20", "numbers_v20.json"), "w"), indent=1)
print("\n".join(rows)); print(); print("\n".join(rowsB)); print(); print("\n".join(rowsM)); print(); print(abl_row)
for ds in DS:
    print(ds, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in num[ds]["pooled"].items()})
