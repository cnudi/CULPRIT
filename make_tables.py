"""Write the LaTeX tables and figure data of the paper from the result files, so every number traces to a run.

Usage: python3 make_tables.py <results dir> <out dir>
"""
import json
import math
import os
import sys

import numpy as np

RES, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)


def load(name):
    return json.load(open(os.path.join(RES, name)))


ORDER = ["well-specified", "saturating", "heavy tails t(3)", "autocorrelated noise"]
main = {r["setting"]: r for r in load("synth_main.json")}
tails = {r["setting"]: r for r in load("synth_tails.json")}
agent = {s: main[s]["agent"] for s in ORDER}
agent["heavy tails t(3)"] = tails["heavy tails t(3)"]["agent"]      # agent switches to clipped statistics
pet = load("petshop_eval.json")["summary"]
# HAI 20.07 (held out, run once with the configuration fixed on 21.03), unit level, alarm windows of 10/30/60 s
HAI_L = (10, 30, 60)
# v8 runs add the authors' CIRCA and BARO; CULPRIT's numbers are identical to the v5 runs (checked in check_v8.py).
# v9 reruns them with CIRCA's node hashes fixed (its descendant adjustment visits nodes in set order, which on graphs
# with feedback loops changed its scores from run to run); every other number is identical (check_v9.py)
VER = "v9" if os.path.exists(os.path.join(RES, "hai2007_L60_unit_v9.json")) else "v8"
hai = {L: load("hai2007_L%d_unit_%s.json" % (L, VER)) for L in HAI_L}
hai_dev = {L: load("hai2103_L%d_unit_%s.json" % (L, VER)) for L in HAI_L}
# SWaT (A1, Dec 2015): run once with HAI's settings, six stages as units, 27 single-stage attacks
SWAT = os.path.exists(os.path.join(RES, "swat", "swat_L60_v9.json"))
swat = {L: load(os.path.join("swat", "swat_L%d_v9.json" % L)) for L in HAI_L} if SWAT else {}
# WADI (A2, Nov 2019 release): run once with the same settings, six units, 11 single-unit attacks
WADI = SWAT and os.path.exists(os.path.join(RES, "wadi", "wadi_L60_v9.json"))
wadi = {L: load(os.path.join("wadi", "wadi_L%d_v9.json" % L)) for L in HAI_L} if WADI else {}
HAI_KEY = {"pernode_marg_bh": "per_node_bh", "convicted_bh": "graph_residual_bh", "rank_marg_conf": "rank_marginal",
           "rank_cond_conf": "rank_graph", "culprit_inc": "culprit_inc", "culprit": "culprit_single",
           "rank_baro_conf": "rank_baro", "rank_circa_conf": "rank_circa"}

METHODS = [  # (key in synthetic results, key in PetShop results, label, uses labels)
    # v12: no citations in the labels (the Implementations paragraph cites them), so six datasets fit one column
    ("pernode_marg_bh", "per-node BH", r"Per-node BH", False),
    ("convicted_bh", "convicted BH", r"Graph-resid.\ BH", False),
    ("rank_baro_conf", "BARO", r"BARO top-$\hat q$", True),
    ("rank_circa_conf", "CIRCA", r"CIRCA top-$\hat q$", True),
    ("rank_cond_conf", "rank cond", r"Graph rank top-$\hat q$", True),
    ("culprit_inc", "CULPRIT-inc", r"\method-inc", True),
    ("culprit", "CULPRIT", r"\method", False),
]
Z95 = 1.959964


def ci_hi(p, n, z=Z95):
    """Upper end of the 95% Wilson interval of a coverage p observed on n incidents."""
    return (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def green(p, n):
    """Green iff the 95% CI of the coverage reaches the nominal 1 - alpha = 0.90 (not significantly below it)."""
    return ci_hi(p, n) >= 0.90


# incidents per cell: synthetic 4 settings x 10 seeds x 200 (types drawn uniformly: about 500 per setting and type)
N_SYN = sum(main[s]["n_test"] for s in ORDER)
N_SYN_CELL = N_SYN // (len(ORDER) * 4)


def f3(x):  # kept for reference; coverages are reported with two digits (Keogh: no spurious digits)
    return ("%.3f" % x).lstrip("0") if x < 1 else "1.00"


def f1(x):
    return "%.1f" % x


def f2(x):  # two digits everywhere: a third would be noise (500-incident cells have s.e. 0.013)
    return ("%.2f" % x).lstrip("0") if x < 0.995 else "1.00"


def synth_row(key):
    cov = float(np.mean([agent[s][key]["cov"] for s in ORDER]))
    worst = min(min(agent[s]["cov_by_kind"][key].values()) for s in ORDER)
    size = float(np.mean([agent[s][key]["size"] for s in ORDER]))
    single = float(np.mean([agent[s][key]["singleton"] for s in ORDER]))
    return cov, worst, size, single


rows = {k: synth_row(k) for k, _, _, _ in METHODS}


def hai_row(key, src=None):
    src = src or hai
    covs = [src[L][HAI_KEY[key]]["cov"] for L in HAI_L]
    return float(np.mean(covs)), float(min(covs)), float(np.mean([src[L][HAI_KEY[key]]["size"] for L in HAI_L]))


hai_rows = {k: hai_row(k) for k, _, _, _ in METHODS}
HAI_N = {L: hai[L]["n_single"] for L in HAI_L}
HAI_N_ALL = sum(HAI_N.values())   # the mean over windows is judged on the pooled count (the stricter choice)


def hai_green(key):
    covs = {L: hai[L][HAI_KEY[key]]["cov"] for L in HAI_L}
    Lw = min(covs, key=covs.get)
    return green(hai_rows[key][0], HAI_N_ALL), green(covs[Lw], HAI_N[Lw])


valid_hai = [k for k in hai_rows if all(hai_green(k))]
if SWAT:
    swat_rows = {k: hai_row(k, swat) for k, _, _, _ in METHODS}
    SW_N = {L: swat[L]["n_single"] for L in HAI_L}

    def swat_green(key):
        covs = {L: swat[L][HAI_KEY[key]]["cov"] for L in HAI_L}
        Lw = min(covs, key=covs.get)
        return green(swat_rows[key][0], sum(SW_N.values())), green(covs[Lw], SW_N[Lw])

    valid_swat = [k for k in swat_rows if all(swat_green(k))]
    best_swat_val = min(round(swat_rows[k][2], 1) for k in valid_swat) if valid_swat else None
if WADI:
    wadi_rows = {k: hai_row(k, wadi) for k, _, _, _ in METHODS}
    WA_N = {L: wadi[L]["n_single"] for L in HAI_L}

    def wadi_green(key):
        covs = {L: wadi[L][HAI_KEY[key]]["cov"] for L in HAI_L}
        Lw = min(covs, key=covs.get)
        return green(wadi_rows[key][0], sum(WA_N.values())), green(covs[Lw], WA_N[Lw])

    valid_wadi = [k for k in wadi_rows if all(wadi_green(k))]
    best_wadi_val = min(round(wadi_rows[k][2], 1) for k in valid_wadi) if valid_wadi else None
best_hai_val = min(round(hai_rows[k][2], 1) for k in valid_hai) if valid_hai else None
pet_rows = {k: (pet[pk]["cov"], pet[pk]["ci"], pet[pk]["size"]) for k, pk, _, _ in METHODS}
# smallest set among methods that meet both coverage criteria (synthetic) / whose CI reaches 0.90 (PetShop)
valid_syn = [k for k in rows if green(rows[k][0], N_SYN) and green(rows[k][1], N_SYN_CELL)]
best_syn_val = min(round(rows[k][2], 1) for k in valid_syn) if valid_syn else None
valid_pet = [k for k in pet_rows if pet_rows[k][1][1] >= 0.90]
best_pet_val = min(round(pet_rows[k][2], 1) for k in valid_pet) if valid_pet else None

lines, lines_sw, lines_wa = [], [], []
for key, pk, label, lab in METHODS:
    cov, worst, size, single = rows[key]
    pc, ci, ps = pet_rows[key]
    c1 = (r"\ok{%s}" if green(cov, N_SYN) else "%s") % f2(cov)
    c2 = (r"\ok{%s}" if green(worst, N_SYN_CELL) else "%s") % f2(worst)
    c3 = (r"\textbf{%s}" if key in valid_syn and round(size, 1) == best_syn_val else "%s") % f1(size)
    c5 = (r"\ok{%s}" if ci[1] >= 0.90 else "%s") % f2(pc)
    c6 = (r"\textbf{%s}" if key in valid_pet and round(ps, 1) == best_pet_val else "%s") % f1(ps)
    dag = r"$^\dagger$" if key == "culprit" else ""
    hc, hw, hs = hai_rows[key]
    g1, g2 = hai_green(key)
    h1 = (r"\ok{%s}" if g1 else "%s") % f2(hc)
    h2 = (r"\ok{%s}" if g2 else "%s") % f2(hw)
    h3 = (r"\textbf{%s}" if key in valid_hai and round(hs, 1) == best_hai_val else "%s") % f1(hs)
    lines.append(r"%s & %s & %s & %s & %s & %s%s & %s & %s & %s & %s \\" % (
        label, "yes" if lab else "no", c1, c2, c3, c5, dag, c6, h1, h2, h3))
    if SWAT:
        sc, sw, ss = swat_rows[key]
        q1, q2 = swat_green(key)
        s1 = (r"\ok{%s}" if q1 else "%s") % f2(sc)
        s2 = (r"\ok{%s}" if q2 else "%s") % f2(sw)
        s3 = (r"\textbf{%s}" if key in valid_swat and round(ss, 1) == best_swat_val else "%s") % f1(ss)
        lines_sw.append(lines[-1][:-3] + r" & %s & %s & %s \\" % (s1, s2, s3))
    if WADI:
        wc, ww, ws = wadi_rows[key]
        u1, u2 = wadi_green(key)
        w1 = (r"\ok{%s}" if u1 else "%s") % f2(wc)
        w2 = (r"\ok{%s}" if u2 else "%s") % f2(ww)
        w3 = (r"\textbf{%s}" if key in valid_wadi and round(ws, 1) == best_wadi_val else "%s") % f1(ws)
        lines_wa.append(lines_sw[-1][:-3] + r" & %s & %s & %s \\" % (w1, w2, w3))
    if key == "rank_cond_conf":
        lines.append(r"\midrule")
        lines_sw.append(r"\midrule")
        lines_wa.append(r"\midrule")
open(os.path.join(OUT, "table_main_rows.tex"), "w").write("\n".join(lines) + "\n")
if SWAT:
    open(os.path.join(OUT, "table_main_rows_swat.tex"), "w").write("\n".join(lines_sw) + "\n")
if WADI:   # v11: Table 4 has a WADI column group too
    open(os.path.join(OUT, "table_main_rows_swat_wadi.tex"), "w").write("\n".join(lines_wa) + "\n")

# ----------------------------------------------------------------------------- Table 4, v12 layout
# v12: |C| is the mean size of the NON-EMPTY sets, so abstentions cannot shrink it; a dagger marks cells where
# at least EMPTY_MARK of the sets are empty. Six datasets in one column: Synthetic (Cov, Min, |C|), PetShop (Cov, |C|),
# RE1-OB (Cov, Min over fault types, |C|), HAI (Cov, Min over windows, |C|), SWaT and WADI (Cov, |C|; their per-window
# coverages are in the text). Cov on real data is the mean over the 10/30/60 s windows; its CI uses the pooled count.
EMPTY_MARK = 0.20
ALPHA_T = 0.10


def syn_cond(key):
    conds, emps = [], []
    for s_ in ORDER:
        a = agent[s_][key]
        e = float(a.get("empty", 0.0))
        emps.append(e)
        conds.append(a["size"] / (1 - e) if e < 1 else float("nan"))
    return float(np.mean(conds)), float(np.mean(emps))


def loo_inc_sets(one):
    """CULPRIT-inc's leave-one-out sets (as in hai_eval.py / swat_eval.py / wadi_eval.py)."""
    m1 = len(one)
    T_root = np.array([r["T"].get(r["ctrls"][0], 0.0) for r in one])
    out = []
    for i, r in enumerate(one):
        ref = np.delete(T_root, i)
        out.append([g for g in r["T"] if (1 + (ref <= r["T"][g]).sum()) / m1 > ALPHA_T])
    return out


SET_FIELD = {"culprit": "C", "pernode_marg_bh": "bh_marg", "convicted_bh": "bh_cond"}


def plant_cond(src, key):
    """(conditional size, empty share), each the mean over the three windows."""
    conds, emps = [], []
    for L in HAI_L:
        one = [r for r in src[L]["by_attack"] if r["n_roots"] == 1]
        if key in SET_FIELD:
            sizes = np.array([len(r[SET_FIELD[key]]) for r in one])
        elif key == "culprit_inc":
            inc = loo_inc_sets(one)
            chk = float(np.mean([r["ctrls"][0] in c for r, c in zip(one, inc)]))
            assert abs(chk - src[L]["culprit_inc"]["cov"]) < 1e-9
            sizes = np.array([len(c) for c in inc])
        else:                                   # top-q rankings are never empty
            conds.append(src[L][HAI_KEY[key]]["size"])
            emps.append(0.0)
            continue
        e = sizes == 0
        emps.append(float(e.mean()))
        conds.append(float(sizes[~e].mean()) if (~e).any() else float("nan"))
    return float(np.mean(conds)), float(np.mean(emps))


syn_c = {k: syn_cond(k) for k, _, _, _ in METHODS}
pet_c = {k: (pet[pk]["size"] / (1 - pet[pk]["empty"]) if pet[pk]["empty"] < 1 else float("nan"), pet[pk]["empty"])
         for k, pk, _, _ in METHODS}
hai_c = {k: plant_cond(hai, k) for k, _, _, _ in METHODS}
swat_c = {k: plant_cond(swat, k) for k, _, _, _ in METHODS} if SWAT else {}
wadi_c = {k: plant_cond(wadi, k) for k, _, _, _ in METHODS} if WADI else {}

# RE1-OB (RCAEval): run once with HAI's settings; each record carries its fault type and per-method coverage flags
RE1 = os.path.exists(os.path.join(RES, "rcaeval", "re1ob_L60.json"))
re1 = {L: load(os.path.join("rcaeval", "re1ob_L%d.json" % L)) for L in HAI_L} if RE1 else {}
RE1_FLAG = {"pernode_marg_bh": "cov_per_node_bh", "convicted_bh": "cov_graph_residual_bh", "rank_baro_conf": "cov_rank_baro",
            "rank_circa_conf": "cov_rank_circa", "rank_cond_conf": "cov_rank_graph", "culprit_inc": "cov_culprit_inc",
            "culprit": "cov_culprit"}


RE1_MIN = os.environ.get("CULPRIT_RE1_MIN", "type")     # v20: "cell" = worst (fault type, window) cell


def re1_row(key):
    covs = [re1[L][HAI_KEY[key]]["cov"] for L in HAI_L]
    by_type = {}
    for L in HAI_L:
        for r in re1[L]["by_attack"]:
            k_ = (r["fault"], L) if RE1_MIN == "cell" else r["fault"]
            by_type.setdefault(k_, []).append(bool(r[RE1_FLAG[key]]))
    worst_type = min(by_type, key=lambda f: np.mean(by_type[f]))
    return (float(np.mean(covs)), float(np.mean(by_type[worst_type])), len(by_type[worst_type]),
            plant_cond(re1, key))


re1_rows = {k: re1_row(k) for k, _, _, _ in METHODS} if RE1 else {}
RE1_N_ALL = sum(re1[L]["n_single"] for L in HAI_L) if RE1 else 0


def fmt_size(cond_empty, bold):
    c, e = cond_empty
    txt = f1(c) if c == c else "--"
    if bold:
        txt = r"\textbf{%s}" % txt
    return txt + (r"$^\dagger$" if e >= EMPTY_MARK else "")


def best_of(valid, cmap):
    vals = [round(cmap[k][0], 1) for k in valid if cmap[k][0] == cmap[k][0]]
    return min(vals) if vals else None


sh = lambda ok, x: (r"\ok{%s}" if ok else "%s") % f2(x)
v_syn = [k for k in rows if green(rows[k][0], N_SYN) and green(rows[k][1], N_SYN_CELL)]
N_PET = int(pet["n_incidents"])          # v12: PetShop shaded with the same Wilson rule as every other cell
v_pet = [k for k in pet_rows if green(pet_rows[k][0], N_PET)]
v_hai = [k for k in hai_rows if all(hai_green(k))]
v_sw = [k for k in swat_rows if green(swat_rows[k][0], sum(SW_N.values()))] if SWAT else []
v_wa = [k for k in wadi_rows if green(wadi_rows[k][0], sum(WA_N.values()))] if WADI else []
v_re1 = [k for k in re1_rows if green(re1_rows[k][0], RE1_N_ALL) and green(re1_rows[k][1], re1_rows[k][2])] if RE1 else []
b_syn, b_pet, b_hai = best_of(v_syn, syn_c), best_of(v_pet, pet_c), best_of(v_hai, hai_c)
b_sw, b_wa = best_of(v_sw, swat_c), best_of(v_wa, wadi_c)
b_re1 = best_of(v_re1, {k: re1_rows[k][3] for k in re1_rows}) if RE1 else None
lines12 = []
for key, pk, label, lab in METHODS:
    cov, worst, _, _ = rows[key]
    cells = [sh(green(cov, N_SYN), cov), sh(green(worst, N_SYN_CELL), worst),
             fmt_size(syn_c[key], key in v_syn and round(syn_c[key][0], 1) == b_syn)]
    pc, ci, _ = pet_rows[key]
    cells += [sh(green(pc, N_PET), pc), fmt_size(pet_c[key], key in v_pet and round(pet_c[key][0], 1) == b_pet)]
    if RE1:                 # without RE1-OB results the columns are left out (main.tex: \reonefalse)
        rc, rw, rn, rcond = re1_rows[key]
        cells += [sh(green(rc, RE1_N_ALL), rc), sh(green(rw, rn), rw),
                  fmt_size(rcond, key in v_re1 and round(rcond[0], 1) == b_re1)]
    hc, hw, _ = hai_rows[key]
    g1, g2 = hai_green(key)
    cells += [sh(g1, hc), sh(g2, hw), fmt_size(hai_c[key], key in v_hai and round(hai_c[key][0], 1) == b_hai)]
    if SWAT:
        sc = swat_rows[key][0]
        cells += [sh(key in v_sw, sc), fmt_size(swat_c[key], key in v_sw and round(swat_c[key][0], 1) == b_sw)]
    if WADI:
        wc = wadi_rows[key][0]
        cells += [sh(key in v_wa, wc), fmt_size(wadi_c[key], key in v_wa and round(wadi_c[key][0], 1) == b_wa)]
    lines12.append(label + " & " + " & ".join(cells) + r" \\")
    if key == "rank_cond_conf":
        lines12.append(r"\midrule")
open(os.path.join(OUT, "table_main_rows_v12.tex"), "w").write("\n".join(lines12) + "\n")
cond_sizes = dict(synthetic=syn_c, petshop=pet_c, hai=hai_c, swat=swat_c, wadi=wadi_c,
                  re1ob={k: v[3] for k, v in re1_rows.items()} if RE1 else {})
# a readable copy for the repository: mean size of non-empty sets and share of empty sets, per method and dataset
_md = ["| Method | " + " | ".join(n for n, c in [("Synthetic", syn_c), ("PetShop", pet_c), ("RE1-OB", cond_sizes["re1ob"]),
                                                      ("HAI 20.07", hai_c), ("SWaT", swat_c), ("WADI", wadi_c)] if c) + " |"]
_md.append("|---" * (1 + sum(1 for c in (syn_c, pet_c, cond_sizes["re1ob"], hai_c, swat_c, wadi_c) if c)) + "|")
for key, _, label, _ in METHODS:
    cells = []
    for cmap in (syn_c, pet_c, cond_sizes["re1ob"], hai_c, swat_c, wadi_c):
        if cmap:
            c_, e_ = cmap[key]
            cells.append("%s (%d%% empty)" % (f1(c_) if c_ == c_ else "--", round(100 * e_)))
    name = label.replace(r"\method", "CULPRIT").replace(r"\ ", " ").replace(r"top-$\hat q$", "top-q")
    _md.append("| %s | %s |" % (name, " | ".join(cells)))
open(os.path.join(OUT, "abstention_v12.md"), "w").write("\n".join(_md) + "\n")

# ----------------------------------------------------------------------------- Table 3, v13 bold rule
# v13 (WSDM check): bold marks the smallest |C| only among fully shaded rows whose coverage, as printed, is at least
# .90, so a small set never wins on a coverage that the wide interval of a small dataset merely fails to reject.
def cov_ok(x):
    return round(x, 2) >= 0.90


v13_syn = [k for k in v_syn if cov_ok(rows[k][0])]
v13_pet = [k for k in v_pet if cov_ok(pet_rows[k][0])]
v13_hai = [k for k in v_hai if cov_ok(hai_rows[k][0])]
v13_sw = [k for k in v_sw if cov_ok(swat_rows[k][0])] if SWAT else []
v13_wa = [k for k in v_wa if cov_ok(wadi_rows[k][0])] if WADI else []
v13_re1 = [k for k in v_re1 if cov_ok(re1_rows[k][0])] if RE1 else []
b13 = dict(syn=best_of(v13_syn, syn_c), pet=best_of(v13_pet, pet_c), hai=best_of(v13_hai, hai_c),
           sw=best_of(v13_sw, swat_c), wa=best_of(v13_wa, wadi_c),
           re1=best_of(v13_re1, {k: re1_rows[k][3] for k in re1_rows}) if RE1 else None)
lines13 = []
for key, pk, label, lab in METHODS:
    cov, worst, _, _ = rows[key]
    cells = [sh(green(cov, N_SYN), cov), sh(green(worst, N_SYN_CELL), worst),
             fmt_size(syn_c[key], key in v13_syn and round(syn_c[key][0], 1) == b13["syn"])]
    pc, ci, _ = pet_rows[key]
    cells += [sh(green(pc, N_PET), pc), fmt_size(pet_c[key], key in v13_pet and round(pet_c[key][0], 1) == b13["pet"])]
    if RE1:
        rc, rw, rn, rcond = re1_rows[key]
        cells += [sh(green(rc, RE1_N_ALL), rc), sh(green(rw, rn), rw),
                  fmt_size(rcond, key in v13_re1 and round(rcond[0], 1) == b13["re1"])]
    hc, hw, _ = hai_rows[key]
    g1, g2 = hai_green(key)
    cells += [sh(g1, hc), sh(g2, hw), fmt_size(hai_c[key], key in v13_hai and round(hai_c[key][0], 1) == b13["hai"])]
    if SWAT:
        sc = swat_rows[key][0]
        cells += [sh(key in v_sw, sc), fmt_size(swat_c[key], key in v13_sw and round(swat_c[key][0], 1) == b13["sw"])]
    if WADI:
        wc = wadi_rows[key][0]
        cells += [sh(key in v_wa, wc), fmt_size(wadi_c[key], key in v13_wa and round(wadi_c[key][0], 1) == b13["wa"])]
    lines13.append(label + " & " + " & ".join(cells) + r" \\")
    if key == "rank_cond_conf":
        lines13.append(r"\midrule")
open(os.path.join(OUT, "table_main_rows_v13.tex"), "w").write("\n".join(lines13) + "\n")


# ----------------------------------------------------------------------------- v13: what an operator gets
# Innocent candidates share the alibi statistic T_{-i} ~ pi_{r*}, so sets are mostly one unit or all units. Pooled over
# the 10/30/60 s windows: share of single-unit sets and how often that unit is the culprit, share of all-unit and of
# empty sets, and the top-1 accuracy of the rankings (no labels needed for a top-1) on the same windows.
def plant_shape(src):
    one = right = allu = emp = n = 0
    top = {"rank_graph": [], "rank_circa": [], "rank_baro": []}
    for L in HAI_L:
        U = len(src[L]["components"])
        tau = src[L].get("circa_tau", {}).get("used")
        for r in src[L]["by_attack"]:
            if r["n_roots"] != 1:
                continue
            n += 1
            k = len(r["C"])
            one += k == 1
            right += k == 1 and r["ctrls"][0] in r["C"]
            allu += k == U
            emp += k == 0
            for key, fld in (("rank_graph", "root_rank"), ("rank_circa", "root_rank_circa"), ("rank_baro", "root_rank_baro")):
                v = r.get(fld)
                if isinstance(v, dict):
                    v = v.get(str(tau))
                if v is not None:
                    top[key].append(min(v) == 1)
    return dict(n=n, one=one / n, one_right=right / max(one, 1), all=allu / n, empty=emp / n,
                top1={k: (float(np.mean(v)) if v else None) for k, v in top.items()})


shape = dict(hai=plant_shape(hai))
if SWAT:
    shape["swat"] = plant_shape(swat)
if WADI:
    shape["wadi"] = plant_shape(wadi)
if RE1:
    shape["re1ob"] = plant_shape(re1)
_pi = load("petshop_eval.json")["per_incident"]
_ps = np.array([x["CULPRIT|size"] for x in _pi])
_pc = np.array([bool(x["CULPRIT|cov"]) for x in _pi])
_pn = np.array([x["n_comp"] for x in _pi])
shape["petshop"] = dict(n=len(_pi), one=float((_ps == 1).mean()), one_right=float(_pc[_ps == 1].mean()),
                        all=float((_ps == _pn).mean()), empty=float((_ps == 0).mean()), top1=pet["top1"])
shape["synthetic"] = dict(one=float(np.mean([agent[s]["culprit"]["singleton"] for s in ORDER])),
                          empty=float(np.mean([agent[s]["culprit"]["empty"] for s in ORDER])),
                          size_nonempty=syn_c["culprit"][0])
_one, _emp, _sz = shape["synthetic"]["one"], shape["synthetic"]["empty"], shape["synthetic"]["size_nonempty"]
# mean size of the non-empty sets that are not singletons, from the identity size = (one * 1 + rest * x) / non-empty
shape["synthetic"]["size_of_other_nonempty"] = (_sz * (1 - _emp) - _one) / max(1 - _emp - _one, 1e-9)

# v13: the support rule on the held-out release (same runs with the rule off; results/hai2007_L*_unit_v13_nosupport.json)
abl = {}
for L in HAI_L:
    fn = os.path.join(RES, "hai2007_L%d_unit_v13_nosupport.json" % L)
    if os.path.exists(fn):
        x = json.load(open(fn))
        abl[L] = dict(with_rule=hai[L]["culprit_single"], without_rule=x["culprit_single"],
                      normal_flag_with=hai[L]["normal_test_windows"]["reject_empty_rate"],
                      normal_flag_without=x["normal_test_windows"]["reject_empty_rate"])

# ----------------------------------------------------------------------------- stress table
g = load("synth_graph.json")["variants"]
mr = load("synth_multiroot.json")
al = load("synth_alarm.json")
lin_sat = main["saturating"]["forced_linear"]["culprit"]
gauss_t3 = main["heavy tails t(3)"]["agent"]["culprit"]          # Gaussian statistics (main run)


def srow(label, cov, size, remark, n, empty=0.0):
    """v12: size is the mean of the non-empty sets (size / (1 - empty)), daggered when empty >= EMPTY_MARK."""
    c = (r"\ok{%s}" if green(cov, n) else "%s") % f2(cov)
    return r"%s & %s & %s & %s \\" % (label, c, fmt_size((size / (1 - empty), empty), False), remark)


# known mechanisms (Theorem 3.1): the systems, seeds and incidents of Table 3, settings with independent innovations
kn = load("synth_known.json")
kn_n = sum(r["n_test"] for r in kn)
kn_cov = float(np.mean([r["known"]["culprit"]["cov"] for r in kn]))
kn_size = float(np.mean([r["known"]["culprit"]["size"] / (1 - r["known"]["culprit"]["empty"]) for r in kn]))
kn_empty = float(np.mean([r["known"]["culprit"]["empty"] for r in kn]))
kn_worst = min(min(r["known"]["cov_by_kind"]["culprit"].values()) for r in kn)
st = [srow(r"Known mechanisms (Thm.~\ref{thm:valid})", kn_cov, kn_size * (1 - kn_empty), r"worst type %s" % f2(kn_worst),
           kn_n, kn_empty)]
# detector-opened windows: incidents the detector misses are not localized (mostly stuck-at faults)
det_n = al["post"]["n"]
n_tried = sum(al["n_tried_by_kind"].values())
st.append(srow(r"Window after a detector's alarm", al["post"]["cov"], al["post"]["size"],
               r"%d\%% caught, %.1f\%% stuck-at" % (round(100.0 * det_n / n_tried),
                                                  100.0 * al["n_detected_by_kind"]["stuck"] / det_n),
               det_n, al["post"].get("empty", 0.0)))
v4 = os.path.join(RES, "v4", "synth_main.json")            # identical code without the support rule
N_SET = main["saturating"]["n_test"]
if os.path.exists(v4):
    lin_sat0 = {r["setting"]: r for r in json.load(open(v4))}["saturating"]["forced_linear"]["culprit"]
    st.append(srow("Saturating, linear model, no support rule", lin_sat0["cov"], lin_sat0["size"],
                   r"%d\%% empty" % round(100 * lin_sat0["empty"]), N_SET, lin_sat0["empty"]))
st.append(srow(r"\quad + support rule", lin_sat["cov"], lin_sat["size"],
               r"%d\%% empty" % round(100 * lin_sat["empty"]), N_SET, lin_sat["empty"]))
picks_sat = sum(p == "flex" for p in main["saturating"]["picks"])
st.append(srow(r"\quad + features chosen on normal data", agent["saturating"]["culprit"]["cov"],
               agent["saturating"]["culprit"]["size"], r"saturating %d/10" % picks_sat, N_SET,
               agent["saturating"]["culprit"]["empty"]))
st.append(r"\midrule")
N_GRAPH = 10 * 200
for k, lab in [("missing 20%", r"20\% of edges missing"),
               ("missing + doc agent", r"\quad + edges from simulated documents"),
               ("missing + screening agent", r"\quad + edges screened along true order")]:
    v = g[k]
    st.append(srow(lab, v["cov"], v["size"], r"$\hat\delta=%s$" % (("%.2f" % v["delta"]) if v["delta"] > 0 else "0"),
                   N_GRAPH, v.get("empty", 0.0)))
st.append(r"\midrule")
# the union is empty exactly when no footprint of size <= 2 is accepted (khat > 2)
mr_e = 1 - mr["2"]["khat_le"]
mr0 = json.load(open(os.path.join(RES, "v4", "synth_multiroot.json")))["2"]     # identical code without the rule
st.append(srow(r"Two roots: union of footprints $|S|\le 2$", mr["2"]["cov"], mr["2"]["union"],
               r"$\hat k=2$: %d\%%; no support rule: %s" % (round(100 * mr["2"]["khat_eq"]),
                                                  f1(mr0["union"] / mr0["khat_le"])), mr["2"]["n"], mr_e))
open(os.path.join(OUT, "table_stress_rows.tex"), "w").write("\n".join(st) + "\n")

# ----------------------------------------------------------------------------- figure 2 data (rate check)
rate = load("synth_rate.json")
fig = []
for mu, mark in [(0.5, "mu05"), (1.0, "mu1"), (2.0, "mu2")]:
    pts = " ".join("(%g,%.3f)" % (r["evidence"], r["size"]) for r in rate if r["mu"] == mu)
    fig.append(r"\def\rate%s{%s}" % ({"mu05": "A", "mu1": "B", "mu2": "C"}[mark], pts))
d, alpha = 30, 0.1
fig.append(r"\def\rateThr{%.2f}" % (2 * math.log(2 * (d - 1) / alpha)))
fig.append(r"\def\rateC{%.4f}" % math.sqrt(2 * math.log(2 * (d - 1) / alpha)) if False else "")
fig.append(r"\def\rateSq{%.4f}" % math.sqrt(2 * math.log(2 * (d - 1) / alpha)))
# v11: Theorem 3.4 (Theorem 3.3 from v13 on) with the exact Gaussian quantile c and the Gaussian tail itself,
# E|C| <= 1 - alpha + (d - 1) Phi(c - sqrt(L) |mu|) <= 1 - alpha + (d - 1) exp(-m^2 / 2); Figure 2 plots the first
from statistics import NormalDist
_NRM = NormalDist()
c_exact = _NRM.inv_cdf(1 - alpha / (2 * (d - 1)))
xs = np.logspace(0, math.log10(400), 90)
fig.append(r"\def\rateCq{%.4f}" % c_exact)
fig.append(r"\def\rateBound{%s}" % " ".join(
    "(%.4g,%.4f)" % (x, min(d, 1 - alpha + (d - 1) * _NRM.cdf(c_exact - math.sqrt(x)))) for x in xs))
open(os.path.join(OUT, "fig_rate_data.tex"), "w").write("\n".join(x for x in fig if x) + "\n")

# ----------------------------------------------------------------------------- numbers quoted in the text
on = {r["noise"]: r for r in load("synth_online.json")}
nums = dict(
    synth=rows, petshop={k: pet_rows[k] for k in pet_rows}, khat_petshop=pet["khat"], other=pet["other_broken"],
    top1_petshop=pet["top1"], online=on, multiroot=mr, alarm=al, graph=g, rate=rate,
    singleton_by_setting={s: agent[s]["culprit"]["singleton"] for s in ORDER},
    hai_heldout={L: {k: hai[L][k] for k in ("culprit_single", "culprit_pair", "khat_single", "per_node_bh",
                                             "graph_residual_bh", "rank_graph", "rank_marginal", "culprit_inc",
                                             "normal_test_windows", "n_single", "n_double")} for L in HAI_L},
    hai_dev={L: {k: hai_dev[L][k] for k in ("culprit_single", "culprit_pair", "normal_test_windows", "n_single",
                                            "n_double")} for L in HAI_L},
    hai_rows=hai_rows,
    hai_det={v: {L: {k: json.load(open(os.path.join(RES, "hai%s_L%d_unit_det.json" % (v, L))))[k]
                     for k in ("culprit_single", "n_single", "alarm", "false_alarm_windows", "normal_test_windows")}
                 for L in HAI_L} for v in ("2007", "2103")})
if SWAT:
    nums["swat"] = {L: {k: swat[L][k] for k in ("culprit_single", "culprit_pair", "khat_single", "per_node_bh",
                                                 "graph_residual_bh", "rank_graph", "rank_circa", "rank_baro",
                                                 "culprit_inc", "normal_test_windows", "n_single", "n_double",
                                                 "circa_tau")} for L in HAI_L}
    nums["swat_rows"] = swat_rows
if WADI:
    nums["wadi"] = {L: {k: wadi[L][k] for k in ("culprit_single", "culprit_pair", "khat_single", "per_node_bh",
                                                 "graph_residual_bh", "rank_graph", "rank_circa", "rank_baro",
                                                 "culprit_inc", "normal_test_windows", "n_single", "n_double",
                                                 "circa_tau")} for L in HAI_L}
    nums["wadi_rows"] = wadi_rows
if os.path.exists(os.path.join(RES, "synth_runtime.json")):
    nums["runtime"] = load("synth_runtime.json")
nums["cond_sizes"] = cond_sizes
nums["shape_v13"] = shape
nums["support_ablation_heldout_v13"] = abl


# v14: joint calibration versus Bonferroni (v14/bonferroni_*.py), past-only calibration (*_eval_past.py) and the
# PetShop authors' baselines (v14/petshop_official_rankings.py), when their result files exist
def _opt(name):
    fn = os.path.join(RES, name)
    return json.load(open(fn)) if os.path.exists(fn) else None


bon = dict(synthetic=_opt("v14_bonferroni_synth.json"), plants=_opt("v14_bonferroni_real.json"))
if bon["synthetic"] or bon["plants"]:
    nums["bonferroni_v14"] = bon
past = {}
HIST = 300      # windows with at least this many earlier calibration windows (rank p-values >= 1/(n_ref + 1) before)


def _history(x, orig):
    # flags and incident sets split by history length; orig = the interleaved run of the same windows
    nt = x["normal_test_windows"]
    p0, nc = np.array(nt["p0"]), np.array(nt["n_cal"])
    fl = p0 <= ALPHA_T
    long_ = nc >= HIST
    ob = {r["id"]: r for r in orig["by_attack"]}
    one = [r for r in x["by_attack"] if r["n_roots"] == 1]
    out = dict(first_flag_n_cal=int(nc[fl].min()) if fl.any() else None,
               normal_unflaggable_share=float((nc < nc[fl].min()).mean()) if fl.any() else None,
               normal_flag_hist=dict(k=int(fl[long_].sum()), n=int(long_.sum())))
    for name, rs in (("incidents_hist", [r for r in one if r["n_cal"] >= HIST]),
                     ("incidents_short", [r for r in one if r["n_cal"] < HIST])):
        out[name] = dict(n=len(rs),
                         covered=sum(set(r["ctrls"]) <= set(r["C"]) for r in rs),
                         covered_interleaved=sum(set(r["ctrls"]) <= set(ob[r["id"]]["C"]) for r in rs),
                         single=sum(len(r["C"]) == 1 for r in rs),
                         single_interleaved=sum(len(ob[r["id"]]["C"]) == 1 for r in rs))
    return out


ORIG = {"hai": hai, "swat": swat, "wadi": wadi}
for ds, pat in (("hai", "hai2007_L%d_unit_v14_past.json"), ("swat", os.path.join("swat", "swat_L%d_v14_past.json")),
                ("wadi", os.path.join("wadi", "wadi_L%d_v14_past.json"))):
    runs = {L: _opt(pat % L) for L in HAI_L}
    if all(runs.values()) and ORIG[ds]:
        past[ds] = {L: dict(culprit_single=x["culprit_single"], n_cal_single=x["n_cal_single"],
                            normal_flag=x["normal_test_windows"]["reject_empty_rate"],
                            normal_flag_19=x["normal_test_windows"].get("reject_empty_rate_19"),
                            n_single_little_history=sum(1 for r in x["by_attack"] if r["n_roots"] == 1 and r["n_cal"] < 19),
                            history=_history(x, ORIG[ds][L]))
                    for L, x in runs.items()}
if past:
    nums["past_only_v14"] = past
pet_off = {m: _opt("v14_petshop_%s.json" % m) for m in ("counterfactual_attribution", "epsilon_diagnosis")}
pet_off = {m: {k: v for k, v in x.items() if k != "records"} for m, x in pet_off.items() if x}
if pet_off:
    nums["petshop_official_v14"] = pet_off
# v16: sensitivity analyses (v15/*.py; the frozen scripts run unchanged with one setting replaced) and the post-hoc
# RE1-OB graph repair (v15/re1_repair.py), when their result files exist


def _hai_brief(x):
    one = [r for r in x["by_attack"] if r["n_roots"] == 1]
    ne = [len(r["C"]) for r in one if r["C"]]
    out = dict(cov=x["culprit_single"]["cov"], size_nonempty=float(np.mean(ne)) if ne else 0.0,
               single=float(np.mean([len(r["C"]) == 1 for r in one])),
               empty=float(np.mean([len(r["C"]) == 0 for r in one])),
               normal_flag=x["normal_test_windows"]["reject_empty_rate"])
    if "alarm" in x and x["alarm"].get("mode") == "det":
        out.update(caught=x["alarm"]["n_events"] - x["alarm"]["n_undetected"], events=x["alarm"]["n_events"],
                   median_delay=x["alarm"]["median_delay"], threshold=x["alarm"]["threshold"],
                   false_alarm_windows=x.get("false_alarm_windows"))
    return out


sens = {}
syn = _opt("v15_sensitivity_synth.json")
if syn:
    sens["synthetic"] = syn
for tag, pat in (("hai_box0.001", "hai2007_L%d_unit_v15_box0.001.json"), ("hai_box0.01", "hai2007_L%d_unit_v15_box0.01.json"),
                 ("hai_det0.99", "hai2007_L%d_unit_v15_det0.99.json"), ("hai_det0.9999", "hai2007_L%d_unit_v15_det0.9999.json"),
                 ("hai_det0.999", "hai2007_L%d_unit_det.json"), ("hai_minmax", "hai2007_L%d_unit_v9.json")):
    runs = {L: _opt(pat % L) for L in HAI_L}
    if all(runs.values()):
        sens[tag] = {L: _hai_brief(x) for L, x in runs.items()}
for q in ("0.001", "0.01"):
    x = _opt("petshop_v15_box%s.json" % q)
    if x:
        sens["petshop_box" + q] = {k: v for k, v in x["summary"].items() if isinstance(v, dict) and "cov" in v}
syn_a = _opt("v16_alpha_synth.json")
if syn_a:
    sens["alpha_synthetic"] = syn_a
for a in ("0.05", "0.2"):
    runs = {L: _opt("hai2007_L%d_unit_v16_alpha%s.json" % (L, a)) for L in HAI_L}
    if all(runs.values()):
        sens["hai_alpha" + a] = {L: _hai_brief(x) for L, x in runs.items()}
if sens:
    nums["sensitivity_v16"] = sens
rep = {L: _opt(os.path.join("rcaeval", "re1ob_L%d_v16repair.json" % L)) for L in HAI_L}
if all(rep.values()):
    nums["re1ob_repair_v16"] = {}
    for L, x in rep.items():
        e6 = dict(culprit_single=x["culprit_single"], normal=x["normal_test_windows"], by_fault=x.get("by_fault"),
                  n_edges=x["n_edges"])
        r = _opt(os.path.join("rcaeval", "re1ob_L%d_v16repair.json.repair.json" % L))
        if r:   # the proposals and the edges kept on held-out normal data
            e6.update(n_proposals=len(r["proposals"]), kept=r["kept"],
                      max_gain_into_frontend_cpu=max(p["gain"] for p in r["proposals"] if p["edge"][1] == "frontend_cpu"))
        f = _opt(os.path.join("rcaeval", "re1ob_L%d.json" % L))
        if f:   # case by case against the frozen run
            a = {c["id"]: c["cov_culprit"] for c in f["by_attack"]}
            b = {c["id"]: c["cov_culprit"] for c in x["by_attack"]}
            e6.update(frozen_cov=f["culprit_single"]["cov"], newly_covered=sum(1 for i in a if b[i] and not a[i]),
                      newly_missed=sum(1 for i in a if a[i] and not b[i]),
                      frozen_normal_flag=f["normal_test_windows"]["reject_empty_rate"])
        nums["re1ob_repair_v16"][L] = e6
json.dump(nums, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=float)
print(open(os.path.join(OUT, "table_main_rows.tex")).read())
print(open(os.path.join(OUT, "table_stress_rows.tex")).read())
print(open(os.path.join(OUT, "fig_rate_data.tex")).read())
