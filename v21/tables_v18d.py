"""v18d post-processing of the paper's table files (run after every generator; idempotent).

1. HAI is no longer an evaluation dataset: HAI row groups are dropped from the supplement tables
   (a group starts at a row whose first cell names HAI and runs over the following rows whose first cell is empty),
   and the HAI columns are dropped from the main table (cells 9-11 of 16) and the real-data ablation rows (cells 1-2).
   HAI 21.03 stays the development data the settings were frozen on; the paper says so in words.
2. Numbers keep their leading zero (0.89, not .89) in every table and figure file.
Usage: python3 -I tables_v18d.py TABLES_DIR
"""
import glob
import os
import re
import sys

TAB = sys.argv[1]
ROW_FILES = ["supp_M_rows.tex", "supp_budget_rows.tex", "supp_bufferB_rows.tex", "supp_buffer_rows.tex",
             "supp_calib_rows.tex", "supp_detector_rows.tex", "supp_misses_rows.tex", "supp_realfull_rows.tex",
             "supp_sizematch_rows.tex"]
COL_FILES = {"table_main_rows_v13.tex": (16, [9, 10, 11]), "table_abl_rows.tex": (9, [1, 2]),
             "table_abl_buffer_row.tex": (9, [1, 2])}
AMP = re.compile(r"(?<!\\)&")


def cells(line):
    return AMP.split(line)


def is_sep(line):
    s = line.strip()
    return not AMP.search(s) and (s.startswith("\\addlinespace") or s.startswith("\\midrule"))


def drop_groups(lines):
    out, skip = [], False
    for ln in lines:
        if ln.lstrip().startswith("%") or not AMP.search(ln):
            skip = False if is_sep(ln) else skip
            out.append(ln)
            continue
        first = cells(ln)[0].strip()
        if first:
            skip = "HAI" in first
        if not skip:
            out.append(ln)
    # separators left at the top, doubled or at the end
    clean = []
    for ln in out:
        if is_sep(ln):
            data_before = any(AMP.search(x) and not x.lstrip().startswith("%") for x in clean)
            if not data_before or (clean and is_sep(clean[-1])):
                continue
        clean.append(ln)
    while clean and is_sep(clean[-1]):
        clean.pop()
    return clean


def drop_cols(lines, n, idx):
    out = []
    for ln in lines:
        if ln.lstrip().startswith("%") or not AMP.search(ln):
            out.append(ln)
            continue
        c = cells(ln)
        if len(c) == n - len(idx):
            out.append(ln)                       # already dropped
            continue
        assert len(c) == n, (len(c), ln[:80])
        keep = [x for i, x in enumerate(c) if i not in idx]
        out.append("&".join(keep))
    return out


LEAD = re.compile(r"(?<![\w.])\.(\d)")
changed = []
for f in ROW_FILES:
    p = os.path.join(TAB, f)
    s = open(p).read().split("\n")
    t = drop_groups(s)
    if t != s:
        open(p, "w").write("\n".join(t))
        changed.append(f)
for f, (n, idx) in COL_FILES.items():
    p = os.path.join(TAB, f)
    s = open(p).read().split("\n")
    t = drop_cols(s, n, idx)
    if t != s:
        open(p, "w").write("\n".join(t))
        changed.append(f)
nz = 0
for p in sorted(glob.glob(os.path.join(TAB, "*.tex"))):
    if p.endswith("_labels.tex"):
        continue
    s = open(p).read()
    t = LEAD.sub(r"0.\1", s)
    if t != s:
        nz += len(LEAD.findall(s))
        open(p, "w").write(t)
left = [os.path.basename(p) for p in glob.glob(os.path.join(TAB, "*.tex")) if "HAI" in open(p).read()]
print("HAI dropped from:", ", ".join(changed))
print("leading zeros added:", nz)
print("files still naming HAI:", left)
