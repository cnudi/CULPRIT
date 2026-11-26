"""Convert a WADI A2 (19 Nov 2019) CSV to a compact .npz: columns, t (seconds since the first sample), X, label.

t is the row index - 1. Handles both files: WADI_14days_new.csv (normal, no label) and WADI_attackdataLABLE.csv (a junk first line, then the
header; last column "Attack LABLE (1:No Attack, -1:Attack)").  Column names lose their long historian prefix
(e.g. "\\\\WIN-25J4RO10SBF\\LOG_DATA\\SUTD_WADI\\LOG_DATA\\1_AIT_001_PV" -> "1_AIT_001_PV").

Usage: python3 -I wadi_convert.py IN.csv OUT.npz
"""
import csv
import datetime as dt
import sys

import numpy as np

src, dst = sys.argv[1], sys.argv[2]
with open(src, newline="", encoding="utf-8-sig", errors="replace") as fh:
    rd = csv.reader(fh)
    header = None
    for row in rd:
        if row and any("date" == c.strip().lower() for c in row[:4]):
            header = [c.strip() for c in row]
            break
    assert header is not None, "no header"
    i_date = [c.lower() for c in header].index("date")
    i_time = [c.lower() for c in header].index("time")
    lab_i = [k for k, c in enumerate(header) if "attack" in c.lower()]
    lab_i = lab_i[0] if lab_i else None
    data_i = [k for k in range(len(header)) if k not in (0, i_date, i_time, lab_i) and header[k] != ""]
    names = [header[k].split("\\")[-1].strip() for k in data_i]
    ts, rows, lab, dates = [], [], [], []
    bad = mism = 0
    for row in rd:
        if len(row) < len(header) - 1 or not row[i_date].strip():
            bad += 1
            continue
        # The A2 CSVs keep only minutes:seconds in "Time" (e.g. "25:07.0"); the row index counts seconds from the
        # file's first sample, so time = row - 1, checked against the minutes:seconds field.
        try:
            rix = int(float(row[0]))
            mm, ss = row[i_time].strip().split(":")[-2:]
            mmss = int(mm) * 60 + int(float(ss))
        except ValueError:
            bad += 1
            continue
        if (rix - 1) % 3600 != mmss:
            mism += 1
        ts.append(rix - 1)
        dates.append(row[i_date].strip())
        vals = []
        for k in data_i:
            v = row[k].strip() if k < len(row) else ""
            try:
                vals.append(float(v))
            except ValueError:
                vals.append(np.nan)
        rows.append(vals)
        if lab_i is not None:
            lv = row[lab_i].strip()
            lab.append(1 if lv in ("-1", "-1.0") else 0)
X = np.asarray(rows, dtype=np.float64)
t = np.asarray(ts, dtype=np.int64)
label = np.asarray(lab if lab else [0] * len(t), dtype=np.int8)
np.savez_compressed(dst, columns=np.array(names), t=t, X=X, label=label)
print("rows", len(t), "cols", X.shape[1], "skipped", bad, "minutes:seconds mismatches", mism,
      "attack rows", int(label.sum()))
print("first row date", dates[0], "last row date", dates[-1], "dates", sorted(set(dates), key=dates.index))
dtt = np.diff(t)
print("steps", {int(k): int(v) for k, v in zip(*np.unique(dtt, return_counts=True))})
nanc = np.isnan(X).sum(0)
print("nan per column (nonzero):", {names[k]: int(nanc[k]) for k in np.where(nanc > 0)[0]})
