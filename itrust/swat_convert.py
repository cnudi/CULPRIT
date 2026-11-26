"""Convert a SWaT 2015 xlsx (sheet 'Combined Data' or first sheet) to a compact .npz.

Output: columns (stripped names), t (epoch seconds, local clock as naive UTC), X (float64, n x d),
label (int8: 1 = attack, 0 = normal).  The raw data never leaves the data directory.

Usage: python3 -I swat_convert.py IN.xlsx OUT.npz
"""
import datetime as dt
import sys

import numpy as np
import openpyxl

src, dst = sys.argv[1], sys.argv[2]
wb = openpyxl.load_workbook(src, read_only=True, data_only=True)
ws = wb.worksheets[0]
cols = None
ts, rows, lab = [], [], []
bad = 0
for row in ws.iter_rows(values_only=True):
    if cols is None:
        if row and row[0] is not None and "timestamp" in str(row[0]).lower():
            cols = [str(c).strip() for c in row]
        continue
    if row[0] is None:
        continue
    s = row[0]
    if isinstance(s, dt.datetime):
        t = s
    else:
        s = str(s).strip()
        t = None
        for fmt in ("%d/%m/%Y %I:%M:%S %p", "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %I:%M:%S.%f %p"):
            try:
                t = dt.datetime.strptime(s, fmt)
                break
            except ValueError:
                pass
        if t is None:
            bad += 1
            continue
    ts.append(int((t - dt.datetime(1970, 1, 1)).total_seconds()))
    vals = row[1:-1]
    rows.append([float(v) if v is not None else np.nan for v in vals])
    lv = str(row[-1]).strip().lower().replace(" ", "")
    lab.append(1 if lv.startswith("attack") else 0)
X = np.asarray(rows, dtype=np.float64)
t = np.asarray(ts, dtype=np.int64)
label = np.asarray(lab, dtype=np.int8)
np.savez_compressed(dst, columns=np.array(cols[1:-1]), t=t, X=X, label=label)
dtt = np.diff(t)
print("rows", len(t), "cols", X.shape[1], "unparsed", bad, "attack rows", int(label.sum()))
print("first", dt.datetime(1970, 1, 1) + dt.timedelta(seconds=int(t[0])),
      "last", dt.datetime(1970, 1, 1) + dt.timedelta(seconds=int(t[-1])))
print("step counts", {int(k): int(v) for k, v in zip(*np.unique(dtt, return_counts=True)) if v > 0})
print("nan", int(np.isnan(X).sum()))
