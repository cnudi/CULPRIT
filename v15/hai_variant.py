"""v15 sensitivity runs on HAI 20.07 without changing hai/hai_eval.py: the script is read, one setting is replaced,
and the result runs as __main__ with hai_eval.py's own arguments.

Usage: python3 -I hai_variant.py CODE_DIR box=Q|det=Q|alpha=Q <hai_eval.py arguments...>
  box=Q    support box = the [Q, 1-Q] quantiles of each training signal, and the rate bound = the 1-Q quantile of its
           one-second changes, instead of their min and max (the frozen rule is Q = 0);
  det=Q    detector threshold = the Q quantile of max_j |z_j| on the fitting data, instead of 0.999;
  alpha=Q  level alpha = Q instead of 0.1 (sets, footprints, the flag rate and the label-calibrated cut).
"""
import os
import sys

CODE, VAR = sys.argv[1], sys.argv[2]
kind, q = VAR.split("=")
q = float(q)
path = os.path.join(os.path.abspath(CODE), "hai", "hai_eval.py")
src = open(path).read()


def swap(a, b):
    global src
    assert src.count(a) == 1, a
    src = src.replace(a, b)


if kind == "box":
    swap("zlo, zhi = (fit_raw.min(axis=0) - mu) / sd, (fit_raw.max(axis=0) - mu) / sd",
         "zlo, zhi = (np.quantile(fit_raw, %r, axis=0) - mu) / sd, (np.quantile(fit_raw, %r, axis=0) - mu) / sd"
         % (q, 1 - q))
    swap('dmax = np.maximum(np.abs(np.diff(train["train1"][cols].values, axis=0)).max(0),\n'
         '                  np.abs(np.diff(train["train2"][cols].values, axis=0)).max(0)) / sd',
         'dmax = np.maximum(np.quantile(np.abs(np.diff(train["train1"][cols].values, axis=0)), %r, axis=0),\n'
         '                  np.quantile(np.abs(np.diff(train["train2"][cols].values, axis=0)), %r, axis=0)) / sd'
         % (1 - q, 1 - q))
elif kind == "det":
    swap("C_DET = float(np.quantile(np.abs(std(fit_raw)).max(axis=1), 0.999))",
         "C_DET = float(np.quantile(np.abs(std(fit_raw)).max(axis=1), %r))" % q)
elif kind == "alpha":
    swap("ALPHA, GAP, RIDGE, CLIP = 0.10, 60, 1e-3, 2.5", "ALPHA, GAP, RIDGE, CLIP = %r, 60, 1e-3, 2.5" % q)
else:
    raise SystemExit("unknown variant " + VAR)
sys.argv = [path] + sys.argv[3:]
sys.path.insert(0, os.path.dirname(path))
exec(compile(src, path, "exec"), {"__name__": "__main__", "__file__": path})
