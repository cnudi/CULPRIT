"""Extract a downloaded zip (untrusted data) into a new, empty directory, refusing absolute paths, '..' segments,
symlinks and anything that would land outside the target. Usage: python3 -I safe_unzip.py ARCHIVE.zip NEW_EMPTY_DIR"""
import os
import stat
import sys
import zipfile

src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=False)
root = os.path.realpath(dst)
n = 0
with zipfile.ZipFile(src) as z:
    for info in z.infolist():
        name = info.filename
        if name.startswith("/") or "\\" in name or any(part == ".." for part in name.split("/")):
            raise SystemExit("refusing member %r" % name)
        if stat.S_ISLNK(info.external_attr >> 16):
            raise SystemExit("refusing symlink %r" % name)
        target = os.path.realpath(os.path.join(root, name))
        if not (target == root or target.startswith(root + os.sep)):
            raise SystemExit("refusing member outside target %r" % name)
        if name.endswith("/"):
            os.makedirs(target, exist_ok=True)
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with z.open(info) as fi, open(target, "wb") as fo:
            while True:
                buf = fi.read(1 << 20)
                if not buf:
                    break
                fo.write(buf)
        n += 1
print("extracted %d files into %s" % (n, root))
