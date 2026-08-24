# -*- coding: utf-8 -*-
"""Chay thu cac cell xu ly du lieu cua Notebook 1 tren bo data that (khong can GPU)."""
import json, sys, io

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

nb = json.load(open("d:/Viettel/VT_DL_K2/notebooks/01_train.ipynb", encoding="utf-8"))
codes = [''.join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

# cell 1 = CFG, 2 = imports/find root, 3 = dhash, 4 = consensus, 5 = split, 6 = build variant
src = "\n\n".join(codes[1:7])

V = sys.argv[1] if len(sys.argv) > 1 else "A"
src = src.replace('VARIANT      = "A"', 'VARIANT      = "' + V + '"')

# --- patch cho moi truong local ---
src = src.replace('WORK = Path("/kaggle/working")', 'WORK = Path("d:/Viettel/VT_DL_K2/_analysis/testwork")')
src = src.replace('"/kaggle/input/**/data.yaml"', '"d:/Viettel/VT_DL_K2/train/../data.yaml"')
src = src.replace('"/kaggle/input/**/images"', '"d:/Viettel/VT_DL_K2/train/images"')
src = src.replace('raise FileNotFoundError("Khong tim thay dataset trong /kaggle/input")',
                  'raise FileNotFoundError("khong thay dataset")')
# khong copy 9k anh khi test - chi kiem tra logic
src = src.replace("        link_or_copy(p, DS / s / \"images\" / Path(p).name)\n", "")

g = {"__name__": "__main__"}
exec(compile(src, "nb1-cells", "exec"), g)

print("\n================ KIEM TRA ================")
LABELS, SPLITS, GROUPS = g["LABELS"], g["SPLITS"], g["GROUPS"]
DS, VARIANT = g["DS"], g["VARIANT"]

# 1. khong ro ri: moi cum anh trung phai nam gon trong 1 split
split_of = {p: s for s in SPLITS for p in SPLITS[s]}
leak = sum(1 for gp in GROUPS if len({split_of[p] for p in gp}) > 1)
print(f"[{'OK ' if leak == 0 else 'FAIL'}] cum anh bi tach ra nhieu split: {leak}")

# 2. khong mat anh / khong trung anh giua cac split
tot = sum(len(v) for v in SPLITS.values())
print(f"[{'OK ' if tot == len(LABELS) else 'FAIL'}] tong anh sau split: {tot} / {len(LABELS)}")

# 3. moi split deu co anh negative de do false alarm
for s in ("train", "val", "test"):
    neg = sum(1 for p in SPLITS[s] if not any(b[0] in (0, 2) for b in LABELS[p]))
    print(f"[{'OK ' if neg > 0 else 'FAIL'}] {s}: {neg} anh 'other'-only")

# 4. file nhan sinh ra dung dinh dang + dung anh xa lop
import glob, os
for s in ("train", "val", "test"):
    fs = glob.glob(str(DS / s / "labels" / "*.txt"))
    bad = 0
    maxc = -1
    for f in fs[:2000]:
        for line in open(f).read().split("\n"):
            if not line.strip():
                continue
            a = line.split()
            if len(a) != 5:
                bad += 1
            maxc = max(maxc, int(a[0]))
            if not all(0.0 <= float(x) <= 1.0 for x in a[1:]):
                bad += 1
    lim = 2 if VARIANT == "A" else 1
    print(f"[{'OK ' if bad == 0 and maxc <= lim else 'FAIL'}] {s}: {len(fs)} file nhan, "
          f"dong loi={bad}, class id lon nhat={maxc} (gioi han {lim})")

# 5. yaml doc duoc
print("\n--- data.yaml sinh ra ---")
print((DS / "data.yaml").read_text())
