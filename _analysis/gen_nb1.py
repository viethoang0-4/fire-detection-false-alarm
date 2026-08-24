# -*- coding: utf-8 -*-
import json

def nb(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.13"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)}

def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True)}

cells = []

cells.append(md(r'''
# Fire Detection — Notebook 1/2: Chuẩn bị dữ liệu + Training

Bài toán: **giảm tỷ lệ báo cháy sai (false alarm)** trên bộ `fire-detection-sejra`
(8.939 ảnh 416×416, 3 lớp `fire` / `other` / `smoke`).

Lớp `other` trong bộ này = **vật thể giống lửa nhưng không phải lửa** (hoàng hôn,
đèn pha xe, đèn đường vàng). Đây là hard negative đã có sẵn nhãn — trục chính của đồ án.

## Notebook này làm gì

1. Khử trùng ảnh bằng perceptual hash (dataset có ~14% ảnh trùng / gần trùng)
2. Hợp nhất nhãn mâu thuẫn giữa các ảnh trùng (~66,6% nhóm trùng có nhãn khác nhau)
3. Chia **group-aware + stratified** 70/10/20 — mọi ảnh trùng nhau nằm cùng một split
4. Dựng 1 trong 3 biến thể dataset để so sánh:

| Biến thể | Lớp | Ảnh `other`-only trong train | Ý nghĩa |
|---|---|---|---|
| **A** | 3 (`fire`,`other`,`smoke`) | có, kèm box `other` | hard negative **tường minh** |
| **B** | 2 (`fire`,`smoke`) | **loại bỏ** | không có negative |
| **C** | 2 (`fire`,`smoke`) | giữ, **nhãn rỗng** | hard negative **ngầm** (background) |

5. Train YOLO rồi lưu weights + `split.json` ra `/kaggle/working`

> **Val và test giống hệt nhau ở cả 3 biến thể** → so sánh công bằng.
> Toàn bộ đo đạc false alarm nằm ở Notebook 2.

## Cách chạy trên Kaggle

1. **Add Data** → upload thư mục dataset (có `train/images`, `train/labels`, `data.yaml`)
2. Settings → **Accelerator: GPU T4 x2** (hoặc P100), **Internet: ON**
3. Chạy lần lượt 3 lần, đổi `VARIANT` = `"A"`, `"B"`, `"C"` (mỗi lần ~1,5–2h)
4. Mỗi lần chạy xong: **Save Version** → output chứa `{VARIANT}_best.pt` và `split.json`
5. Notebook 2 add 3 output đó làm input
'''))

cells.append(code(r'''
!pip install -q "ultralytics>=8.3.0"
import ultralytics; ultralytics.checks()
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''))

cells.append(md("## 1. Cấu hình\n\nĐổi `VARIANT` rồi chạy lại toàn bộ notebook cho từng biến thể."))

cells.append(code(r'''
from pathlib import Path

CFG = dict(
    VARIANT      = "A",           # "A" | "B" | "C"   <-- ĐỔI Ở ĐÂY
    MODEL        = "yolo11s.pt",  # yolo11n.pt nếu muốn nhanh hơn
    IMGSZ        = 640,           # ảnh gốc 416; 640 giúp vật thể nhỏ (31% box 'other' < 32px)
    EPOCHS       = 60,
    BATCH        = 16,
    SEED         = 42,
    SPLIT        = (0.70, 0.10, 0.20),   # train / val / test
    CLEAN_LABELS = True,   # hợp nhất nhãn giữa các ảnh trùng
    DROP_HUGE    = False,  # bỏ box phủ > 81% khung (223 box nhãn ẩu)
    FAST_DEV     = False,  # True = ~800 ảnh, 3 epoch để test pipeline
)

WORK = Path("/kaggle/working")
ORIG_NAMES = ["fire", "other", "smoke"]   # id gốc: 0 fire, 1 other, 2 smoke
print(CFG)
'''))

cells.append(code(r'''
import os, json, glob, shutil, random, collections, time
import numpy as np
from PIL import Image

random.seed(CFG["SEED"]); np.random.seed(CFG["SEED"])

IMG_EXT = (".jpg", ".jpeg", ".png")

def n_images(root):
    return sum(1 for p in glob.glob(str(Path(root) / "**" / "images" / "*"), recursive=True)
               if p.lower().endswith(IMG_EXT))

def find_dataset_root():
    # co the co nhieu dataset trong /kaggle/input -> chon cai nhieu anh nhat
    roots = {Path(y).parent for y in glob.glob("/kaggle/input/**/data.yaml", recursive=True)}
    roots |= {Path(d).parent.parent for d in glob.glob("/kaggle/input/**/images", recursive=True)}
    roots = {r: n_images(r) for r in roots}
    roots = {r: n for r, n in roots.items() if n > 0}
    if not roots:
        raise FileNotFoundError("Khong tim thay dataset anh trong /kaggle/input")
    return max(roots, key=roots.get)

ROOT = find_dataset_root()
print("Dataset root:", ROOT)

IMAGES = sorted(
    p for p in glob.glob(str(ROOT / "**" / "images" / "*"), recursive=True)
    if p.lower().endswith((".jpg", ".jpeg", ".png"))
)
if CFG["FAST_DEV"]:
    IMAGES = IMAGES[::max(1, len(IMAGES) // 800)]
print("Số ảnh:", len(IMAGES))

def label_path(img_path):
    p = Path(img_path)
    return p.parent.parent / "labels" / (p.stem + ".txt")

def read_label(img_path):
    lp = label_path(img_path)
    out = []
    if lp.exists():
        for line in lp.read_text().strip().split("\n"):
            if line.strip():
                a = line.split()
                out.append((int(a[0]), float(a[1]), float(a[2]), float(a[3]), float(a[4])))
    return out
'''))

cells.append(md(r'''
## 2. Khử trùng bằng perceptual hash

Dataset có ~14% ảnh trùng / gần trùng, và trùng **chéo** giữa các prefix `large/middle/small`.
Nếu chia ngẫu nhiên, cùng một ảnh sẽ xuất hiện ở cả train và test → mAP bị thổi phồng.
'''))

cells.append(code(r'''
def dhash(path, size=8):
    a = np.asarray(Image.open(path).convert("L").resize((size + 1, size)), dtype=np.int16)
    return ((a[:, 1:] > a[:, :-1]).flatten()).tobytes()

t0 = time.time()
buckets = collections.defaultdict(list)
for p in IMAGES:
    buckets[dhash(p)].append(p)

GROUPS = list(buckets.values())            # mỗi group = 1 cụm ảnh giống nhau
dup_groups = [g for g in GROUPS if len(g) > 1]
n_dup_imgs = sum(len(g) for g in dup_groups)

print(f"Hash xong trong {time.time()-t0:.0f}s")
print(f"Cụm ảnh (group): {len(GROUPS)} / {len(IMAGES)} ảnh")
print(f"Cụm có trùng lặp: {len(dup_groups)} | ảnh liên quan: {n_dup_imgs} ({n_dup_imgs/len(IMAGES)*100:.1f}%)")
'''))

cells.append(md(r'''
## 3. Hợp nhất nhãn mâu thuẫn

Trong các cụm trùng, 66,6% có nhãn khác nhau (cùng một ảnh, người gán khác nhau).
Chiến lược đơn giản và an toàn: **lấy phiên bản nhãn đầy đủ nhất** (nhiều lớp, rồi
nhiều box nhất) làm nhãn chung cho cả cụm.
'''))

cells.append(code(r'''
def label_score(boxes):
    # ưu tiên: nhiều lớp khác nhau -> nhiều box
    return (len({b[0] for b in boxes}), len(boxes))

LABELS = {}
n_changed = 0
for g in GROUPS:
    per = {p: read_label(p) for p in g}
    if CFG["CLEAN_LABELS"] and len(g) > 1:
        best = max(per.values(), key=label_score)
        for p in g:
            if sorted(per[p]) != sorted(best):
                n_changed += 1
            LABELS[p] = list(best)
    else:
        LABELS.update(per)

if CFG["DROP_HUGE"]:
    n_huge = 0
    for p, bs in LABELS.items():
        keep = [b for b in bs if b[3] * b[4] <= 0.81]
        n_huge += len(bs) - len(keep)
        LABELS[p] = keep
    print("Đã bỏ", n_huge, "box phủ > 81% khung")

print(f"Số ảnh được sửa nhãn: {n_changed}")
print(f"Tổng box sau xử lý  : {sum(len(v) for v in LABELS.values())}")
'''))

cells.append(md(r'''
## 4. Chia split group-aware + stratified

Đơn vị chia là **cụm ảnh**, không phải ảnh. Stratify theo tổ hợp lớp có trong cụm
(`{fire}`, `{fire,smoke}`, `{other}`, …) để mọi split đều có đủ ảnh `other`-only —
đây chính là tập đo false alarm.
'''))

cells.append(code(r'''
def group_key(g):
    cs = set()
    for p in g:
        cs |= {b[0] for b in LABELS[p]}
    return tuple(sorted(cs))

by_key = collections.defaultdict(list)
for g in GROUPS:
    by_key[group_key(g)].append(g)

tr_f, va_f, te_f = CFG["SPLIT"]
split_of = {}
rng = random.Random(CFG["SEED"])

for key, gs in by_key.items():
    rng.shuffle(gs)
    total = sum(len(g) for g in gs)
    quota = {"train": tr_f * total, "val": va_f * total, "test": te_f * total}
    used = {"train": 0.0, "val": 0.0, "test": 0.0}
    for g in gs:
        # đưa cụm vào split đang thiếu nhiều nhất so với quota
        s = max(quota, key=lambda k: quota[k] - used[k])
        used[s] += len(g)
        for p in g:
            split_of[p] = s

SPLITS = collections.defaultdict(list)
for p, s in split_of.items():
    SPLITS[s].append(p)
for s in ("train", "val", "test"):
    SPLITS[s].sort()

def has_pos(p):   # ảnh có cháy/khói thật
    return any(b[0] in (0, 2) for b in LABELS[p])

print(f"{'split':6s} {'ảnh':>6s} {'có fire/smoke':>14s} {'other-only (negative)':>22s}")
for s in ("train", "val", "test"):
    ps = SPLITS[s]
    pos = sum(has_pos(p) for p in ps)
    print(f"{s:6s} {len(ps):6d} {pos:14d} {len(ps)-pos:22d}")
'''))

cells.append(md("## 5. Dựng dataset theo biến thể"))

cells.append(code(r'''
VARIANT = CFG["VARIANT"]
assert VARIANT in ("A", "B", "C")

if VARIANT == "A":
    NAMES, REMAP = ["fire", "other", "smoke"], {0: 0, 1: 1, 2: 2}
else:
    NAMES, REMAP = ["fire", "smoke"], {0: 0, 2: 1}     # bỏ hẳn lớp 'other'

DS = WORK / f"ds_{VARIANT}"
if DS.exists():
    shutil.rmtree(DS)

def link_or_copy(src, dst):
    try:
        os.symlink(os.path.abspath(src), dst)
    except (OSError, NotImplementedError):
        shutil.copy(src, dst)

counts = {}
for s in ("train", "val", "test"):
    (DS / s / "images").mkdir(parents=True, exist_ok=True)
    (DS / s / "labels").mkdir(parents=True, exist_ok=True)
    n = 0
    for p in SPLITS[s]:
        boxes = [b for b in LABELS[p] if b[0] in REMAP]
        # biến thể B: bỏ hẳn ảnh other-only khỏi TRAIN (không có negative)
        if VARIANT == "B" and s == "train" and not boxes:
            continue
        stem = Path(p).stem
        link_or_copy(p, DS / s / "images" / Path(p).name)
        lines = [f"{REMAP[c]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]
        (DS / s / "labels" / f"{stem}.txt").write_text("\n".join(lines))
        n += 1
    counts[s] = n

YAML = DS / "data.yaml"
YAML.write_text(
    f"path: {DS}\ntrain: train/images\nval: val/images\ntest: test/images\n"
    + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
)
print(YAML.read_text())
print("Số ảnh mỗi split:", counts)

json.dump(
    {"split": {s: [str(p) for p in SPLITS[s]] for s in ("train", "val", "test")},
     "labels": {str(p): [list(b) for b in v] for p, v in LABELS.items()},
     "cfg": {k: v for k, v in CFG.items() if k != "VARIANT"}},
    open(WORK / "split.json", "w"))
print("Đã lưu", WORK / "split.json")
'''))

cells.append(md("## 6. EDA nhanh"))

cells.append(code(r'''
import matplotlib.pyplot as plt

PALETTE = ["#0072B2", "#009E73", "#D55E00", "#8B5CB8"]   # CVD-safe
INK, MUTED, GRID, SURF = "#1a1a19", "#6b6b68", "#e6e6e3", "#fcfcfb"

def style_ax(ax, title="", ylabel=""):
    ax.set_facecolor(SURF)
    ax.figure.set_facecolor(SURF)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    if title:
        ax.set_title(title, color=INK, loc="left", fontsize=12, pad=12)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    return ax

box_counts = {s: collections.Counter() for s in ("train", "val", "test")}
for s in ("train", "val", "test"):
    for p in SPLITS[s]:
        for b in LABELS[p]:
            box_counts[s][b[0]] += 1

fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(3); w = 0.26
for i, s in enumerate(("train", "val", "test")):
    vals = [box_counts[s][c] for c in range(3)]
    bars = ax.bar(x + (i - 1) * (w + 0.02), vals, w, color=PALETTE[i], label=s)
    ax.bar_label(bars, fmt="%d", color=MUTED, fontsize=8, padding=2)
ax.set_xticks(x); ax.set_xticklabels(ORIG_NAMES, color=MUTED)
style_ax(ax, "Phân bố bounding box theo split", "số box")
ax.legend(frameon=False, labelcolor=MUTED, fontsize=9)
plt.tight_layout(); plt.show()
'''))

cells.append(md(r'''
## 7. Train

Với 8.939 ảnh @640, `yolo11s`, batch 16: khoảng **1,5–2 giờ / 60 epoch** trên P100 hoặc T4.
Kaggle giới hạn 12h/phiên nên hoàn toàn đủ.
'''))

cells.append(code(r'''
from ultralytics import YOLO

model = YOLO(CFG["MODEL"])
results = model.train(
    data          = str(YAML),
    epochs        = 3 if CFG["FAST_DEV"] else CFG["EPOCHS"],
    imgsz         = CFG["IMGSZ"],
    batch         = CFG["BATCH"],
    seed          = CFG["SEED"],
    deterministic = True,
    project       = str(WORK / "runs"),
    name          = f"variant_{VARIANT}",
    exist_ok      = True,
    patience      = 20,
    val           = True,
    plots         = True,
    device        = 0,
)
RUN_DIR = Path(results.save_dir)
print("Run dir:", RUN_DIR)
'''))

cells.append(md("## 8. Val nhanh trên test set + xuất artifacts"))

cells.append(code(r'''
best = YOLO(str(RUN_DIR / "weights" / "best.pt"))
m = best.val(data=str(YAML), split="test", imgsz=CFG["IMGSZ"], plots=False, verbose=False)

ap50   = dict(zip(m.box.ap_class_index.tolist(), m.box.ap50.tolist()))
ap5095 = dict(zip(m.box.ap_class_index.tolist(), m.box.ap.tolist()))
print(f"\n{'class':8s} {'AP50':>8s} {'AP50-95':>9s}")
for i, n in enumerate(NAMES):
    print(f"{n:8s} {ap50.get(i, 0):8.3f} {ap5095.get(i, 0):9.3f}")

# mAP chỉ trên fire/smoke — con số so sánh được giữa 3 biến thể
fs = [i for i, n in enumerate(NAMES) if n in ("fire", "smoke")]
print(f"\nmAP50 (fire+smoke)   : {np.mean([ap50.get(i, 0) for i in fs]):.3f}")
print(f"mAP50-95 (fire+smoke): {np.mean([ap5095.get(i, 0) for i in fs]):.3f}")

shutil.copy(RUN_DIR / "weights" / "best.pt", WORK / f"{VARIANT}_best.pt")
json.dump({"variant": VARIANT, "names": NAMES, "imgsz": CFG["IMGSZ"],
           "ap50":   {NAMES[i]: ap50.get(i, 0)   for i in range(len(NAMES))},
           "ap5095": {NAMES[i]: ap5095.get(i, 0) for i in range(len(NAMES))}},
          open(WORK / f"{VARIANT}_metrics.json", "w"), indent=2)

for f in sorted(WORK.glob("*")):
    if f.is_file():
        print(f.name, f"{f.stat().st_size/1e6:.1f} MB")
'''))

cells.append(md(r'''
## Xong. Bước tiếp theo

1. Đổi `VARIANT` sang `"B"` rồi `"C"`, chạy lại → mỗi lần **Save Version**
2. Mở Notebook 2, add 3 output làm input, chạy phần đo false alarm
3. Muốn thêm một bảng nữa cho báo cáo: đặt `CLEAN_LABELS=False` và chạy lại biến thể A
   → chứng minh việc làm sạch nhãn đóng góp bao nhiêu mAP
'''))

with open("d:/Viettel/VT_DL_K2/notebooks/01_train.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb(cells), f, ensure_ascii=False, indent=1)
print("wrote 01_train.ipynb with", len(cells), "cells")
