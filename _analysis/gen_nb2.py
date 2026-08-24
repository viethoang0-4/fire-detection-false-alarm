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

c = []

c.append(md(r'''
# Fire Detection — Notebook 2/2: Đánh giá false alarm + Inference

Notebook này **không train detector**. Nó nhận 3 weights từ Notebook 1 và trả lời câu hỏi chính của đồ án:

> Cách xử lý lớp `other` (vật thể giống lửa) nào giúp **giảm báo cháy sai** nhiều nhất,
> mà không hy sinh khả năng phát hiện cháy thật?

## Nội dung

1. mAP chuẩn trên test set (so sánh 3 biến thể, chỉ tính `fire` + `smoke`)
2. **Metric mức ảnh** — cái thực sự quan trọng với hệ thống cảnh báo:
   - `Recall`: % ảnh có cháy/khói thật được báo động
   - `FAR` (False Alarm Rate): % ảnh `other`-only (hoàng hôn, đèn xe) bị báo nhầm
   - Đường cong **FAR vs Recall** — biểu đồ chủ đạo của báo cáo
3. Xem ảnh bị báo nhầm nặng nhất (phân tích định tính)
4. **Tầng xác minh**: classifier nhẹ chạy trên crop để loại FP → đo mức cải thiện
5. Export ONNX + đo latency
6. Hàm inference dùng lại: ảnh / thư mục / video (luật cảnh báo K-of-N)

## Chuẩn bị trên Kaggle

- **Add Data**: dataset gốc + 3 output của Notebook 1 (chứa `A_best.pt`, `B_best.pt`, `C_best.pt`, `split.json`)
- Accelerator **GPU**, Internet **ON**
- Chạy hết notebook mất khoảng 15–25 phút (thêm ~10 phút nếu bật tầng xác minh)
'''))

c.append(code(r'''
!pip install -q "ultralytics>=8.3.0"
import ultralytics; ultralytics.checks()
'''))

c.append(md("## 1. Cấu hình + nạp lại split từ Notebook 1"))

c.append(code(r'''
import os, json, glob, shutil, time, collections
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from ultralytics import YOLO

WORK  = Path("/kaggle/working")
IMGSZ = 640          # phải khớp với lúc train
RUN_VERIFY = True    # bật tầng xác minh (mục 5)

# --- tìm weights của 3 biến thể ---
WEIGHTS = {}
for v in ("A", "B", "C"):
    hits = sorted(glob.glob(f"/kaggle/input/**/{v}_best.pt", recursive=True))
    if hits:
        WEIGHTS[v] = hits[0]
print("Weights tìm thấy:", {k: Path(p).parent.name for k, p in WEIGHTS.items()})
assert WEIGHTS, "Chưa add output của Notebook 1 vào input"

VNAMES = {"A": ["fire", "other", "smoke"], "B": ["fire", "smoke"], "C": ["fire", "smoke"]}

# --- nạp split.json ---
sp = sorted(glob.glob("/kaggle/input/**/split.json", recursive=True))
assert sp, "Không tìm thấy split.json"
blob   = json.load(open(sp[0]))
SPLITS = blob["split"]
LABELS = {k: [tuple(b) for b in v] for k, v in blob["labels"].items()}
print("Nạp split từ:", sp[0])

if not all(os.path.exists(p) for p in SPLITS["test"]):
    # đường dẫn /kaggle/input đổi tên giữa các phiên -> map lại theo tên file
    idx = {Path(p).name: p for p in glob.glob("/kaggle/input/**/images/*", recursive=True)}
    SPLITS = {s: [idx[Path(p).name] for p in v if Path(p).name in idx] for s, v in SPLITS.items()}
    LABELS = {idx[Path(k).name]: v for k, v in LABELS.items() if Path(k).name in idx}
    print("Đã ánh xạ lại đường dẫn theo tên file")
TEST = SPLITS["test"]
print("Ảnh test:", len(TEST))

def gt_pos(p):
    return any(b[0] in (0, 2) for b in LABELS[p])   # có fire hoặc smoke thật

POS = [p for p in TEST if gt_pos(p)]        # ảnh cháy/khói thật
NEG = [p for p in TEST if not gt_pos(p)]    # ảnh 'other'-only = nguồn báo động giả
print(f"  positive (fire/smoke): {len(POS)}")
print(f"  negative (other-only): {len(NEG)}   <-- tập đo false alarm")
'''))

c.append(code(r'''
# --- style biểu đồ dùng chung ---
PALETTE = {"A": "#0072B2", "B": "#009E73", "C": "#D55E00", "C+verify": "#8B5CB8"}
INK, MUTED, GRID, SURF = "#1a1a19", "#6b6b68", "#e6e6e3", "#fcfcfb"

def style_ax(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(SURF); ax.figure.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=0)
    if title:  ax.set_title(title, color=INK, loc="left", fontsize=12, pad=12)
    if xlabel: ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    return ax
'''))

c.append(md(r'''
## 2. mAP chuẩn trên test set

Test set giống hệt nhau ở cả 3 biến thể. Với biến thể A (3 lớp), ta chỉ lấy AP của
`fire` và `smoke` — dự đoán lớp `other` không tính vào mAP, đúng như mong muốn.
'''))

c.append(code(r'''
def build_test_dir(variant):
    # dựng lại thư mục test theo đúng ánh xạ lớp của biến thể để ultralytics val được
    names = VNAMES[variant]
    remap = {0: 0, 1: 1, 2: 2} if variant == "A" else {0: 0, 2: 1}
    ds = WORK / f"eval_{variant}"
    if ds.exists(): shutil.rmtree(ds)
    (ds / "test" / "images").mkdir(parents=True)
    (ds / "test" / "labels").mkdir(parents=True)
    for p in TEST:
        try:
            os.symlink(os.path.abspath(p), ds / "test" / "images" / Path(p).name)
        except OSError:
            shutil.copy(p, ds / "test" / "images" / Path(p).name)
        lines = [f"{remap[b[0]]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}"
                 for b in LABELS[p] if b[0] in remap]
        (ds / "test" / "labels" / f"{Path(p).stem}.txt").write_text("\n".join(lines))
    y = ds / "data.yaml"
    y.write_text(f"path: {ds}\ntrain: test/images\nval: test/images\ntest: test/images\n"
                 + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    return y

MODELS, MAP_ROWS = {}, []
for v, w in WEIGHTS.items():
    y = build_test_dir(v)
    MODELS[v] = YOLO(w)
    m = MODELS[v].val(data=str(y), split="test", imgsz=IMGSZ, plots=False, verbose=False)
    ap50   = dict(zip(m.box.ap_class_index.tolist(), m.box.ap50.tolist()))
    ap5095 = dict(zip(m.box.ap_class_index.tolist(), m.box.ap.tolist()))
    fs = [i for i, n in enumerate(VNAMES[v]) if n in ("fire", "smoke")]
    MAP_ROWS.append(dict(
        variant=v,
        fire_ap50  = ap50.get(VNAMES[v].index("fire"), 0),
        smoke_ap50 = ap50.get(VNAMES[v].index("smoke"), 0),
        mAP50      = float(np.mean([ap50.get(i, 0) for i in fs])),
        mAP50_95   = float(np.mean([ap5095.get(i, 0) for i in fs])),
    ))

print(f"{'biến thể':>9s} {'AP50 fire':>10s} {'AP50 smoke':>11s} {'mAP50':>8s} {'mAP50-95':>9s}")
for r in MAP_ROWS:
    print(f"{r['variant']:>9s} {r['fire_ap50']:10.3f} {r['smoke_ap50']:11.3f} "
          f"{r['mAP50']:8.3f} {r['mAP50_95']:9.3f}")
'''))

c.append(md(r'''
## 3. Metric mức ảnh — phần cốt lõi

mAP đo chất lượng box. Nhưng một hệ thống báo cháy chỉ cần trả lời **có / không** cho mỗi khung hình.
Vì vậy ta chấm điểm mỗi ảnh bằng `max confidence` của mọi dự đoán `fire`/`smoke`, rồi quét ngưỡng:

- **Recall** = tỉ lệ ảnh cháy thật được báo → càng cao càng tốt
- **FAR** = tỉ lệ ảnh `other`-only bị báo nhầm → càng thấp càng tốt

Dự đoán lớp `other` của biến thể A **không** kích hoạt cảnh báo — đó chính là cơ chế
biến thể A dùng để dập FP.
'''))

c.append(code(r'''
def detect_all(model, paths, names, conf=0.001, batch=32):
    # trả về {path: (scores, classes, xyxy)} cho mọi dự đoán fire/smoke
    fs = [i for i, n in enumerate(names) if n in ("fire", "smoke")]
    out = {}
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        for p, r in zip(chunk, model.predict(chunk, imgsz=IMGSZ, conf=conf, iou=0.7,
                                             verbose=False, device=0)):
            cls = r.boxes.cls.cpu().numpy().astype(int)
            cf  = r.boxes.conf.cpu().numpy()
            xy  = r.boxes.xyxy.cpu().numpy()
            k = np.isin(cls, fs)
            out[p] = (cf[k], cls[k], xy[k])
    return out

DETS = {}
for v, mdl in MODELS.items():
    t0 = time.time()
    DETS[v] = detect_all(mdl, TEST, VNAMES[v])
    print(f"biến thể {v}: dự đoán {len(TEST)} ảnh trong {time.time()-t0:.0f}s")

def img_scores(v, paths):
    d = DETS[v]
    return np.array([d[p][0].max() if len(d[p][0]) else 0.0 for p in paths])

CURVES = {}
TH = np.linspace(0.01, 0.99, 197)
for v in DETS:
    sp_, sn_ = img_scores(v, POS), img_scores(v, NEG)
    CURVES[v] = dict(recall=np.array([(sp_ >= t).mean() for t in TH]),
                     far   =np.array([(sn_ >= t).mean() for t in TH]))
'''))

c.append(code(r'''
def far_at_recall(cur, target):
    ok = cur["recall"] >= target
    return cur["far"][ok].min() if ok.any() else np.nan

def recall_at_far(cur, budget):
    ok = cur["far"] <= budget
    return cur["recall"][ok].max() if ok.any() else np.nan

print("Biến thể   FAR@recall.90   FAR@recall.95   Recall@FAR.05   FAR@conf.25   Recall@conf.25")
i25 = int(np.argmin(abs(TH - 0.25)))
SUMMARY = []
for v, cur in CURVES.items():
    row = dict(variant=v,
               far_r90=far_at_recall(cur, 0.90), far_r95=far_at_recall(cur, 0.95),
               rec_f05=recall_at_far(cur, 0.05),
               far_25=cur["far"][i25], rec_25=cur["recall"][i25])
    SUMMARY.append(row)
    print(f"{v:^9s} {row['far_r90']:14.3f} {row['far_r95']:15.3f} {row['rec_f05']:15.3f} "
          f"{row['far_25']:13.3f} {row['rec_25']:15.3f}")
'''))

c.append(md("### Biểu đồ chủ đạo — đánh đổi FAR ↔ Recall\n\nĐường nằm càng **thấp và lệch phải** càng tốt: cùng một mức phát hiện cháy thật, ít báo nhầm hơn."))

c.append(code(r'''
def plot_tradeoff(curves, title="Đánh đổi báo động giả và độ nhạy (mức ảnh)"):
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for v, cur in curves.items():
        col = PALETTE.get(v, "#8B5CB8")
        ax.plot(cur["recall"], cur["far"], color=col, linewidth=2, label=v)
        j = int(np.argmin(abs(TH - 0.25)))
        ax.plot(cur["recall"][j], cur["far"][j], "o", color=col, markersize=9,
                markeredgecolor=SURF, markeredgewidth=2, zorder=3)
        ax.annotate(v, (cur["recall"][j], cur["far"][j]), textcoords="offset points",
                    xytext=(9, 5), color=col, fontsize=10, fontweight="bold")
    ax.axvline(0.90, color=GRID, linewidth=1.2, linestyle="--", zorder=0)
    ax.annotate("recall 0.90", (0.90, ax.get_ylim()[1]), textcoords="offset points",
                xytext=(5, -12), color=MUTED, fontsize=8)
    style_ax(ax, title, "Recall trên ảnh có cháy/khói thật",
             "False alarm rate trên ảnh 'other'-only")
    ax.legend(frameon=False, labelcolor=MUTED, fontsize=9, title="biến thể",
              title_fontproperties={"size": 9})
    ax.set_xlim(0.3, 1.0)
    plt.tight_layout(); plt.show()
    return fig

fig = plot_tradeoff(CURVES)
fig.savefig(WORK / "far_vs_recall.png", dpi=160, facecolor=SURF)
print("Chấm tròn = ngưỡng conf mặc định 0.25")
'''))

c.append(md("## 4. Ảnh bị báo nhầm nặng nhất\n\nXem model nhầm ở đâu — phần này đưa thẳng vào báo cáo."))

c.append(code(r'''
from PIL import ImageDraw

def worst_fp_grid(v, k=8, cols=4):
    d = DETS[v]
    ranked = sorted(NEG, key=lambda p: -(d[p][0].max() if len(d[p][0]) else 0))[:k]
    rows = (k + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.3 * rows))
    fig.patch.set_facecolor(SURF)
    for ax, p in zip(np.array(axes).ravel(), ranked):
        im = Image.open(p).convert("RGB"); dr = ImageDraw.Draw(im)
        cf, cl, xy = d[p]
        if len(cf):
            b = xy[int(np.argmax(cf))]
            dr.rectangle(list(b), outline="#D55E00", width=3)
        ax.imshow(im); ax.axis("off")
        ax.set_title(f"conf {cf.max() if len(cf) else 0:.2f}", color=INK, fontsize=10)
    for ax in np.array(axes).ravel()[len(ranked):]:
        ax.axis("off")
    fig.suptitle(f"Biến thể {v} — ảnh 'other' bị báo cháy nhầm mạnh nhất",
                 color=INK, fontsize=12, x=0.01, ha="left")
    plt.tight_layout(); plt.show()

for v in DETS:
    worst_fp_grid(v)
'''))

c.append(md(r'''
## 5. Tầng xác minh — classifier trên crop

Ý tưởng: detector giữ độ nhạy cao, thêm một classifier nhẹ (MobileNetV3-Small) chạy trên
**crop của từng vùng nghi ngờ** để phân biệt lửa thật với vật thể giống lửa.

- Dữ liệu train lấy từ **split train** (không đụng test): crop `fire`/`smoke` = lớp 1, crop `other` = lớp 0
- Điểm cuối cùng: `score = conf_detector × p_fire` → vẽ lại đường cong ở mục 3

Mất khoảng 8–12 phút trên GPU.
'''))

c.append(code(r'''
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CROP = 128

def crop_box(img, box_xywhn, pad=0.15):
    W, H = img.size
    x, y, w, h = box_xywhn
    w, h = w * (1 + pad), h * (1 + pad)
    x1, y1 = max(0, (x - w / 2)) * W, max(0, (y - h / 2)) * H
    x2, y2 = min(1, (x + w / 2)) * W, min(1, (y + h / 2)) * H
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    return img.crop((x1, y1, x2, y2))

class CropDS(Dataset):
    def __init__(self, items, train):
        self.items = items
        self.tf = T.Compose(([T.RandomHorizontalFlip(), T.ColorJitter(0.2, 0.2, 0.2)] if train else [])
                            + [T.Resize((CROP, CROP)), T.ToTensor(),
                               T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        p, box, y = self.items[i]
        im = crop_box(Image.open(p).convert("RGB"), box)
        if im is None:
            im = Image.new("RGB", (CROP, CROP))
        return self.tf(im), y

def make_items(paths):
    it = []
    for p in paths:
        if p not in LABELS:
            continue
        for b in LABELS[p]:
            it.append((p, b[1:], 1 if b[0] in (0, 2) else 0))
    return it

if RUN_VERIFY:
    tr_items = make_items([p for p in SPLITS["train"] if p in LABELS])
    va_items = make_items([p for p in SPLITS["val"] if p in LABELS])
    print(f"crop train: {len(tr_items)} (fire/smoke {sum(y for _,_,y in tr_items)})")
    print(f"crop val  : {len(va_items)}")

    tl = DataLoader(CropDS(tr_items, True),  batch_size=128, shuffle=True,  num_workers=2)
    vl = DataLoader(CropDS(va_items, False), batch_size=256, shuffle=False, num_workers=2)

    net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, 2)
    net = net.to(DEV)

    w = torch.tensor([1.0, sum(1 - y for _, _, y in tr_items) / max(1, sum(y for _, _, y in tr_items))],
                     device=DEV, dtype=torch.float)
    crit = nn.CrossEntropyLoss(weight=w)
    opt  = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sch  = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=6)

    for ep in range(6):
        net.train()
        for x, y in tl:
            x, y = x.to(DEV, non_blocking=True), y.to(DEV, non_blocking=True)
            opt.zero_grad(); loss = crit(net(x), y); loss.backward(); opt.step()
        sch.step()
        net.eval(); ok = tot = 0
        with torch.no_grad():
            for x, y in vl:
                ok += (net(x.to(DEV)).argmax(1).cpu() == y).sum().item(); tot += len(y)
        print(f"epoch {ep+1}/6  val acc {ok/tot:.4f}")
    torch.save(net.state_dict(), WORK / "verifier.pt")
'''))

c.append(code(r'''
def rescore_with_verifier(v, paths, batch=256):
    # score = conf_detector * p_fire(crop)
    net.eval()
    tf = T.Compose([T.Resize((CROP, CROP)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    out, buf, meta = {}, [], []

    def flush():
        if not buf:
            return
        with torch.no_grad():
            pr = torch.softmax(net(torch.stack(buf).to(DEV)), 1)[:, 1].cpu().numpy()
        for (p, det_conf), q in zip(meta, pr):
            out[p] = max(out.get(p, 0.0), float(det_conf * q))
        buf.clear(); meta.clear()

    for p in paths:
        cf, cl, xy = DETS[v][p]
        out.setdefault(p, 0.0)
        if not len(cf):
            continue
        img = Image.open(p).convert("RGB"); W, H = img.size
        order = np.argsort(-cf)[:5]           # chỉ xác minh 5 box mạnh nhất
        for i in order:
            x1, y1, x2, y2 = xy[i]
            pw, ph = (x2 - x1) * 0.15, (y2 - y1) * 0.15
            cimg = img.crop((max(0, x1 - pw), max(0, y1 - ph),
                             min(W, x2 + pw), min(H, y2 + ph)))
            if cimg.size[0] < 4 or cimg.size[1] < 4:
                continue
            buf.append(tf(cimg)); meta.append((p, cf[i]))
            if len(buf) >= batch:
                flush()
    flush()
    return out

if RUN_VERIFY:
    BASE = max(SUMMARY, key=lambda r: (np.nan_to_num(r["rec_f05"])))["variant"]
    print("Áp tầng xác minh lên biến thể tốt nhất:", BASE)
    sp_ = rescore_with_verifier(BASE, POS); sn_ = rescore_with_verifier(BASE, NEG)
    a = np.array([sp_[p] for p in POS]); b = np.array([sn_[p] for p in NEG])
    CURVES[f"{BASE}+verify"] = dict(recall=np.array([(a >= t).mean() for t in TH]),
                                    far   =np.array([(b >= t).mean() for t in TH]))
    PALETTE[f"{BASE}+verify"] = "#8B5CB8"

    print(f"\n{'cấu hình':>12s} {'FAR@recall.90':>14s} {'Recall@FAR.05':>14s}")
    for v in (BASE, f"{BASE}+verify"):
        print(f"{v:>12s} {far_at_recall(CURVES[v],0.90):14.3f} {recall_at_far(CURVES[v],0.05):14.3f}")

    fig = plot_tradeoff(CURVES, "Tác động của tầng xác minh lên báo động giả")
    fig.savefig(WORK / "far_vs_recall_verify.png", dpi=160, facecolor=SURF)
'''))

c.append(md("## 6. Export ONNX + đo tốc độ"))

c.append(code(r'''
BEST = max(SUMMARY, key=lambda r: np.nan_to_num(r["rec_f05"]))["variant"]
m = MODELS[BEST]
onnx_path = m.export(format="onnx", imgsz=IMGSZ, opset=12, simplify=True, dynamic=False)
print("ONNX:", onnx_path)

import torch
x = torch.zeros(1, 3, IMGSZ, IMGSZ)
for dev in (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"]):
    net_ = m.model.to(dev).eval().float()
    xd = x.to(dev)
    with torch.no_grad():
        for _ in range(10): net_(xd)
        if dev == "cuda": torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(50): net_(xd)
        if dev == "cuda": torch.cuda.synchronize()
    dt = (time.time() - t0) / 50 * 1000
    print(f"{dev:5s}: {dt:6.1f} ms/ảnh   ({1000/dt:5.1f} FPS)")
'''))

c.append(md(r'''
## 7. Hàm inference dùng lại

`alarm_image` cho một ảnh, `alarm_video` cho video với **luật K-of-N**: chỉ báo động khi
có ≥ K trong N khung hình liên tiếp vượt ngưỡng — mẹo đơn giản nhưng cắt được phần lớn
FP nhấp nháy trên video thật.
'''))

c.append(code(r'''
FIRE_IDS = {v: [i for i, n in enumerate(VNAMES[v]) if n in ("fire", "smoke")] for v in VNAMES}

def alarm_image(path, variant=None, conf=0.25, use_verifier=False):
    v = variant or BEST
    r = MODELS[v].predict(path, imgsz=IMGSZ, conf=conf, verbose=False)[0]
    cls = r.boxes.cls.cpu().numpy().astype(int)
    cf  = r.boxes.conf.cpu().numpy()
    xy  = r.boxes.xyxy.cpu().numpy()
    k   = np.isin(cls, FIRE_IDS[v])
    score = float(cf[k].max()) if k.any() else 0.0
    if use_verifier and k.any() and RUN_VERIFY:
        img = Image.open(path).convert("RGB")
        tf = T.Compose([T.Resize((CROP, CROP)), T.ToTensor(),
                        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        i = int(np.argmax(cf * k))
        x1, y1, x2, y2 = xy[i]
        with torch.no_grad():
            q = torch.softmax(net(tf(img.crop((x1, y1, x2, y2))).unsqueeze(0).to(DEV)), 1)[0, 1].item()
        score *= q
    return dict(alarm=score >= conf, score=score,
                boxes=xy[k].tolist(), classes=[VNAMES[v][i] for i in cls[k]],
                annotated=r.plot())

def alarm_video(src, out="/kaggle/working/out.mp4", variant=None, conf=0.35, K=3, N=5):
    import cv2
    from collections import deque
    v = variant or BEST
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    hist, alarms, n = deque(maxlen=N), 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = MODELS[v].predict(frame, imgsz=IMGSZ, conf=conf, verbose=False)[0]
        cls = r.boxes.cls.cpu().numpy().astype(int)
        hist.append(bool(np.isin(cls, FIRE_IDS[v]).any()))
        on = sum(hist) >= K
        alarms += on; n += 1
        vis = r.plot()
        if on:
            cv2.rectangle(vis, (0, 0), (W - 1, H - 1), (0, 94, 213), 8)
            cv2.putText(vis, "FIRE ALARM", (16, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 94, 213), 3)
        wr.write(vis)
    cap.release(); wr.release()
    print(f"{n} khung hình, cảnh báo bật ở {alarms} khung ({alarms/max(n,1)*100:.1f}%) -> {out}")
    return out

# ví dụ:
# res = alarm_image(NEG[0], use_verifier=True); print(res["alarm"], res["score"])
# alarm_video("/kaggle/input/<video-dataset>/test.mp4")
'''))

c.append(md(r'''
## 8. Checklist cho báo cáo

Sau khi chạy xong bạn đã có đủ số liệu cho 4 đóng góp:

| # | Đóng góp | Bằng chứng |
|---|---|---|
| 1 | Split sạch chống rò rỉ | 14% ảnh trùng, so mAP random-split vs group-split |
| 2 | Làm sạch nhãn | mAP với `CLEAN_LABELS` True/False |
| 3 | **Cách xử lý hard negative** | bảng mục 3 + biểu đồ `far_vs_recall.png` |
| 4 | Tầng xác minh | bảng mục 5 + `far_vs_recall_verify.png` |

Câu chốt nên viết trong kết luận có dạng:
*"Ở mức phát hiện 90% ảnh cháy thật, biến thể X giảm tỉ lệ báo động giả từ a% xuống b%,
tương đương giảm N lần cảnh báo sai trên mỗi 1000 khung hình."*

Hạn chế cần nêu thẳng (giám khảo sẽ hỏi):
- Bộ dữ liệu chỉ có ảnh tĩnh — luật K-of-N chưa được đánh giá định lượng trên video
- Tập negative test chỉ ~200 ảnh, FAR có sai số khoảng ±3%
- Nhãn gốc còn nhiễu ngay cả sau khi hợp nhất
'''))

with open("d:/Viettel/VT_DL_K2/notebooks/02_inference_eval.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb(c), f, ensure_ascii=False, indent=1)
print("wrote 02_inference_eval.ipynb with", len(c), "cells")
