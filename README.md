# Giảm tỷ lệ báo cháy sai trong phát hiện cháy/khói bằng Deep Learning

Đồ án cuối khóa — Deep Learning ứng dụng (Viettel DL K2).

**Câu hỏi nghiên cứu:** Cho model nhìn thấy **vật thể giống lửa** (hoàng hôn, đèn pha xe,
đèn đường vàng) trong lúc huấn luyện có làm giảm báo động giả không? Và **gán nhãn tường minh**
cho chúng có tốt hơn chỉ coi chúng là nền không?

---

## 1. Trạng thái hiện tại

| Hạng mục | Trạng thái |
|---|---|
| Phân tích dữ liệu (EDA, khử trùng, đo nhiễu nhãn) | ✅ xong |
| Pipeline chuẩn bị dữ liệu + chia split | ✅ xong, đã kiểm chứng trên data thật |
| Notebook training (3 biến thể) | ✅ xong, chưa chạy |
| Notebook đánh giá false alarm + inference | ✅ xong, chưa chạy |
| Kết quả thực nghiệm | ⬜ chưa có |
| Baseline đối chiếu (rule-based, classifier, RT-DETR) | ⬜ chưa làm |
| Báo cáo + slide | ⬜ chưa làm |

---

## 2. Dữ liệu

**Nguồn:** [Fire Detection v1 — Roboflow Universe](https://universe.roboflow.com/fire-dataset-tp9jt/fire-detection-sejra/dataset/1) (CC BY 4.0), export định dạng YOLOv8.

| | |
|---|---|
| Ảnh | 8.939 — **toàn bộ nằm trong `train/`** |
| Bounding box | 24.091 (trung bình 2,7 box/ảnh, tối đa 34) |
| Kích thước | 416×416, resize kiểu **stretch** (méo tỉ lệ gốc) |
| Lớp | `fire` 13.914 (57,8%) · `smoke` 5.332 (22,1%) · `other` 4.845 (20,1%) |
| Ảnh không nhãn | 0 |

**Đồng xuất hiện các lớp trong một ảnh:**
`fire` 3.707 · `fire+smoke` 2.896 · `other` 1.043 · `fire+other` 588 · cả 3 lớp 513 · `smoke` 154 · `other+smoke` 38

Dataset **không có video**, chỉ ảnh tĩnh.

---

## 3. Năm phát hiện đáng chú ý

### 3.1. Lớp `other` = vật thể giống lửa nhưng không phải lửa

Kiểm chứng bằng cách vẽ box lên các ảnh chỉ có nhãn `other` (xem `_analysis/vis_other.jpg`):
**ánh hoàng hôn trên mây, đèn pha ô tô, đèn đường vàng**.

Đây là **hard negative đã được gán nhãn sẵn** — và là đặc trưng giá trị nhất của bộ dữ liệu.
Phần lớn dự án fire detection gặp lớp này sẽ xoá đi vì tưởng là rác. Cả đồ án xoay quanh việc
khai thác nó.

### 3.2. `data.yaml` trỏ vào thư mục không tồn tại

File khai `val: ../valid/images` và `test: ../test/images`, nhưng repo chỉ có `train/`.
**Bắt buộc phải tự chia split** — và đây lại là cơ hội (xem 3.3).

### 3.3. 14,1% ảnh trùng / gần trùng → chia ngẫu nhiên sẽ cho mAP ảo

Hash toàn bộ 8.939 ảnh bằng dHash 8×8:

```
Cụm ảnh khác biệt : 8.222 / 8.939
Cụm có trùng lặp  : 539 cụm, liên quan 1.256 ảnh (14,1%)
```

Trùng **chéo** giữa các prefix (`large_-2800-` ≡ `middle_-1045-`), nghĩa là prefix
`large/middle/small` biểu thị **mức độ lớn của đám cháy**, không phải nguồn ảnh.

Nếu chia ngẫu nhiên, cùng một ảnh xuất hiện ở cả train lẫn test → mAP bị thổi phồng.
Giải pháp: chia theo **cụm** (group-aware split).

### 3.4. Nhiễu nhãn nặng — đo được bằng con số

Trong 539 cụm ảnh trùng nhau, **359 cụm (66,6%) có nhãn mâu thuẫn** — cùng một ảnh,
người gán nhãn khác nhau:

| Ảnh | Nhãn bản 1 | Nhãn bản 2 |
|---|---|---|
| `large_-1002-` | 1 × `fire` | 2 × `fire`, 3 × `smoke` |
| `large_-1003-` | `fire`, `fire`, `smoke` | `fire`, `other`, `other` |
| `large_-1001-` | `fire`, `fire`, `smoke` | `fire`, `fire` |

Thêm nữa: ảnh cháy rừng rõ ràng (`large_-223-`) chỉ được gán một box `other`, **thiếu hẳn**
box `fire` — thiếu nhãn chứ không phải nhãn sai.

Sau khi hợp nhất (lấy phiên bản nhãn đầy đủ nhất cho cả cụm): **717 ảnh được sửa nhãn**,
tổng box tăng 24.091 → **25.157**.

### 3.5. Vật thể nhỏ chiếm tỉ trọng lớn

| Lớp | Cạnh trung vị | < 32px (small) | > 50% khung |
|---|---|---|---|
| `fire` | 90,9 px | 14,5% | 15,7% |
| `other` | 47,3 px | **31,6%** | 2,6% |
| `smoke` | 132,5 px | 1,9% | 20,4% |

Vì vậy train ở `imgsz=640` dù ảnh gốc chỉ 416. Ngoài ra có **223 box phủ > 81% khung ảnh**
(chủ yếu `fire`) — nhãn ẩu, có cờ `DROP_HUGE` để thí nghiệm loại bỏ.

---

## 4. Thiết kế thí nghiệm

### Ba biến thể — ablation có kiểm soát

Chỉ đổi **đúng một yếu tố**: cách xử lý ảnh chứa vật thể giống lửa trong tập train.

| Biến thể | Lớp | Ảnh `other`-only trong train | Model học được gì |
|---|---|---|---|
| **A** | 3 (`fire`,`other`,`smoke`) | giữ, kèm box `other` | "vùng cam này là vật thể tên `other`, **không phải** `fire`" — hard negative **tường minh** |
| **B** | 2 (`fire`,`smoke`) | **loại bỏ** | không biết hoàng hôn/đèn xe tồn tại — **baseline đối chứng** |
| **C** | 2 (`fire`,`smoke`) | giữ, **nhãn rỗng** | "vùng cam này là nền, đừng kích hoạt" — hard negative **ngầm** |

Lúc suy luận, dự đoán lớp `other` của biến thể A **không kích hoạt cảnh báo** — đó chính là
cơ chế nó dùng để dập false positive.

**Val và test giống hệt nhau ở cả 3 biến thể**, cùng seed, cùng split, cùng siêu tham số
→ chênh lệch FAR quy được về đúng cách xử lý negative.

Không đoán trước được kết quả: **A** cho tín hiệu học mạnh nhất nhưng tốn capacity cho một lớp
không ai cần và có thể gây nhầm lẫn `fire ↔ other` ngay trong head phân loại; **C** rẻ hơn
nhưng lực đè nền yếu và không có định vị.

Nếu **A ≈ C**, đó vẫn là kết quả có giá trị: *gán nhãn tường minh cho vật thể gây nhiễu không
đáng công — chỉ cần đưa chúng vào tập train dưới dạng ảnh nền là đủ.*

### Split sau khi xử lý (group-aware + stratified 70/10/20, seed 42)

```
split    ảnh   có fire/smoke   other-only (tập đo false alarm)
train   6.257          5.528          729
val       894            790          104
test    1.788          1.579          209
```

Số ảnh train theo biến thể: **A** 6.257 · **B** 5.528 (bỏ 729 ảnh negative) · **C** 6.257
(trong đó 729 file nhãn rỗng).

Kiểm chứng đã chạy trên dữ liệu thật:

```
[OK] cụm ảnh bị tách ra nhiều split : 0        (không rò rỉ train↔test)
[OK] tổng ảnh sau split             : 8.939 / 8.939
[OK] biến thể B: train 5.528 = 6.257 − 729
[OK] biến thể C: đúng 729 file nhãn rỗng
[OK] nhãn sinh ra: 0 dòng lỗi, class id đúng giới hạn từng biến thể
```

### Model

`yolo11s` (Ultralytics), `imgsz=640`, 60 epoch, batch 16, seed 42, patience 20.

> Lưu ý: `ultralytics>=8.3.0` là version **thư viện**, không phải version model.
> YOLO11 khác YOLOv8 ở block `C3k2` thay `C2f` và khối attention `C2PSA` sau SPPF —
> nhẹ hơn (~9,4M vs ~11,2M tham số size s) và chính xác hơn trên COCO.

---

## 5. Metric

### Đã cài đặt

**Mức box:** `mAP50`, `mAP50-95`, AP từng lớp. Với biến thể A chỉ lấy AP của `fire` và `smoke`
— dự đoán lớp `other` không tính vào mAP, đúng như mong muốn.

**Mức ảnh** (cái thực sự quan trọng với hệ thống cảnh báo — mỗi khung hình chỉ cần trả lời có/không):

- **Recall** — % ảnh có cháy/khói thật được báo động
- **FAR** (False Alarm Rate) — % ảnh `other`-only bị báo nhầm
- `FAR@recall=0.90`, `FAR@recall=0.95`, `Recall@FAR=0.05`
- Đường cong **FAR ↔ Recall** quét toàn dải ngưỡng → biểu đồ chủ đạo của báo cáo

**Triển khai:** latency GPU/CPU, FPS, export ONNX.

### Dự kiến bổ sung

- **FPPI + MR⁻²** (log-average miss rate) — chuẩn của các bài toán detection coi trọng FP
- **AP / AUROC mức ảnh** — một con số không phụ thuộc ngưỡng
- **ECE + reliability diagram** — confidence có đáng tin không (bài toán này xoay quanh chọn ngưỡng)
- **mAP tách theo kích thước đối tượng** — vì 31,6% box `other` < 32px
- **Phân rã nguồn lỗi kiểu TIDE** — FP đến từ nền hay nhầm lớp

### Baseline dự kiến

1. **Rule-based màu** (YCbCr/HSV — Chen 2004, Çelik & Demirel 2009): baseline kinh điển,
   dự kiến thất bại nặng trên ảnh `other` → lập luận mở đầu cho báo cáo
2. **Classifier toàn ảnh** (ResNet18/EfficientNet-B0): có cần detector không?
3. **RT-DETR**, **thang yolo11n/s/m**, **yolov8s**: so kiến trúc và Pareto accuracy ↔ latency
4. **Zero-shot** (Grounding DINO / OWLv2): chứng minh giá trị của fine-tune

---

## 6. Tầng xác minh (verification stage)

Detector giữ độ nhạy cao, thêm **MobileNetV3-Small** chạy trên crop của từng vùng nghi ngờ
để phân biệt lửa thật với vật thể giống lửa.

- Train trên crop lấy từ **split train** (không đụng test): crop `fire`/`smoke` → lớp 1, crop `other` → lớp 0
- Điểm cuối: `score = conf_detector × p_fire`
- Chỉ xác minh 5 box mạnh nhất mỗi ảnh

---

## 7. Cấu trúc

```
.
├── README.md                       # file này
├── data.yaml                       # từ Roboflow (val/test trỏ vào thư mục không tồn tại)
├── train/                          # DỮ LIỆU — không commit, xem mục 8
│   ├── images/                     # 8.939 ảnh, ~211 MB
│   └── labels/                     # 8.939 file nhãn YOLO
├── notebooks/
│   ├── 01_train.ipynb              # khử trùng → hợp nhất nhãn → split → dựng biến thể → train
│   └── 02_inference_eval.ipynb     # mAP, FAR↔Recall, tầng xác minh, ONNX, inference ảnh/video
└── _analysis/
    ├── gen_nb1.py, gen_nb2.py      # script sinh notebook
    ├── smoketest.py                # kiểm chứng pipeline dữ liệu trên data thật
    └── vis_other.jpg               # 3 ví dụ lớp `other` đã vẽ box (dùng cho slide)
```

## 8. Cách chạy

### Chuẩn bị dữ liệu

Tải từ [Roboflow Universe](https://universe.roboflow.com/fire-dataset-tp9jt/fire-detection-sejra/dataset/1)
(YOLOv8 format) và giải nén vào thư mục gốc — dữ liệu **không được commit** vào repo.

### Trên Kaggle

1. **Add Data** → upload thư mục dataset (có `train/images`, `train/labels`, `data.yaml`)
2. Settings → Accelerator **GPU T4 x2** hoặc **P100**, Internet **ON**
3. Chạy `01_train.ipynb` **ba lần**, mỗi lần đổi `CFG["VARIANT"]` = `"A"` → `"B"` → `"C"`
   (~1,5–2h mỗi lần). Sau mỗi lần: **Save Version**
4. Chạy `02_inference_eval.ipynb`, add cả 3 output của bước 3 làm input
   (notebook tự tìm `A_best.pt` / `B_best.pt` / `C_best.pt` và `split.json`)

**Lưu ý:** `IMGSZ` ở Notebook 2 phải khớp Notebook 1 (mặc định 640 cả hai).

---

## 9. Kết quả

*Chưa chạy — bảng để trống chờ điền.*

| Biến thể | mAP50 | mAP50-95 | FAR@recall .90 | Recall@FAR .05 |
|---|---|---|---|---|
| A — negative tường minh | | | | |
| B — không negative | | | | |
| C — negative ngầm | | | | |
| C + tầng xác minh | | | | |

Câu kết luận dự kiến có dạng:

> *"Ở mức phát hiện 90% ảnh cháy thật, việc đưa hard negative vào train giảm tỷ lệ báo động giả
> từ **X%** xuống **Y%**, tương đương giảm N lần cảnh báo sai trên mỗi 1.000 khung hình."*

---

## 10. Hạn chế đã biết

- **Không có video** — luật cảnh báo K-of-N đã cài trong `alarm_video()` nhưng chưa được
  đánh giá định lượng, chỉ demo định tính
- **Tập negative test chỉ 209 ảnh** → FAR có sai số khoảng ±3%. Muốn chắc hơn thì đổi
  `SPLIT` thành `(0.65, 0.10, 0.25)`
- **Nhãn gốc còn nhiễu** ngay cả sau khi hợp nhất — chiến lược "lấy bản đầy đủ nhất" là
  heuristic, không phải nhãn vàng
- **Ảnh resize stretch về 416×416** từ nguồn — tỉ lệ gốc đã mất, không khôi phục được
- Ảnh chủ yếu là ảnh web/báo chí, **không phải camera giám sát** → khoảng cách miền
  (domain gap) với ứng dụng thực tế

## 11. Việc tiếp theo

1. Chạy 3 biến thể, điền bảng mục 9
2. Thêm metric mở rộng (mục 5) và baseline (mục 5)
3. Ablation phụ: `CLEAN_LABELS=False` để đo đóng góp riêng của việc làm sạch nhãn;
   split ngẫu nhiên vs group-aware để đo mức "mAP ảo" do rò rỉ
4. Demo app + báo cáo + slide

---

## Giấy phép

Dữ liệu: CC BY 4.0 (Roboflow Universe). Ultralytics YOLO: AGPL-3.0.
