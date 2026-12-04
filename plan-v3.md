# Kế hoạch Triển khai Chi tiết Đề tài M35: Hard Example Fine-Tuning trên BDD100K với YOLO26s

> **Phiên bản**: `v3.0 (Production & Ablation-Hardened)`
> **Bộ dữ liệu**: BDD100K (12.000 ảnh trích xuất phân tầng từ 70k Train + 10k Val gốc · 10 class giao thông)
> **Kiến trúc cố định**: Ultralytics `YOLO26s` (`yolo26s.pt` · ~9.5M params · ~20.7–20.9B FLOPs · Native End-to-End NMS-free · STAL + ProgLoss)
> **Hạ tầng thực thi**: Local IDE GPU (`NVIDIA GeForce RTX 2070 8GB VRAM`, CUDA 12.x, FP16 AMP) + Pipeline QC định dạng CVAT + Streamlit Demo

---

## 1. Mục tiêu Nghiên cứu & Ba Giả thuyết Cốt lõi (Hypotheses)

Đề tài tiếp cận theo hướng **Data-Centric AI kết hợp Continual Fine-Tuning**: khóa cố định hoàn toàn kiến trúc mô hình `YOLO26s` để chứng minh rằng việc khai thác có chọn lọc các ca khó (**Hard Example Mining**), kết hợp kiểm soát nhiễu nhãn (**Noise-Aware QC**) và bộ nhớ phát lại (**Experience Replay**), giúp cải thiện mạnh năng lực nhận diện trong điều kiện khắc nghiệt mà không đánh đổi hiệu năng trên điều kiện thông thường:

* **Giả thuyết H1 (Tăng hiệu năng miền khó)**: Fine-tuning từ `M0` với tập ca khó sạch giúp tăng rõ rệt `Recall`, `mAP@50`, `mAP@50-95` và `AP_small` trên tập `Test-Hard` (ban đêm, mưa/sương mù, vật thể nhỏ $<32^2$ px, che khuất).
* **Giả thuyết H2 (Ưu thế của Hard Mining so với lấy mẫu ngẫu nhiên công bằng)**: Với cùng ngân sách khai thác `1.200 ảnh mới` từ `Mining Pool` và cùng bộ đệm `350 ảnh Replay`, mô hình `M2 (Hard + Replay)` vượt trội có ý nghĩa so với cả `M_rand (1.200 Random)` và `M_rand_replay (1.200 Random + 350 Replay)`.
* **Giả thuyết H3 (Chống Catastrophic Forgetting)**: Bổ sung `~30% Replay Buffer` (`~350 ảnh` từ `Train-Base`) giúp `M2` giữ vững (không suy giảm) `mAP@50-95` trên `Test-Normal` so với `M0` và khắc phục hiện tượng trôi phân phối của `M1 (Hard-only)`.

---

## 2. Giai đoạn 1: Thiết kế 5 Tập Dữ liệu BDD100K (12.000 Ảnh — Zero Data Leakage)

Do tập `20k test` gốc của BDD100K không công bố nhãn Ground Truth, toàn bộ dữ liệu đánh giá (`Val`, `Test-Normal`, `Test-Hard`) được trích xuất độc lập từ `10k val gốc`, còn dữ liệu huấn luyện & khai thác (`Train-Base`, `Mining Pool`) được trích xuất từ `70k train gốc` kèm kiểm tra phân tách theo nhóm `ride_prefix` (`file_name.split('-')[0]`):

| Tập dữ liệu | Số lượng | Nguồn gốc | Vai trò & Tiêu chí phân tầng |
| :--- | :---: | :--- | :--- |
| **`Train-Base`** | `3.500` | `70k train gốc` | Tập huấn luyện Baseline `M0` theo phân phối tự nhiên (đa số ban ngày/thời tiết thường) và cung cấp nguồn trích `Replay Buffer (~350 ảnh)`. |
| **`Mining Pool`** | `5.500` | `70k train gốc` | Tập dữ liệu chưa từng lộ diện trước `M0`, giàu bối cảnh phức tạp để chạy suy luận săn ca khó ở Giai đoạn 3. |
| **`Val`** | `1.000` | `10k val gốc` | Tập kiểm định trung gian phân tầng cân bằng (50% Normal + 50% Hard) để chọn `best.pt` và điều khiển Early Stopping. |
| **`Test-Normal`** | `1.000` | `10k val gốc` | Tập kiểm thử độc lập gồm cảnh giao thông ban ngày, trời quang, ít che khuất — đo mức độ quên bài cũ (*Catastrophic Forgetting*). |
| **`Test-Hard`** | `1.000` | `10k val gốc` | Tập kiểm thử độc lập gồm cảnh đêm (`night`), thời tiết xấu (`rainy/snowy/foggy`), mật độ vật thể nhỏ (`area < 32²`) và bị che khuất (`occluded=True`). |

### Quy tắc Bảo toàn Toàn vẹn Dữ liệu:
1. Chuẩn hóa 10 class chuẩn BDD100K: `0: person`, `1: rider`, `2: car`, `3: truck`, `4: bus`, `5: train`, `6: motor`, `7: bike`, `8: traffic light`, `9: traffic sign`.
2. Kiểm toán tự động bằng mã lệnh (`assert` giao bằng rỗng giữa cả 5 tập theo cả tên file lẫn mã SHA1/ID) và xuất 5 file manifest cố định kèm `seed=42`.
3. Đảm bảo các class đuôi dài (`train`, `motor`, `bike`, `rider`) đều có mặt ở mọi tập đánh giá để phép tính `mAP` 10 class ổn định.

---

## 3. Giai đoạn 2: Huấn luyện Baseline `M0` & Đánh giá BEFORE

* **Khởi tạo**: Trọng số tiền huấn luyện `yolo26s.pt` (Objects365 $\rightarrow$ COCO), tận dụng kiến trúc không DFL, cơ chế gán nhãn vật thể nhỏ **STAL**, cân bằng hàm mất mát **ProgLoss** và đầu ra **Native End-to-End NMS-free**.
* **Cấu hình huấn luyện `M0`**:
  * Tập train: `Train-Base (3.500 ảnh)` | Tập val: `Val (1.000 ảnh)`.
  * Độ phân giải: `imgsz = 640`, `amp = True` (FP16), `batch = 16` (tối ưu cho 8GB VRAM RTX 2070), `optimizer = 'MuSGD'`, `lr0 = 0.01`, `cos_lr = True`, `epochs = 25`, `patience = 8`, `close_mosaic = 5`.
* **Đánh giá BEFORE (`M0`)**:
  * Đo lường độc lập trên `Test-Hard (1.000)` và `Test-Normal (1.000)` ở chế độ NMS-free nhất quán.
  * Lưu trọn bộ chỉ số: `mAP@50`, `mAP@50-95`, `Precision`, `Recall`, `AP_small` (theo chuẩn `pycocotools` cho box $< 32^2$ px trên ảnh gốc $1280 \times 720$), phân rã theo `Night / Weather / Per-class`.

---

## 4. Giai đoạn 3: Săn Ca Khó (Hard Example Mining) & Kiểm soát Nhiễu Nhãn (Data QC)

### 4.1. Suy luận & So khớp trên `Mining Pool (5.500 ảnh)`
Chạy `M0` trên toàn bộ `5.500 ảnh` chưa thấy; thực hiện ghép cặp tham lam tối ưu (*IoU matching* với ngưỡng `IoU >= 0.5` cùng class) giữa dự đoán của `M0` và nhãn Ground Truth.

### 4.2. Công thức Toán học `Hardness Score` Chống Bẫy Nhiễu Nhãn
Với mỗi ảnh $I$ trong `Mining Pool` có $N_{\text{GT}}$ vật thể thật, điểm độ khó $H(I)$ được định nghĩa:

$$H(I) = \frac{1}{\max(N_{\text{GT}}, 1) + 2} \left( 1.5 \cdot N_{\text{FN}} + 2.5 \cdot N_{\text{FN\_crit}} + 1.2 \cdot \sum_{k \in \text{TP}} (1 - \text{IoU}_k) + \min\big(3.0,\; 1.0 \cdot N_{\text{FP\_hard}}\big) \right)$$

Trong đó:
* $N_{\text{FN}}$: Số vật thể Ground Truth bị bỏ sót (`IoU < 0.5`).
* $N_{\text{FN\_crit}}$: Số ca bỏ sót thuộc nhóm **VRU** (`person`, `rider`, `bike`, `motor`), class hiếm (`bus`, `train`) hoặc **vật thể nhỏ** (`area < 32²` px).
* $N_{\text{FP\_hard}}$: Số dự đoán dương tính giả tự tin cao (`conf >= 0.6`, `IoU_max < 0.2`), được **chặn trần tại 3.0** nhằm ngăn các ảnh bị thiếu nhãn gốc BDD100K thống trị điểm số.

### 4.3. Lọc Nhiễu Nhãn (`Suspected Missing GT`) & Phân tầng Top `1.200 Hard-Train`
1. **Phát hiện & Xử lý Nhiễu Nhãn (QC)**: Tách riêng các dự đoán cực kỳ tự tin của `M0` (`conf >= 0.80` nhưng `IoU_max_any_class < 0.1` — dấu hiệu điển hình của *Missing Annotation* trong BDD100K) và các box GT suy biến (`w < 2` hoặc `h < 2` px). Xuất gói dữ liệu chuẩn CVAT + bảng ảnh trực quan cho Top 200 ca nghi vấn cao nhất, đồng thời áp dụng cơ chế lọc/bảo vệ nhãn sạch trước khi đưa vào `Hard-Train`.
2. **Lọc Phân tầng (`Stratified Top-K = 1.200`)**: Tuyển chọn 1.200 ảnh điểm $H(I)$ cao nhất theo hạn ngạch mục tiêu: **30% Ban đêm (`night`) · 20% Thời tiết xấu (`rainy/snowy/foggy/dawn-dusk`) · 30% VRU & Class hiếm · 20% Vật thể nhỏ & Che khuất**.

---

## 5. Giai đoạn 4: Fine-Tuning & Thiết kế Đối chứng Ablation Công bằng

Tất cả nhánh thực nghiệm đều khởi tạo trọng số từ **cùng `Checkpoint M0`**, khóa kiến trúc `YOLO26s`, dùng `Val (1.000)` để chọn `best.pt`, và cấu hình tinh chỉnh ổn định:
* `optimizer = 'MuSGD'` (tắt `auto` để không bị ghi đè tốc độ học), `lr0 = 0.001`, `lrf = 0.05`, `cos_lr = True`, `warmup_epochs = 2.0`, `epochs = 15`, `batch = 16`, `mosaic = 0.4`, `close_mosaic = 8` (tắt Mosaic ở nửa cuối quá trình fine-tune để giữ nguyên chi tiết vật thể nhỏ và phân phối ánh sáng thật).

| Mã mô hình | Tập dữ liệu Fine-Tune | Số ảnh | Vai trò khoa học trong Ablation |
| :--- | :--- | :---: | :--- |
| **`M0`** | *(Không fine-tune)* | `0` | Mốc chuẩn ban đầu (*Baseline*). |
| **`M_rand`** | `1.200 ảnh` ngẫu nhiên từ `Mining Pool` | `1.200` | Đối chứng ngẫu nhiên cùng ngân sách với `M1`. |
| **`M_rand_replay`** | `1.200 Random` + `350 Replay` từ `Train-Base` | `1.550` | **Đối chứng công bằng tuyệt đối** (cùng tổng ảnh & số bước lặp với `M2`). |
| **`M1 (Hard-only)`** | `100% Hard-Train` | `1.200` | Đánh giá mức tăng trên miền khó và phơi bày rủi ro quên ảnh thường. |
| **`M2 (Hard + Replay)`** | `1.200 Hard-Train` + `350 Replay (~30%)` | `1.550` | **Mô hình đề xuất chính**: tối đa hóa Hard Recall/mAP và chống quên bài cũ. |
| **`M3 (Bonus Aug)`** | `M2` + Albumentations nhẹ (Mưa/Sương/Thiếu sáng cho VRU) | `1.550+` | Nhánh mở rộng khảo sát tăng cường tổng hợp có mục tiêu cho class hiếm. |

---

## 6. Giai đoạn 5: Đánh giá AFTER, Phân tích Lỗi & Bàn giao Hệ thống

1. **Đánh giá Định lượng Toàn diện**: Chạy đánh giá đồng loạt `M0, M_rand, M_rand_replay, M1, M2, M3` trên bộ đôi cố định `Test-Hard (1.000)` và `Test-Normal (1.000)` (kèm `AP_small` theo chuẩn COCO, Recall VRU, Night mAP, và độ lệch `Forgetting Delta` trên `Test-Normal`).
2. **Error Analysis Trực quan (Before vs. After)**: Thống kê số lượng ca cứu thành công (`FN → TP`), mức giảm dương tính giả (`FP`), và phân tích các nhóm lỗi còn tồn đọng.
3. **Ứng dụng Demo & Tái lập**: Xây dựng ứng dụng **Streamlit Viewer** so sánh trực tiếp `M0 (Before)` vs `M2 (After)` theo từng nhóm cảnh khó, biểu đồ Ablation tương tác, trọn bộ trọng số `.pt` và mã nguồn tái lập hoàn chỉnh.
