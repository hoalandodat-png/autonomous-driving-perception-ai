# CẨM NANG GIẢI THÍCH CHI TIẾT MÃ NGUỒN TOÀN DỰ ÁN (PYTHON & JAVA ONNX)

Tài liệu này giải thích rõ chức năng, luồng dữ liệu và ý nghĩa từng hàm/công thức trong toàn bộ mã nguồn của đề tài **M35: Hard Example Fine-Tuning trên BDD100K với YOLO26s**, giúp bạn đọc hiểu hoặc thuyết trình bảo vệ đồ án dễ dàng.

---

## 1. Sơ Đồ Kết Nối Giữa Các Tệp Mã Nguồn

```text
F:\ĐỀ TÀI\
│
├── src/config.py                           <-- Trung tâm hằng số, đường dẫn, 10 class & siêu tham số
│
├── run_pipeline_m35.py                     <-- Trình chạy tự động 5 giai đoạn nối tiếp nhau:
│    ├── [1] src/step1_prepare_bdd100k.py   --> Tải, lọc ảnh hỏng & chia 5 tập Zero-Leakage (12.000 ảnh)
│    ├── [2] src/step2_train_m0.py          --> Huấn luyện Baseline M0 & chấm điểm BEFORE
│    ├── [3] src/step3_hard_mining_qc.py    --> Chấm Hardness Score, xuất gói CVAT QC & lọc 1.200 ca khó
│    ├── [4] src/step4_finetune_ablation.py --> Tinh chỉnh 5 mô hình đối chứng (M_rand..M3) từ M0
│    └── [5] src/step5_evaluate_and_report.py-> Chấm điểm AFTER đồng loạt, kiểm định H1-H3 & vẽ biểu đồ
│
├── src/utils_eval.py                       <-- Thư viện lõi tính IoU, COCO AP_small, Night mAP & đếm TP/FP/FN
├── src/step_extra_diagnostics_and_onnx.py  <-- Vẽ biểu đồ chẩn đoán điểm yếu M0 & xuất file .onnx
├── src/inspect_pt_models.py                <-- Giải mã cấu trúc nhị phân của các file .pt ra Markdown
│
├── app_demo.py                             <-- Giao diện Web Demo tương tác 5 bước (Python + Streamlit)
│
└── java_src/m35/                           <-- Phần mềm Desktop độc lập bằng Java 26 + Microsoft ONNX Runtime
     ├── Yolo26OnnxDetector.java            --> Bộ suy luận đồ thị ONNX (Letterbox 640x640 + vẽ khung Java2D)
     └── M35TrafficVisionApp.java           --> Giao diện cửa sổ Swing đặt song song M0.onnx vs M3.onnx
```

---

## 2. Giải Thích Chi Tiết Từng Module Python (`src/`)

### 2.1. `src/config.py` — Cấu hình trung tâm
* **`CLASSES` (0..9)**: Định nghĩa thứ tự chuẩn 10 lớp của BDD100K (`person`, `rider`, `car`, `truck`, `bus`, `train`, `motor`, `bike`, `traffic light`, `traffic sign`).
* **`VRU_CLASS_IDS = {0, 1, 6, 7}`**: Nhóm người tham gia giao thông dễ tổn thương (*người đi bộ, người lái xe 2 bánh, mô tô, xe đạp*) — nhóm được ưu tiên trọng số cao khi săn ca khó.
* **`SMALL_AREA_PX = 32 * 32`**: Ngưỡng diện tích chuẩn của bộ thước đo quốc tế COCO để phân loại vật thể nhỏ (`< 1.024 px²` trên ảnh $1280 \times 720$).
* **`FT_LR0 = 0.001` & `FT_CLOSE_MOSAIC = 8`**: Giữ tốc độ học nhỏ bằng 1/10 lúc train mới để không làm hỏng trọng số gốc `M0`, đồng thời tắt ghép 4 ảnh Mosaic ở nửa cuối chu kỳ để mô hình nhìn rõ vật thể nhỏ ở kích thước thật.

### 2.2. `src/step1_prepare_bdd100k.py` — Lọc tệp & Chia 5 tập Zero-Leakage
* **`load_raw_metadata()`**: Quét 80.000 nhãn JSON gốc, cắt tọa độ nằm gọn trong khung $1280 \times 720$, loại bỏ các hộp lỗi `< 2 px` và gắn cờ ngữ cảnh (`is_night`, `is_bad_weather`, `n_small`, `n_occ`).
* **`select_5_splits()`**:
  * Tách `Val (1.000)`, `Test-Normal (1.000)` và `Test-Hard (1.000)` từ tập `10k val gốc` (vì tập `20k test gốc` của BDD100K không công bố đáp án).
  * Tách `Train-Base (3.500)` và `Mining Pool (5.500)` từ `70k train gốc` **theo nhóm mã chuyến đi `ride_prefix`** (`file_name.split('-')[0]`), đảm bảo hai khung hình từ cùng một chuyến xe không bao giờ nằm ở hai tập khác nhau.
* **`download_and_verify_one()`**: Dùng phiên `requests.Session()` giữ kết nối bền vững (`HTTP Keep-Alive`), tải ảnh, gọi `Image.verify()` kiểm tra ảnh không hỏng byte rồi quy đổi tọa độ sang định dạng chuẩn hóa `[0..1]` của YOLO.
* **`run_zero_leakage_audit()`**: Dùng phép toán giao tập hợp (`set_A & set_B == 0`) kiểm tra chéo cả 5 tập và tạo mã băm `SHA256` chống thay đổi dữ liệu.

### 2.3. `src/utils_eval.py` — Động cơ chấm điểm chuẩn COCO & phân tích lỗi
* **`compute_iou_matrix()`**: Tính nhanh ma trận độ chồng lấp $IoU = \frac{\text{Diện tích giao}}{\text{Diện tích hợp}}$ giữa mọi cặp hộp dự đoán và hộp nhãn thật bằng phép toán vector hóa NumPy.
* **`compute_subset_map()`**: Tính `mAP@50` và `mAP@50-95` nội suy 101 điểm cho riêng vật thể nhỏ (`AP_small`), cảnh đêm (`Night_mAP50`) và nhóm `VRU`. Áp dụng cơ chế *ignore region* chuẩn COCO để không phạt nhầm các dự đoán trúng vật thể kích thước vừa/lớn khi đang chấm điểm riêng vật thể nhỏ.
* **`operational_error_tally()`**: Chốt ngưỡng vận hành thực tế `conf = 0.25` để đếm chính xác từng vật thể bắt trúng (`TP`), bắt nhầm (`FP`) và bỏ sót (`FN`) trên mỗi bức ảnh.

### 2.4. `src/step2_train_m0.py` — Huấn luyện mốc chuẩn `M0`
* Nạp `yolo26s.pt`, khai báo tường minh `optimizer="MuSGD"` (nếu để mặc định `auto`, thư viện Ultralytics sẽ tự ý đổi sang `AdamW` và ghi đè tốc độ học khi số bước lặp `< 10.000`).
* Khoá cố định tệp `checkpoints/M0_baseline_best.pt` và chấm điểm **BEFORE** làm căn cứ chẩn đoán điểm yếu.

### 2.5. `src/step3_hard_mining_qc.py` — Săn ca khó & Khử nhiễu nhãn CVAT
* **`score_mining_pool()`**: Chấm điểm độ khó cho từng ảnh trong `5.500 ảnh` chưa thấy theo công thức:
  $$H(I) = \frac{1.5 \cdot N_{\text{FN}} + 2.5 \cdot N_{\text{FN\_crit}} + 1.2 \cdot \sum (1 - \text{IoU}) + \min(3.0, N_{\text{FP\_hard}})}{\max(N_{\text{GT}}, 1) + 2}$$
  Việc dùng `min(3.0, N_FP_hard)` ngăn chặn các bức ảnh bị người gán nhãn BDD100K bỏ quên vẽ hộp chiếm quyền ưu tiên.
* **`perform_cvat_qc_and_clean()`**: Gom các hộp mà `M0` tự tin `>= 80%` nhưng không khớp nhãn gốc nào (`IoU < 0.10`) để xuất tệp `cvat_top200_qc_annotations.xml` và tự động khôi phục các nhãn thiếu rõ ràng (`conf >= 0.85`).
* **`stratified_select_hard_1200()`**: Rút đúng 1.200 ca khó sạch theo hạn ngạch `30% Đêm · 20% Mưa/Xấu · 30% VRU/Hiếm · 20% Nhỏ & Khuất`.
* **`create_m3_synthetic_weather_vru()`**: Dùng `Albumentations` tạo thêm mưa, sương mù và giảm sáng nhẹ trên 240 ảnh chứa VRU hiếm cho nhánh `M3`.

### 2.6. `src/step4_finetune_ablation.py` & `src/step5_evaluate_and_report.py`
* **`step4_finetune_ablation.py`**: Tinh chỉnh 5 mô hình từ `M0` với `warmup_bias_lr = 0.0` (tránh cú sốc tốc độ học `0.1` mặc định ở tầng bias làm hỏng đầu phân loại của `MuSGD`) và trộn `350 ảnh Replay` từ `Train-Base` ở `M2`/`M3` để chống quên bài cũ (*Catastrophic Forgetting*).
* **`step5_evaluate_and_report.py`**: Chấm điểm cả 6 mô hình trên cùng tập Test, vẽ biểu đồ cột/phân tán và ghép ảnh trực quan các ca khó được cứu sống (`before_vs_after_rescued_cases.jpg`).

---

## 3. Giải Thích Mã Nguồn Ứng Dụng Java ONNX (`java_src/m35/`)

### 3.1. `Yolo26OnnxDetector.java`
* **`Yolo26OnnxDetector(Path onnxModelPath)`**: Khởi tạo môi trường `OrtEnvironment` và phiên suy luận `OrtSession` của Microsoft ONNX Runtime với mức tối ưu hóa đồ thị cực đại (`ALL_OPT`).
* **`predict(BufferedImage image, float confThresh, float iouThresh)`**:
  1. **Tiền xử lý Letterbox**: Thu nhỏ ảnh $1280 \times 720$ về $640 \times 360$ rồi đặt vào chính giữa khung vuông $640 \times 640$ nền xám `RGB(114, 114, 114)` để không làm méo hình dáng phương tiện.
  2. **Đóng gói Tensor `NCHW`**: Tách 3 kênh màu Đỏ – Lục – Lam chia cho `255.0f` đưa vào `FloatBuffer` kích thước `[1, 3, 640, 640]`.
  3. **Giải mã & Chiếu ngược tọa độ**: Đọc mảng kết quả `[1, 14, 8400]` (4 dòng tọa độ tâm-rộng-cao + 10 dòng xác suất lớp), trừ phần viền xám `padX, padY` và chia cho hệ số thu phóng `scale` để trả hộp về đúng vị trí trên ảnh gốc $1280 \times 720$.
* **`renderDetections()`**: Dùng `Graphics2D` bật chế độ khử răng cưa (`KEY_ANTIALIASING`) vẽ khung màu riêng cho từng lớp kèm nhãn phần trăm độ tự tin.

### 3.2. `M35TrafficVisionApp.java`
* Xây dựng cửa sổ phần mềm Desktop bằng **Java Swing**:
  * Nạp song song cả `M0_baseline_best.onnx` (bên trái) và `M3_bonus_aug_best.onnx` (bên phải).
  * Khi người dùng chọn ảnh trong danh sách hoặc kéo thanh trượt `Confidence`, hàm `runComparison()` lập tức chạy cả 2 mô hình, hiển thị thời gian xử lý (`ms` / `FPS`), số vật thể bắt thêm được và cập nhật bảng đối chiếu `JTable` phía dưới.
