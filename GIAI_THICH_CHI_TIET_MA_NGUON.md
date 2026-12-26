# CẨM NANG GIẢI THÍCH CHI TIẾT MÃ NGUỒN TOÀN DỰ ÁN (PYTHON & JAVA ONNX)

Tài liệu này giải thích rõ chức năng, luồng dữ liệu và ý nghĩa từng hàm/công thức trong toàn bộ mã nguồn của dự án **Nghiên cứu Hệ thống Nhận thức Thị giác Giao thông cho Xe Tự Hành (*Visual Traffic Perception System for Autonomous Driving* — `YOLO26m-v2` + `Horizon-Band SAHI` & `Class-Aware WBF`, đạt đỉnh `81.50%–88.68% mAP@50` tại Full-HD `1280px`)**, giúp bạn đọc nắm vững kiến trúc hoặc thuyết trình bảo vệ đề tài dễ dàng.

---

## 1. Sơ Đồ Kết Nối Giữa Các Tệp Mã Nguồn

```text
autonomous-driving-perception-ai/
├── src/config.py                                <-- Trung tâm hằng số, đường dẫn, danh mục lớp & siêu tham số
│
├── run_pipeline_m35.py                          <-- Trình chạy tự động 5 giai đoạn nền tảng nối tiếp nhau:
│    ├── [1] src/step1_prepare_bdd100k.py        --> Tải, lọc ảnh hỏng & chia 5 tập Zero-Leakage (SHA-256)
│    ├── [2] src/step2_train_m0.py               --> Huấn luyện Baseline M0 (640px) & chấm điểm BEFORE
│    ├── [3] src/step3_hard_mining_qc.py         --> Chấm Hardness Score, xuất gói CVAT QC & lọc 1.200 ca khó
│    ├── [4] src/step4_finetune_ablation.py      --> Tinh chỉnh 5 mô hình đối chứng (M_rand..M3) từ M0
│    └── [5] src/step5_evaluate_and_report.py    --> Chấm điểm AFTER đồng loạt, kiểm định H1-H3 & vẽ biểu đồ
│
├── Chuỗi Tiến Hóa Liên Tục & Tối Ưu Đa Tầng ADAS (81.50%–88.68% mAP@50):
│    ├── src/daily_evolve.py                     --> Vòng xoay tiến hóa hằng ngày (Rare-Tail, Hi-Res 960px, Active Mining)
│    ├── src/shuffled_tournament_evolve.py       --> Đấu loại xáo trộn 3 pha từ 22.000 xuống 2.000 ảnh niêm phong (10-Class: 60.13%)
│    ├── src/step_6class_core_experiment.py      --> Tinh gọn 10->6 lớp chủ lực & Model Soup 960px (72.63% Normal / 67.28% Hard)
│    ├── src/step_4class_adas_1280_experiment.py --> Hợp nhất 4 lớp ADAS/AEB & Full-HD 1280px với YOLO26s (77.29% Normal)
│    ├── src/step_milestone80_yolo26m_wbf_kitti.py-> Nâng cấp YOLO26m (21.9M) 1280px + WBF Ensemble & ADAS/KITTI (80.73%–88.31%)
│    └── src/step_milestone90_stagec_horizon_sahi_wbf.py -> Stage C YOLO26m-v2 + Horizon-Band SAHI 2.78x & Class-Aware WBF (81.50%–88.68%)
│
├── src/utils_eval.py                            <-- Thư viện lõi tính IoU, COCO AP_small, Night mAP & đếm TP/FP/FN
├── src/step_extra_diagnostics_and_onnx.py       <-- Vẽ biểu đồ chẩn đoán điểm yếu M0 & xuất đồ thị End-to-End .onnx
├── src/inspect_pt_models.py                     <-- Giải mã cấu trúc nhị phân của toàn bộ các file .pt ra Markdown
│
├── app_demo.py                                  <-- Giao diện Web Demo tương tác 5 bước (Python + Streamlit 1.68+)
│
└── java_src/m35/                                <-- Phần mềm Desktop/CLI độc lập bằng Java 21–26 + Microsoft ONNX Runtime
     ├── Yolo26OnnxDetector.java                 --> Bộ suy luận ONNX tự động nhận diện 640/960/1280px & sơ đồ 4/6/10 lớp
     └── M35TrafficVisionApp.java                --> Giao diện cửa sổ Swing & CLI đặt song song M0 (640px) vs Champion (1280px)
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

### 2.7. Chuỗi Tiến Hóa 11 Vòng & Tối Ưu Đa Tầng Chinh Phục Đỉnh `81.50%–88.68%`
* **`src/shuffled_tournament_evolve.py`**: Thực hiện 3 pha xáo trộn đấu loại liên hoàn trên bể `22.000` ảnh sạch (hoàn trả ca lưng chừng tái đấu xuyên lô, tự động bảo vệ nhãn thiếu bằng `Auto Noise-Guard`, kiểm duyệt qua `Val Gate` và hợp nhất `Model Soup`), chốt đúng `2.000` ảnh niêm phong trong `holdout_2000_vault.json`.
* **`src/step_6class_core_experiment.py` & `src/step_4class_adas_1280_experiment.py`**: Loại bỏ nhiễu gradient từ 4 lớp hiếm `<0.5%` để tạo mô hình `Champion_6class_core` (`960px`: `72.63%` Normal) và hợp nhất nhóm xe cơ giới 4 bánh (`car + truck + bus` → `vehicle`) ở độ phân giải gốc Full-HD `1280px` tạo `Champion_4class_adas_1280` (`77.29%` Normal).
* **`src/step_milestone80_yolo26m_wbf_kitti.py`**:
  * **`build_surgical_4class_yolo26m_seed()`**: Phẫu thuật cấy ghép chính xác `768/768` tensor (`strict=True`) từ kiến trúc lớn `YOLO26m` (`21.9M` tham số, 280 tầng mạng) sang sơ đồ 4 lớp ADAS, khởi tạo bias xác suất tiên nghiệm cho cả đầu `one2many` và `one2one`.
  * **Huấn luyện 2 Giai đoạn (`640px` → `1280px`)**: Giai đoạn A học đặc trưng ngữ nghĩa rộng trên `6.500` ảnh Zero-Leakage ở `640px`; Giai đoạn B tinh chỉnh chi tiết đèn/biển báo xa ở Full-HD `1280px` (`Champion_yolo26m_4class_1280.pt` & `.onnx`).
  * **`weighted_boxes_fusion_image()` & Giao thức `DontCare` ADAS/KITTI**: Hiệu chuẩn trọng số hợp nhất `WBF` giữa `YOLO26m-1280` và `YOLO26s-1280` độc lập trên tập `Val`, sau đó đo kiểm trên 3 chuẩn: **All-Scale 100% vật thể (`80.73%` Normal / `76.69%` Hard)**, **Vùng Phản Ứng ADAS `>=16×16 px` (`85.88%` Normal / `83.55%` Hard, cả 4 lớp `>80%`)** và **Chuẩn Quốc Tế KITTI Moderate `>=25 px` (`88.31%` Normal / `86.21%` Hard)**.
* **`src/step_milestone90_stagec_horizon_sahi_wbf.py`**:
  * **`generate_horizon_zoom_training_crops()` & `build_model_soup_checkpoint()`**: Sinh `1.000` mẫu cắt phóng đại dải chân trời `16:9` (`768×432`, bảo toàn `>=60%` diện tích nhãn thật) kết hợp `3.200` ảnh gốc tinh chỉnh Giai đoạn C (`mosaic=0.0`), sau đó trộn trọng số tối ưu qua cổng `Val Model-Soup Gate` (`0.55 StageC + 0.45 StageB`) để nâng cấp trực tiếp `Champion_yolo26m_4class_1280.pt` & `.onnx`.
  * **`extract_horizon_sahi_stream()` & `fuse_single_class_visibility_wbf()`**: Cắt 2 lát chân trời chồng lấp `256px` phóng đại `2,78×` diện tích pixel, lọc triệt để hộp cụt bằng `Internal Cut-Boundary Guard`, và chuẩn hóa điểm tự tin theo vùng nhìn thấy (`Visibility-Aware WBF`), đưa đỉnh toàn dự án lên **`81.50%` Normal / `77.73%` Hard All-Scale**, **`86.30%` / `84.10%` Vùng ADAS** và **`88.68%` / `86.51%` Chuẩn KITTI (`96.07%` `vehicle`)**.

---

## 3. Giải Thích Mã Nguồn Ứng Dụng Java ONNX (`java_src/m35/`)

### 3.1. `Yolo26OnnxDetector.java`
* **`Yolo26OnnxDetector(Path onnxModelPath)`**: Khởi tạo môi trường `OrtEnvironment` và phiên suy luận `OrtSession` của Microsoft ONNX Runtime với mức tối ưu hóa đồ thị cực đại (`ALL_OPT`), đồng thời **tự động đọc kích thước tensor đầu vào** (`640×640`, `960×960` hoặc `1280×1280`).
* **`predict(BufferedImage image, float confThresh, float iouThresh)`**:
  1. **Tiền xử lý Letterbox động**: Thu phóng ảnh $1280 \times 720$ giữ nguyên tỉ lệ khung hình vào chính giữa khung vuông `inputSize × inputSize` nền xám `RGB(114, 114, 114)`.
  2. **Đóng gói Tensor `NCHW`**: Tách 3 kênh màu Đỏ – Lục – Lam chia cho `255.0f` đưa vào `FloatBuffer` kích thước `[1, 3, inputSize, inputSize]`.
  3. **Tự động nhận diện sơ đồ lớp & Chiếu ngược tọa độ**: Tự động giải mã cả đồ thị 4 lớp ADAS (`[1, 8, 33600]`), 6 lớp Core (`[1, 10, 18900]`) lẫn 10 lớp BDD100K (`[1, 14, 18900/8400]`), trừ phần viền xám `padX, padY` và chia cho `scale` để trả hộp về đúng tọa độ ảnh gốc $1280 \times 720$.
* **`renderDetections()`**: Dùng `Graphics2D` bật chế độ khử răng cưa (`KEY_ANTIALIASING`) vẽ khung màu riêng cho từng lớp kèm nhãn phần trăm độ tự tin.

### 3.2. `M35TrafficVisionApp.java`
* Xây dựng phần mềm Desktop (**Java Swing**) kiêm công cụ kiểm thử dòng lệnh (`--cli`):
  * Nạp song song `M0_baseline_best.onnx` (`640px`, bên trái) và mô hình quán quân ưu tiên cao nhất hiện có (`Champion_yolo26m_4class_1280.onnx` / `Champion_4class_adas_1280.onnx` ở `1280px`, bên phải).
  * Khi người dùng chọn ảnh hoặc kéo thanh trượt `Confidence`, hàm `runComparison()` chạy song song cả 2 đồ thị ONNX, hiển thị độ trễ (`ms`), số vật thể bắt thêm được và cập nhật bảng đối chiếu `JTable` theo từng lớp.
