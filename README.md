# 🚘 Nghiên cứu Hệ thống Nhận thức Thị giác Giao thông cho Xe Tự Hành
### *Visual Traffic Perception System for Autonomous Driving*

> **Data-Centric AI · Continual Hard-Example Mining · Zero Data Leakage · Experience Replay · Native End-to-End NMS-Free ONNX**

Dự án nghiên cứu và tối ưu hóa mô hình nhận diện phương tiện & người tham gia giao thông **`Ultralytics YOLO26s`** trên bộ dữ liệu thực tế **BDD100K (12.000 ảnh · 10 class)** theo quy trình khép kín **5 bước**:
1. **Bước 1 — Lọc ảnh sạch từ tệp & Phân tách 5 tập Zero-Leakage** (`Train-Base 3.5k` · `Mining Pool 5.5k` · `Val 1k` · `Test-Normal 1k` · `Test-Hard 1k`).
2. **Bước 2 — Huấn luyện Baseline `M0` & Chẩn đoán 3 điểm yếu cốt lõi** (Tụt hiệu năng cảnh đêm/mưa, class hiếm/VRU điểm thấp, vật thể nhỏ `<32×32 px`).
3. **Bước 3 — Tối ưu có đối chứng từ điểm yếu** (`Hardness Score` + lọc nhiễu nhãn chuẩn `CVAT` + `Experience Replay 30%` chống quên bài cũ + tăng cường tổng hợp thời tiết khắc nghiệt cho VRU hiếm).
4. **Bước 4 — Ứng dụng Web Demo tương tác Trước vs. Sau (`Streamlit`)**.
5. **Bước 5 — Mở rộng triển khai thực tế (`ONNX End-to-End NMS-free` & Nhận diện Video `.mp4`)**.

---

## 📊 Kết quả Thực nghiệm Đối chứng (Ablation Benchmark)

Tất cả 6 mô hình đều khóa cố định kiến trúc **`YOLO26s`** (`~9.5M params` sau fuse, `20.8 GFLOPs`, Native End-to-End NMS-free, `STAL + ProgLoss`, bộ tối ưu `MuSGD`, `imgsz=640`) và đánh giá độc lập trên cùng 2 tập kiểm thử đóng băng `Test-Hard (1.000 ảnh, 20.530 vật thể)` và `Test-Normal (1.000 ảnh, 10.372 vật thể)`:

| Mô hình | Chiến lược Dữ liệu Fine-Tune | Test-Hard `mAP@50` | Test-Hard `mAP@50-95` | Test-Hard `Recall` | Test-Hard `Precision` | `Night mAP@50` | `VRU Recall` *(conf=0.25)* | Test-Normal `mAP@50` | Độ lệch `Normal` *(No-Forgetting)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline`** | *Gốc (3.500 Train-Base)* | `43.64%` | `24.05%` | `39.56%` | `66.96%` | `44.39%` | `44.99%` | `49.40%` | `0.00%` |
| **`M_rand`** *(Control 1)* | `1.200 Random` | `43.29%` | `23.87%` | `39.56%` | `67.49%` | `43.11%` | `43.56%` | `49.90%` | `+0.33%` |
| **`M_rand_replay`** *(Control 2)* | `1.200 Random + 350 Replay` | `44.55%` | `24.49%` | `40.60%` | `66.87%` | `44.04%` | `45.91%` | **`51.35%`** | `+1.12%` |
| **`M1_Hard_Only`** | `1.200 Hard-Train` | `44.75%` | `24.45%` | `39.94%` | **`69.46%`** | `45.07%` | `46.43%` | `50.72%` | `+0.89%` |
| **`M2_Hard_Replay`** | `1.200 Hard + 350 Replay` | `44.59%` | `24.16%` | `39.14%` | `69.13%` | `43.61%` | **`47.47%`** | `50.85%` | `+0.86%` |
| **`M3_Bonus_Aug`** ⭐ | `M2 + 240 Synth Mưa/Đêm VRU` | `45.12%` | `24.70%` | `42.53%` | `67.26%` | `46.20%` | `46.14%` | `50.74%` | `+1.16%` |
| **`Champion_current`** 🏆 | `Daily Flywheel (Day 3 · 960px)` | **`53.15%`** | **`29.58%`** | **`47.47%`** | `71.08%` | **`52.34%`** | **`52.80%`** | **`57.72%`** | **`+5.38%`** |

### Biểu đồ Chẩn đoán & Kết quả Tối ưu

![Chẩn đoán 3 điểm yếu của mô hình gốc M0](artifacts_m35/reports/m0_weakness_diagnosis.png)

![So sánh Ablation trên miền khó và miền thường](artifacts_m35/reports/ablation_bar_chart.png)

![Cân bằng Độ dẻo (Plasticity) và Độ bền chống quên (Stability)](artifacts_m35/reports/stability_vs_plasticity.png)

### Minh họa Cứu Ca Khó (`Before M0` vs. `After M2`)
![Các ca khó ban đêm và mưa sương được cứu thành công](artifacts_m35/reports/before_vs_after_rescued_cases.jpg)

---

## 📂 Cấu trúc Thư mục Dự án

```text
autonomous-driving-perception-ai/
├── app_demo.py                     # Ứng dụng Web Demo tương tác 5 bước (Streamlit 1.68+)
├── java_src/m35/                   # Ứng dụng Desktop Java 26 thuần + Microsoft ONNX Runtime (Swing GUI + CLI)
│   ├── Yolo26OnnxDetector.java     # Giải mã đồ thị ONNX tự động nhận diện đa phân giải (640px / 960px)
│   └── M35TrafficVisionApp.java    # Cửa sổ phần mềm đối chiếu trực tiếp M0.onnx vs Champion_current.onnx
├── run_java_demo.bat               # Khởi chạy 1 chạm phần mềm Desktop Java ONNX (tự tải JAR nếu thiếu)
├── run_daily_evolve.bat            # Chạy vòng xoay tiến hóa mô hình hằng ngày (Champion vs. Challenger)
├── run_pipeline_m35.py             # Trình điều phối chạy trọn bộ Pipeline Giai đoạn 1 -> 5
├── run_demo.bat / run_train.bat    # Script khởi chạy nhanh 1 chạm trên Windows
├── BAO_CAO_DE_TAI_5_BUOC.md        # Báo cáo tổng kết chi tiết theo mạch 5 bước
├── plan-v3.md                      # Bản kế hoạch kỹ thuật chuẩn hóa cho Pipeline M35
├── XEM_NOI_DUNG_MODEL_PT.md        # Bản giải mã kiến trúc 24 tầng & metadata của các file .pt
├── src/
│   ├── config.py                   # Cấu hình tập trung (hỗ trợ biến môi trường M35_DATA_DIR tách kho ảnh ngoài)
│   ├── daily_evolve.py             # Động cơ tiến hóa liên tục từng ngày (Rare-Tail, HiRes-960, Active Mining)
│   ├── step1_prepare_bdd100k.py    # Tải song song, lọc ảnh sạch & kiểm toán SHA256 Zero-Leakage
│   ├── step2_train_m0.py           # Huấn luyện Baseline M0 & đo lường BEFORE
│   ├── step3_hard_mining_qc.py     # Chấm Hardness Score, xuất gói CVAT XML & tạo tập Ablation
│   ├── step4_finetune_ablation.py  # Tinh chỉnh có kiểm soát (MuSGD, warmup_bias_lr=0.0, Replay)
│   ├── step5_evaluate_and_report.py# Đánh giá AFTER, kiểm định giả thuyết & vẽ biểu đồ
│   └── step_extra_diagnostics_and_onnx.py # Chẩn đoán điểm yếu M0 & xuất ONNX NMS-free
├── checkpoints/                    # Trọng số chuẩn (.pt) + M0_baseline_best.onnx & Champion_current.onnx
├── artifacts_m35/                  # Bảng CSV, JSON đánh giá, biểu đồ PNG & nhật ký tiến hóa daily_registry
└── data/
    ├── configs/                    # Các tệp cấu hình huấn luyện/đánh giá Ultralytics YAML
    └── splits/                     # Danh sách manifest 5 tập & biên bản zero_leakage_audit.json
```

> 💡 **Kiến trúc Kho Mã Nguồn Không Chứa Ảnh Dữ Liệu (`Zero-Dataset Repo`)**: Tệp ảnh thô BDD100K được lưu trữ tách biệt hoàn toàn bên ngoài dự án. Ứng dụng Web và Desktop Java hoạt động độc lập với ảnh/video bất kỳ tải lên từ máy, hoặc có thể trỏ tới thư mục dữ liệu ngoài thông qua biến môi trường `M35_DATA_DIR`.

---

## 🚀 Hướng dẫn Cài đặt & Khởi chạy Nhanh

### 1. Cài đặt môi trường (khuyên dùng `uv` hoặc `pip`)
```powershell
# Cách 1: Dùng uv (tự động cài Python 3.12 + PyTorch CUDA 12.4)
uv sync

# Cách 2: Dùng venv + pip truyền thống
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

### 2. Mở Phần mềm Desktop Java ONNX Runtime (`M0.onnx` vs `M3.onnx`)
```powershell
.\run_java_demo.bat
```
*(Hoặc chọn cấu hình `0. Chạy App Desktop JAVA ONNX (M0 vs M3)` ngay trên thanh công cụ Run của IntelliJ IDEA).*

### 3. Mở Giao diện Web Demo 5 Bước (`Streamlit`)
```powershell
.\run_demo.bat
# Hoặc:
$env:PYTHONUTF8 = "1"
.\.venv\Scripts\streamlit.exe run app_demo.py
```

### 4. Chạy lại Pipeline Huấn luyện & Đánh giá
```powershell
.\run_train.bat
```
