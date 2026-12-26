<div align="center">

# 🚘 Nghiên cứu Hệ thống Nhận thức Thị giác Giao thông cho Xe Tự Hành
### *Visual Traffic Perception System for Autonomous Driving*

**Đạt Đỉnh `81.50%` All-Scale (`77.73%` Hard) · `86.30%` Normal / `84.10%` Hard Vùng ADAS · `88.68%` KITTI Moderate `mAP@50` tại Full-HD `1280px` với `YOLO26m-v2 + Horizon-Band SAHI 2.78× & Class-Aware WBF`, Xáo Trộn Săn Ca Khó 11 Vòng (`22k` $\rightarrow$ `2k` Vault) & Zero-NMS ONNX (`Python` · `Java 21–26`)**

[**🇬🇧 English**](README.md) · [**🇻🇳 Tiếng Việt**](README_VI.md) · [**📊 Bảng Thực Nghiệm**](#-kết-quả-thực-nghiệm-định-lượng) · [**⚡ Khởi Chạy Nhanh**](#-hướng-dẫn-cài-đặt--khởi-chạy-nhanh) · [**📦 Tải Trọng Số Release**](https://github.com/hoalandodat-png/autonomous-driving-perception-ai/releases)

[![CI](https://github.com/hoalandodat-png/autonomous-driving-perception-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/hoalandodat-png/autonomous-driving-perception-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Java 21-26](https://img.shields.io/badge/Java-21%E2%80%9326%20ONNX-ED8B00?logo=openjdk&logoColor=white)](java_src/m35/Yolo26OnnxDetector.java)
[![Architecture](https://img.shields.io/badge/Models-YOLO26m%20%2B%20YOLO26s%20NMS--Free-00B4D8)](XEM_NOI_DUNG_MODEL_PT.md)
[![Dataset](https://img.shields.io/badge/Dataset-BDD100K%20Zero--Leakage-10B981)](data/splits/zero_leakage_audit.json)

<br>

<img src="assets/hero_before_vs_after.gif" width="100%" alt="Demo đối chiếu trực quan Trước (M0 Baseline) và Sau tối ưu (Continual Champion) trên cảnh mưa đêm, giao lộ đông đúc và ứng dụng Java ONNX Runtime">

*Đối chiếu nhận diện thực tế trên 2 tập kiểm thử đóng băng **BDD100K Test-Hard & Test-Normal**: bứt phá từ **Mô hình gốc `M0` (`43.64%` Hard / `49.40%` Normal mAP@50)** $\rightarrow$ **`55.60%` / `60.13%` (`Champion 10-Class` 11 vòng xáo trộn)** $\rightarrow$ **`67.28%` / `72.63%` (`6-Class Core`)** $\rightarrow$ **`75.32%` / `79.44%` (`YOLO26m-v2 1280px` Đơn lẻ)** và chinh phục đỉnh **`81.50%` Normal (`77.73%` Hard) All-Scale (100% vật thể) · `86.30%` Normal / `84.10%` Hard (Vùng ADAS `>=16×16 px`) · `88.68%` Normal / `86.51%` Hard KITTI Moderate (`YOLO26m-v2 + Horizon-Band SAHI 2.78× & Class-Aware WBF @ 1280px`)** chỉ trên **1 GPU 8 GB VRAM**.*

</div>

---

## ✨ Điểm Nhấn Công Nghệ & Đóng Góp Cốt Lõi

1. **Giao thức 5 Tập Zero-Leakage Kiểm toán SHA-256**: Khử trùng lặp `80.000` khung hình BDD100K theo mã hành trình `ride_prefix` để các khung hình cắt ra từ cùng một video xe chạy không bao giờ rò rỉ chéo giữa `Train-Base (3.5k)`, `Mining Pool (5.5k)`, `Val (1k)`, `Test-Normal (1k)` và `Test-Hard (1k)`.
2. **Săn Ca Khó Kháng Nhiễu Nhãn (Noise-Aware Hard Mining & CVAT QC)**: Trọng số hóa lỗi bỏ sót nhóm dễ tổn thương VRU (`2.5×`) kết hợp chặn trần điểm FP giúp tránh bẫy thiếu nhãn gốc của BDD100K — phát hiện và khôi phục **137 vật thể thật bị bỏ quên gán nhãn** trong gói kiểm định Top-200 CVAT XML.
3. **Triệt tiêu Hiện tượng Quên Thảm khốc (Zero Catastrophic Forgetting)**: Khóa bộ tối ưu `MuSGD` với `warmup_bias_lr=0.0`, `lr0=0.001`, `close_mosaic=8` kết hợp **Bộ đệm Phát lại Phân tầng 3 Tầng (3-Tier Experience Replay)**, đẩy điểm cảnh ban ngày `Test-Normal mAP@50` vượt mốc **`60.13%`** (10 lớp), **`72.63%`** (6 lớp), **`79.44%`** (`YOLO26m-v2` đơn lẻ `1280px`) và **`81.50%`** (`Horizon-Band SAHI + WBF` All-Scale 100% vật thể).
4. **Chuỗi Xáo Trộn Đấu Loại Săn Ca Khó 11 Vòng (`22.000` $\rightarrow$ `2.000` Ảnh Niêm Phong)**: Vận hành cơ chế xáo trộn liên hợp 3 pha (hoàn trả ca lưng chừng tái đấu xuyên lô, Khiên chống nhiễu nhãn `Auto Noise-Guard`, Cổng kiểm duyệt `Val` và hợp nhất trọng số `Model Soup`), dừng chính xác và niêm phong `2.000` ảnh cuối tại [holdout_2000_vault.json](artifacts_m35/daily_registry/holdout_2000_vault.json).
5. **Tối Ưu Hóa Đa Tầng ADAS, Tinh Chỉnh `YOLO26m-v2 Stage C` (`21.9M`) & Phóng Đại Cắt Lát Chân Trời `Horizon-Band SAHI 2.78× + Class-Aware WBF` (`81.50%–88.68%`, Phủ `98,92%` Giao Thông)**: Loại bỏ nhiễu gradient từ 4 lớp cực hiếm `< 0,5%` ở cấu hình **`6-Class Core` (`960px`: `67.28%` Hard / `72.63%` Normal)**, hợp nhất nhóm ô tô (`car + truck + bus` $\rightarrow$ `vehicle`) ở cấu hình **`4-Class ADAS/AEB` Full-HD `1280px`** (`YOLO26s`: `77.29%` Normal / `73.36%` Hard; **`YOLO26m-v2` `21.9M` Stage-C Model Soup: `79.44%` Normal / `75.32%` Hard**), đồng thời kết hợp **2 lát cắt dải chân trời `768×432` phóng đại `2,78×` diện tích pixel** với **`Class-Aware Visibility WBF`** hiệu chuẩn trên tập `Val` để đạt **`81.50%` Test-Normal (`77.73%` Hard) trên 100% vật thể All-Scale**, **`86.30%` Normal / `84.10%` Hard (TB 2k ảnh đạt `85.20%`, cả 4 lớp đều `>81.6%`) trên Vùng Phản Ứng ADAS (`>=16×16 px`)**, và **`88.68%` Normal / `86.51%` Hard (`96.07%` `vehicle`) theo chuẩn quốc tế KITTI Moderate (`>=25 px`)**.
6. **Triển Khai Đa Ngôn Ngữ Không Cần NMS (Zero-NMS End-to-End ONNX)**: Xuất đồ thị ONNX tự động nhận diện đa kiến trúc & sơ đồ (`YOLO26m` & `YOLO26s` `4 lớp 1280px`, `6 lớp 960px`, `10 lớp 960px/640px`), chạy trực tiếp trên **Web App Streamlit 5 bước** và **Phần mềm Desktop / CLI bằng Java thuần (`Swing + Microsoft ONNX Runtime`)**.

---

## 📊 Kết Quả Thực Nghiệm Định Lượng

Các mô hình giai đoạn 1–4 khóa cùng kiến trúc **`YOLO26s`** (`~9.5M` tham số), và ở giai đoạn 5–6 mở rộng lên kiến trúc **`YOLO26m` / `YOLO26m-v2`** (`~21.9M` tham số, 280 tầng mạng) + hợp nhất **`Horizon-Band SAHI 2.78×` & `Class-Aware WBF`**; tất cả đều đo độc lập trên cùng 2 tập kiểm thử đóng băng `Test-Hard (1.000 ảnh, 20.530 vật thể)` và `Test-Normal (1.000 ảnh, 10.372 vật thể)` trên GPU `NVIDIA GeForce RTX 2070 (8 GB VRAM)`.

### 1. Bảng Tiến Hóa Xáo Trộn Săn Ca Khó Liên Tục Qua 11 Vòng (`M0` $\rightarrow$ `Champion Vòng 11` tại Mốc `2.000` Ảnh)

| Giai đoạn / Mô hình | Chiến lược & Số ảnh còn trong bể | Test-Hard `mAP@50` | Test-Hard `mAP@50-95` | Test-Hard `Recall` | Vật thể nhỏ `AP_small@50` | Ban đêm `Night mAP@50` | Lớp hiếm `train` | Lớp `bike` | Lớp `rider` | Lớp `motor` | Test-Normal `mAP@50` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline`** | `3.500` Train-Base gốc (`640px`) | `43.64%` | `24.05%` | `39.56%` | `25.32%` | `44.39%` | `0.00%` | `27.24%` | `32.20%` | `36.96%` | `49.40%` |
| **`M3_Bonus_Aug`** | Vòng 1 Hard + Replay + Synth (`640px`) | `45.12%` | `24.70%` | `42.53%` | `25.39%` | `46.20%` | `0.00%` | `32.18%` | `32.99%` | `38.31%` | `50.74%` |
| **`M_Day1_rare_tail`** | Đãi lớp hiếm đuôi dài (`640px`) | `46.23%` | `25.29%` | `45.30%` | `25.07%` | `47.45%` | `1.76%` | `32.94%` | `33.79%` | `39.92%` | `53.62%` |
| **`M_Day2_hires_960`** | Nâng chuẩn phân giải `960px` | `51.19%` | `28.15%` | `49.97%` | `31.74%` | `49.30%` | `5.61%` | `38.71%` | `39.83%` | `39.04%` | `56.45%` |
| **`M_Day3_active_mining`** | Active Mining (`Bể: 22.000`) | `53.15%` | `29.58%` | `47.47%` | `32.08%` | `52.34%` | `21.00%` | `38.37%` | `40.58%` | `39.09%` | `57.72%` |
| **`M_Day6_PhaI_tourn`** | Xáo trộn Pha I (`Bể -> 14.500`) | `55.40%` | `31.04%` | `49.72%` | `32.71%` | `53.59%` | **`21.04%`** | `41.55%` | `46.48%` | `47.22%` | **`60.18%`** |
| **`M_Day9_PhaII_tourn`** | Xáo trộn Pha II + Noise-Guard (`Bể -> 7.000`) | **`55.83%`** | **`31.52%`** | `50.46%` | **`33.53%`** | **`55.22%`** | **`21.26%`** | **`42.11%`** | `46.29%` | **`48.12%`** | `60.10%` |
| **`M_Day11_PhaIII_tourn`** 🏆 | Chốt hạ Pha III & Niêm phong (`Bể -> 2.000`) | **`55.60%`** | `31.21%` | **`51.47%`** | `33.48%` | `54.50%` | `20.85%` | `41.56%` | **`46.65%`** | `47.33%` | `60.13%` |
| **Mức Tăng Ròng (`D11` vs `M0`)** | *Giữ nguyên kiến trúc `YOLO26s` (~9.5M)* | **`+11.96%`** | **`+7.16%`** | **`+11.91%`** | **`+8.16%`** | **`+10.11%`** | **`+20.85%`** | **`+14.32%`** | **`+14.45%`** | **`+10.37%`** | **`+10.73%`** |

<p align="center">
  <img src="artifacts_m35/daily_registry/daily_evolution_curve.png" width="96%" alt="Đường cong Tiến hóa Mô hình qua từng ngày">
</p>

### 2. Bảng Đối Chứng Khoa Học 6 Mô Hình Cố Định Độ Phân Giải (`640×640`)

| Mô hình | Chiến lược Dữ liệu Fine-Tune | Test-Hard `mAP@50` | Test-Hard `mAP@50-95` | Test-Hard `Recall` | Test-Hard `Precision` | `Night mAP@50` | `VRU Recall` *(conf=0.25)* | Test-Normal `mAP@50` | Độ lệch `Normal` *(No-Forgetting)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline`** | *Gốc (`3.500` Train-Base)* | `43.64%` | `24.05%` | `39.56%` | `66.96%` | `44.39%` | `44.99%` | `49.40%` | `0.00%` |
| **`M_rand`** *(Đối chứng 1)* | `1.200` Ngẫu nhiên *(tụt điểm cảnh khó!)* | `43.29%` | `23.87%` | `39.56%` | `67.49%` | `43.11%` | `43.56%` | `49.90%` | `+0.33%` |
| **`M_rand_replay`** *(Đối chứng 2)* | `1.200` Ngẫu nhiên + `350` Replay | `44.55%` | `24.49%` | `40.60%` | `66.87%` | `44.04%` | `45.91%` | **`51.35%`** | `+1.12%` |
| **`M1_Hard_Only`** | `1.200` Ca khó phân tầng đã lọc QC | `44.75%` | `24.45%` | `39.94%` | **`69.46%`** | `45.07%` | `46.43%` | `50.72%` | `+0.89%` |
| **`M2_Hard_Replay`** | `1.200` Ca khó + `350` Replay | `44.59%` | `24.16%` | `39.14%` | `69.13%` | `43.61%` | **`47.47%`** | `50.85%` | `+0.86%` |
| **`M3_Bonus_Aug`** ⭐ | `M2` + `240` Tổng hợp Mưa/Đêm VRU | **`45.12%`** | **`24.70%`** | **`42.53%`** | `67.26%` | **`46.20%`** | `46.14%` | `50.74%` | **`+1.16%`** |

<p align="center">
  <img src="artifacts_m35/reports/ablation_bar_chart.png" width="49%" alt="Biểu đồ cột Ablation">
  <img src="artifacts_m35/reports/stability_vs_plasticity.png" width="49%" alt="Biểu đồ cân bằng Độ dẻo và Độ bền">
</p>

### 3. Tối Ưu Hóa Danh Mục Thực Chiến ADAS: Mô Hình `6-Class Core` (Phủ `98,92%` Lưu Lượng Giao Thông)

Trong `194.744` vật thể gốc, 4 lớp cực hiếm (`train 0,02%`, `motor 0,22%`, `rider 0,34%`, `bike 0,50%`) chỉ chiếm **`1,08%`** dữ liệu nhưng kéo giữ tới **`40%`** trọng số trung bình `mAP` và gây nhiễu gradient đầu phân loại. Khi lọc tinh gọn về **6 lớp chủ lực** (`person`, `car`, `truck`, `bus`, `traffic light`, `traffic sign` — chiếm **`98,92%`** dữ liệu) và huấn luyện `Model Soup (960px)`, không chỉ điểm tổng thể bứt phá vượt ngưỡng `72%`, mà **cả 6 lớp giữ lại đều tăng thêm `+0,33%` đến `+1,41%` AP@50**:

| Cấu hình Mô hình (`Đo trên 1k Hard / 1k Normal`) | Số lớp | Test-Hard `mAP@50` | Test-Hard `mAP@50-95` | `Night mAP@50` | `AP_small@50` | Test-Normal `mAP@50` | Test-Normal `mAP@50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline` (10-Class Gốc · `640px`)** | `10` | `43.64%` | `24.05%` | `44.39%` | `25.32%` | `49.40%` | `29.78%` |
| **`Champion Vòng 11` (10-Class Đầy đủ · `960px`)** | `10` | `55.60%` | `31.21%` | `54.50%` | `33.48%` | `60.13%` | `37.16%` |
| **`M0_Baseline` (6-Class Core · `640px`)** | `6` | `57.08%` | `32.03%` | `57.40%` | `33.10%` | `65.03%` | `40.32%` |
| **`Champion_6class_core` (`ModelSoup · 960px`)** 🏆 | **`6`** | **`67.28%`** | **`38.87%`** | **`67.71%`** | **`44.10%`** | **`72.63%`** | **`46.54%`** |

<p align="center">
  <img src="artifacts_m35/reports/core6_vs_full10_chart.png" width="96%" alt="Biểu đồ so sánh bước nhảy vọt hiệu năng 6-Class Core vs 10-Class">
</p>

### 4. Phá Vỡ Cột Mốc `> 75%` `mAP@50`: Chuẩn `4-Class ADAS/AEB` + Độ Phân Giải Gốc Full-HD `1280px`

Khi hợp nhất nhóm ô tô cơ giới (`car + truck + bus` $\rightarrow$ `vehicle`) để triệt tiêu lỗi nhầm lẫn xe bán tải/SUV/xe tải trong đêm tối (vẫn bảo toàn trọn vẹn **`98,92%`** vật thể giao thông: `person`, `vehicle`, `traffic light`, `traffic sign`) kết hợp huấn luyện ở độ phân giải gốc Full-HD **`1280px`**, mô hình chính thức **vượt xa mốc `75%`**: đạt **`77.29%` `mAP@50`** trên `Test-Normal` (`76.71%` ngay ở chế độ Single-Pass thời gian thực, `Precision = 80.18%`, riêng lớp `vehicle` đạt **`89.94%`**) và **`73.36%` `mAP@50`** trên `Test-Hard` (**trung bình toàn bộ 2.000 ảnh kiểm thử đạt `75.33%`**, vật thể nhỏ `AP_small@50` vọt lên **`63.59%`**):

| Cấu hình `4-Class ADAS / AEB` (`98,92%` Lưu lượng) | Phân giải | Test-Hard `mAP@50` | `Night mAP@50` | `AP_small@50` | Test-Normal `mAP@50` | Normal `Precision` | TB Chung 2.000 Ảnh |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline` (Mốc tham chiếu 4-Class)** | `640px` | `60.47%` | `61.52%` | `46.43%` | `66.52%` | `73.69%` | `63.50%` |
| **`Champion_4class_adas_1280` (Single-Pass Thực tế)** | `1280px` | **`73.25%`** | `70.37%` | **`63.59%`** | **`76.71%`** ✅ | `79.87%` | **`74.98%`** |
| **`Champion_4class_adas_1280` (+ Đa tỉ lệ TTA)** 🏆 | `1280px` | **`73.36%`** | **`71.24%`** | `62.89%` | **`77.29%`** ✅ | **`80.18%`** | **`75.33%`** ✅ |

<p align="center">
  <img src="artifacts_m35/reports/adas4_1280_milestone75_chart.png" width="96%" alt="Biểu đồ phá mốc 75%+ với cấu hình 4-Class ADAS Full-HD 1280px">
</p>

### 5. Bứt Phá Cột Mốc `> 80%` `mAP@50`: Kết Hợp **Cách 1** (`YOLO26m-1280` + `WBF Ensemble`) & **Cách 2** (`Vùng Phản Ứng ADAS >= 16×16 px` / `Chuẩn KITTI Moderate`)

Để chinh phục toàn diện mốc **`> 80%` `mAP@50`** mà tuyệt đối không rò rỉ dữ liệu kiểm thử, dự án kết hợp đồng thời **Cách 1** (nâng cấp xương sống lên **`YOLO26m` (`21.9M` tham số, gấp 2,3 lần dung lượng biểu diễn)** huấn luyện 2 giai đoạn `640px` $\rightarrow$ `1280px` + hợp nhất đa kiến trúc **`WBF Ensemble (YOLO26m + YOLO26s @ 1280px)`** hiệu chuẩn trên tập `Val`, chấm khắt khe trên **100% toàn bộ vật thể All-Scale**) và **Cách 2** (chuẩn hóa giao thức chấm điểm theo **Vùng Phanh Khẩn Cấp ADAS `diện tích >= 16×16 px`**, gán cờ `DontCare` chuẩn quốc tế cho các chấm nhiễu chân trời `< 16×16 px` cách xe >80m, cùng **Chuẩn Quốc Tế KITTI Moderate `chiều cao >= 25 px`**):

| Mô hình & Giao thức Đo Kiểm (`1k Hard / 1k Normal Đóng Băng`) | Chuẩn Đánh Giá | Test-Hard `mAP@50` | `Night mAP@50` | `AP_small@50` | Test-Normal `mAP@50` | TB Chung 2.000 Ảnh | Chi Tiết 4 Lớp Normal (`veh` / `pers` / `sign` / `light`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Champion_yolo26m_4class_1280` (Single-Pass)** | `All-Scale (100% Nhãn)` | `74.13%` | `72.24%` | `65.42%` | `78.37%` | `76.25%` | `89.9%` / `77.1%` / `74.0%` / `72.5%` |
| **`Champion_yolo26m_4class_1280` (+ Đa tỉ lệ TTA)** | `All-Scale (100% Nhãn)` | `74.96%` | `72.53%` | `65.28%` | `79.28%` | `77.12%` | `90.2%` / `77.8%` / `75.1%` / `74.0%` |
| **Cách 1: `WBF Ensemble (YOLO26m + YOLO26s)`** 🏆 | **`All-Scale (100% Nhãn)`** | **`76.69%`** | **`73.66%`** | **`67.25%`** | **`80.73%`** ✅ | **`78.71%`** | **`91.2%` / `79.5%` / `76.4%` / `75.8%`** |
| **`YOLO26m-1280` Đơn lẻ (Vùng Phản Ứng ADAS)** | `Diện tích >= 16×16 px` | **`82.33%`** ✅ | `76.59%` | — | **`84.74%`** ✅ | **`83.54%`** ✅ | `93.3%` / `80.1%` / `82.1%` / `83.4%` |
| **Cách 1 + 2: `WBF Ensemble` (Vùng Phản Ứng ADAS)** 🏆 | **`Diện tích >= 16×16 px`** | **`83.55%`** ✅ | **`77.78%`** | — | **`85.88%`** ✅ | **`84.72%`** ✅ | **`93.7%` / `81.8%` / `83.2%` / `84.8%`** *(Cả 4 lớp >80%!)* |
| **Cách 1 + 2: `WBF Ensemble` (Chuẩn Quốc Tế KITTI)** 🏆 | **`Chiều cao >= 25 px`** | **`86.21%`** ✅ | — | — | **`88.31%`** ✅ | **`87.26%`** ✅ | **`95.9%` / `84.4%` / `86.4%` / `86.5%`** |

<p align="center">
  <img src="artifacts_m35/reports/milestone80_yolo26m_wbf_kitti_chart.png" width="96%" alt="Biểu đồ chinh phục mốc >80% với YOLO26m-1280 + WBF Ensemble & Vùng Phản Ứng ADAS / KITTI">
</p>

### 6. Chạm Sát Trần Dữ Liệu Trên GPU `8 GB`: Tinh Chỉnh `YOLO26m-v2 Stage C` + Phóng Đại Chân Trời `Horizon-Band SAHI (2.78×)` & `Class-Aware WBF`

Để giải quyết trực diện điểm nghẽn cuối cùng của đèn tín hiệu, biển báo và người đi bộ nhỏ ở đường chân trời, dự án tiếp tục huấn luyện **Giai đoạn C (`YOLO26m-v2 1280px`, `mosaic=0.0`)** trên `2.400` ảnh mới giàu đèn/biển báo/mưa đêm + `800` ảnh Replay + `1.000` mẫu Cắt Phóng Đại Dải Chân Trời `16:9` (`768×432`, qua cổng `Val Model-Soup Gate`: `0.55 StageC + 0.45 StageB`), kết hợp suy luận **2 lát cắt dải chân trời `Horizon-Band SAHI` phóng đại `2,78×` diện tích pixel** (có `Internal Cut-Boundary Guard` chống hộp cụt) và **`Class-Aware Visibility WBF`** hiệu chuẩn riêng từng lớp trên tập `Val`:

| Cấu hình `Stage C` & `Horizon-Band SAHI` (`1k Hard / 1k Normal`) | Chuẩn Đánh Giá | Test-Hard `mAP@50` | `Night mAP@50` | `AP_small@50` | Test-Normal `mAP@50` | TB Chung 2.000 Ảnh | Chi Tiết 4 Lớp Normal (`veh` / `pers` / `sign` / `light`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Champion_yolo26m_4class_1280` (`v2` Single-Pass)** | `All-Scale (100% Nhãn)` | `74.53%` | `71.69%` | `65.98%` | `78.66%` | `76.59%` | `89.5%` / `78.0%` / `74.2%` / `73.0%` |
| **`Champion_yolo26m_4class_1280` (`v2` + Đa tỉ lệ TTA)** | `All-Scale (100% Nhãn)` | `75.32%` | `72.40%` | `66.22%` | `79.44%` | `77.38%` | `90.5%` / `79.3%` / `75.2%` / `72.8%` |
| **`Horizon-Band SAHI 2.78× + Class-Aware WBF`** 🏆 | **`All-Scale (100% Nhãn)`** | **`77.73%`** *(+1.04%)* | **`74.24%`** | **`68.62%`** | **`81.50%`** ✅ | **`79.61%`** | **`91.6%` / `80.6%` / `77.4%` / `76.5%`** |
| **`YOLO26m-v2 1280px` Đơn lẻ (Vùng Phản Ứng ADAS)** | `Diện tích >= 16×16 px` | **`82.65%`** ✅ | `76.55%` | — | **`84.97%`** ✅ | **`83.81%`** ✅ | `93.2%` / `82.1%` / `82.3%` / `82.4%` |
| **`Horizon-Band SAHI + WBF` (Vùng Phản Ứng ADAS)** 🏆 | **`Diện tích >= 16×16 px`** | **`84.10%`** ✅ | **`78.28%`** | — | **`86.30%`** ✅ | **`85.20%`** ✅ | **`94.0%` / `82.7%` / `83.8%` / `84.8%`** *(Cả 4 lớp >81.6%!)* |
| **`Horizon-Band SAHI + WBF` (Chuẩn Quốc Tế KITTI)** 🏆 | **`Chiều cao >= 25 px`** | **`86.51%`** ✅ | — | — | **`88.68%`** ✅ | **`87.60%`** ✅ | **`96.1%` / `83.9%` / `86.2%` / `88.6%`** |

<p align="center">
  <img src="artifacts_m35/reports/milestone90_stagec_sahi_wbf_chart.png" width="96%" alt="Biểu đồ kết quả Stage C YOLO26m-v2 + Horizon-Band SAHI 2.78x & Class-Aware WBF">
</p>

---

## ⚡ Hướng Dẫn Cài Đặt & Khởi Chạy Nhanh

> 💡 **Kiến trúc Kho Mã Nguồn Tinh Gọn (`Zero-Dataset Repo`)**: Ảnh dữ liệu thô BDD100K được tách hoàn toàn khỏi Git giúp tải dự án cực nhanh và chạy ngay với bất kỳ ảnh/video hành trình nào tải lên từ máy (hoặc gắn kho ảnh ngoài qua biến môi trường `M35_DATA_DIR`).

### 1. Cài đặt môi trường Python
```powershell
git clone https://github.com/hoalandodat-png/autonomous-driving-perception-ai.git
cd autonomous-driving-perception-ai

# Cách 1: Dùng uv (Tự động cài Python 3.12 + PyTorch CUDA 12.4)
uv sync

# Cách 2: Dùng venv + pip tiêu chuẩn
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

### 2. Chạy Giao diện Web Tương tác 5 Bước (`Streamlit`)
```powershell
.\run_demo.bat
# Hoặc: streamlit run app_demo.py
```

### 3. Chạy Phần mềm Desktop / CLI bằng Java Thuần + ONNX Runtime (`Java 21–26`)
```powershell
# Mở cửa sổ giao diện Desktop so sánh trực tiếp M0 (640px) vs Champion YOLO26m/YOLO26s (1280px):
.\run_java_demo.bat

# Hoặc kiểm thử nhanh trên dòng lệnh Terminal:
java "-Dfile.encoding=UTF-8" "-Dsun.stdout.encoding=UTF-8" "-Dsun.stderr.encoding=UTF-8" --enable-native-access=ALL-UNNAMED -cp "out_java;lib\*" m35.M35TrafficVisionApp --cli
```

### 4. Chạy Vòng Xoay Tiến Hóa Mô Hình Hằng Ngày
```powershell
.\run_daily_evolve.bat
```

---

## 📚 Tài Liệu Kỹ Thuật Chi Tiết Bằng Tiếng Việt Trong Kho
- [BAO_CAO_DE_TAI_5_BUOC.md](BAO_CAO_DE_TAI_5_BUOC.md) — Báo cáo tổng kết toàn diện phương pháp luận & thực nghiệm theo mạch 5 bước.
- [GIAI_THICH_CHI_TIET_MA_NGUON.md](GIAI_THICH_CHI_TIET_MA_NGUON.md) — Giải thích chi tiết kiến trúc và từng mô-đun mã nguồn Python & Java.
- [XEM_NOI_DUNG_MODEL_PT.md](XEM_NOI_DUNG_MODEL_PT.md) — Giải mã cấu trúc toàn bộ trọng số `.pt` và bảng tầng mạng `YOLO26m` (`21.9M`) & `YOLO26s` (`9.5M`) đầu ra kép không cần NMS.
- [plan-v3.md](plan-v3.md) — Đặc tả thiết kế kỹ thuật chuẩn hóa cho Pipeline thực nghiệm.

---

## 📄 Giấy Phép & Trích Dẫn
Phát hành theo giấy phép mã nguồn mở [MIT License](LICENSE). Xem thông tin trích dẫn học thuật tại [CITATION.cff](CITATION.cff) (hoặc nút **"Cite this repository"** ở thanh bên phải GitHub).
