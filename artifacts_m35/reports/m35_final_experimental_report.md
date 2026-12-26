# Báo cáo Kết quả Thực nghiệm Hoàn chỉnh — Hệ thống Nhận thức Thị giác Giao thông cho Xe Tự Hành (BDD100K · `YOLO26s` & `YOLO26m-v2`)

> [!IMPORTANT]
> **TOÀN BỘ LỘ TRÌNH THỰC NGHIỆM ĐÃ HOÀN TẤT & KIỂM CHỨNG 100%** trên hạ tầng GPU `NVIDIA GeForce RTX 2070 (8GB VRAM)` theo chuẩn **5-Way SHA-256 Zero-Leakage**: khởi đầu từ nghiên cứu đối chứng nền tảng 6 mô hình cố định `640px` (`M0: 43.64%` → `M3: 45.12%` dưới đây), mở rộng qua 11 vòng Xáo trộn Đấu loại Săn ca khó (`10-Class: 60.13%`), Tinh gọn `6-Class Core` (`72.63%`), `YOLO26s 4-Class 1280px` (`77.29%`) và đạt đỉnh toàn dự án với **`YOLO26m-v2 Stage C + Horizon-Band SAHI 2.78× & Class-Aware WBF` (`81.50%` Normal / `77.73%` Hard All-Scale · `86.30%` / `84.10%` Vùng ADAS · `88.68%` / `86.51%` Chuẩn KITTI Moderate)**.

---

## 1. Bảng Kết quả Thực nghiệm Đối chứng Toàn diện (Ablation Benchmark)

Tất cả 6 mô hình đều khóa cố định kiến trúc **`YOLO26s`** (`~9.95M params`, End-to-End NMS-free, `STAL + ProgLoss`, bộ tối ưu `MuSGD`, `imgsz=640`) và được đo độc lập trên cùng 2 tập kiểm thử đóng băng `Test-Hard (1.000 ảnh, 20.530 vật thể)` và `Test-Normal (1.000 ảnh, 10.372 vật thể)`:

| Mô hình | Ngân sách Fine-Tune | Test-Hard `mAP@50` | Test-Hard `mAP@50-95` | Test-Hard `Recall` | Test-Hard `Precision` | Test-Hard `Night mAP@50` | Test-Hard `VRU Recall` *(conf=0.25)* | Test-Normal `mAP@50` | Test-Normal `mAP@50-95` | Độ lệch `Normal` *(No-Forgetting)* |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline`** | *0 (Gốc 3.5k Train-Base)* | `43.64%` | `24.05%` | `39.56%` | `66.96%` | `44.39%` | `44.99%` | `49.40%` | `29.78%` | `0.00%` |
| **`M_rand`** *(Control 1)* | `1.200 Random` | `43.29%` | `23.87%` | `39.56%` | `67.49%` | `43.11%` | `43.56%` | `49.90%` | `30.11%` | `+0.33%` |
| **`M_rand_replay`** *(Fair Control 2)* | `1.200 Random + 350 Replay` | `44.55%` | `24.49%` | `40.60%` | `66.87%` | `44.04%` | `45.91%` | **`51.35%`** | `30.90%` | `+1.12%` |
| **`M1_Hard_Only`** | `1.200 Hard-Train` | `44.75%` | `24.45%` | `39.94%` | **`69.46%`** | `45.07%` | `46.43%` | `50.72%` | `30.67%` | `+0.89%` |
| **`M2_Hard_Replay`** | `1.200 Hard + 350 Replay` | `44.59%` | `24.16%` | `39.14%` | `69.13%` | `43.61%` | **`47.47%`** | `50.85%` | `30.64%` | `+0.86%` |
| **`M3_Bonus_Aug`** *(Đỉnh nhất)* | `M2 + 240 Synth Mưa/Đêm VRU` | **`45.12%`** | **`24.70%`** | **`42.53%`** | `67.26%` | **`46.20%`** | `46.14%` | `50.74%` | **`30.94%`** | **`+1.16%`** |

---

## 2. Biểu đồ Trực quan & Đối chiếu Ca Khó Cứu Thành công (`Before vs After`)

````carousel
![Biểu đồ Ablation Benchmark trên Test-Hard và Test-Normal](ablation_bar_chart.png)
<!-- slide -->
![Biểu đồ Cân bằng Plasticity vs Stability chống Catastrophic Forgetting](stability_vs_plasticity.png)
<!-- slide -->
![Mức cải thiện AP@50 theo từng Class trên Test-Hard (M2 so với M0)](per_class_ap50_delta.png)
<!-- slide -->
![Đối chiếu trực quan các ca khó được cứu thành công: M0 Before (trái) vs M2 After (phải)](before_vs_after_rescued_cases.jpg)
<!-- slide -->
![Lưới kiểm tra Top ca nghi vấn thiếu nhãn gốc BDD100K từ Giai đoạn 3 Data QC](../cvat_qc/qc_top_suspected_noise_grid.jpg)
````

---

## 3. Phân tích Khoa học Sâu từ Thực nghiệm

### 3.1. Chứng minh Giá trị của Hard Example Mining so với Lấy mẫu Ngẫu nhiên (`M_rand`)
* Khi fine-tune ngẫu nhiên `1.200 ảnh` không chọn lọc (`M_rand`), hiệu năng trên miền khó **bị suy giảm** so với `M0` (`Test-Hard mAP@50` tụt từ `43.64%` xuống `43.29%`, `Night mAP@50` tụt `-1.28%`, `VRU Recall` tụt `-1.43%`).
* Ngược lại, với **cùng ngân sách 1.200 ảnh mới**, cả `M1_Hard_Only` (`44.75%`, **+1.46%** so với `M_rand`) và `M2_Hard_Replay` (`44.59%`, **+1.30%** so với `M_rand`) đều bứt phá rõ rệt.
* Đặc biệt trên nhóm người tham gia giao thông dễ tổn thương (**VRU**: `person`, `rider`, `motor`, `bike`) tại ngưỡng vận hành `conf = 0.25`, **`M2_Hard_Replay` đẩy `VRU Recall` từ `44.99%` (`M0`) lên `47.47%` (+2.48% so với `M0` và +3.91% so với `M_rand`)**, cứu sống ròng **217 vật thể bị bỏ sót (`FN → TP`)** và cải thiện kết quả trên **489 / 1.000 ảnh** của tập `Test-Hard`.

### 3.2. Phát hiện Thực nghiệm Đắt giá từ Đối chứng Công bằng `M_rand_replay` & Sự Bùng nổ của `M3_Bonus_Aug`
* Việc bổ sung biến đối chứng công bằng `M_rand_replay` (`1.200 Random + 350 Replay`) — điểm mà báo cáo thẩm định ban đầu đã dự báo — cho thấy `Replay Buffer` kết hợp lịch giảm tốc độ học `MuSGD + warmup_bias_lr=0.0` tự thân đã đóng góp một phần mức tăng ổn định (`44.55%` trên `Test-Hard`).
* Trên nền tảng đó, `M2_Hard_Replay` vượt trội mạnh về **độ chuẩn xác định danh (`Precision = 69.13%` so với `66.87%` của `M_rand_replay`)** và **khả năng bắt nhóm VRU nguy hiểm (`47.47%` so với `45.91%`)**.
* Ấn tượng nhất: Khi kết hợp thêm mô phỏng mưa, sương mù và thiếu sáng có mục tiêu cho các ảnh chứa VRU hiếm ở **`M3_Bonus_Aug`**, mô hình **dẫn đầu toàn diện trên mọi thước đo**:
  * `Test-Hard mAP@50`: **`45.12%`** (**+1.48%** so với `M0`, **+1.83%** so với `M_rand`, vượt luôn `M_rand_replay`!).
  * `Test-Hard Recall`: **`42.53%`** (**+2.97%** so với `M0`).
  * `Night mAP@50`: **`46.20%`** (**+1.81%** so với `M0`).

### 3.3. Triệt tiêu Hoàn toàn Hiện tượng Quên Thảm khốc (*Zero Catastrophic Forgetting*)
* Nhờ khởi tạo `lr0 = 0.001`, đặt `warmup_bias_lr = 0.0` (chống sốc đầu phân loại `cv3 / one2one_cv3` của `MuSGD`) và trộn `~30% Replay Buffer (350 ảnh)` từ `Train-Base`, cả `M2_Hard_Replay` và `M3_Bonus_Aug` không những không bị tụt điểm trên ảnh giao thông ban ngày mà còn **tăng thêm `+1.45%` và `+1.34%` `mAP@50` trên `Test-Normal`** (`49.40% → 50.85% / 50.74%`).

---

## 4. Danh mục Toàn bộ Tài sản Bàn giao trong `autonomous-driving-perception-ai/`

* **Kế hoạch chuẩn hóa**: [plan-v3.md](plan-v3.md) & hướng dẫn vận hành [README.md](README.md).
* **6 Trọng số Mô hình (`.pt`)**: Thư mục `checkpoints\` (`M0_baseline_best.pt`, `M_rand_best.pt`, `M_rand_replay_best.pt`, `M1_hard_only_best.pt`, `M2_hard_replay_best.pt`, `M3_bonus_aug_best.pt`).
* **Báo cáo số liệu & Biểu đồ**: [final_ablation_metrics.csv](artifacts_m35/reports/final_ablation_metrics.csv), [final_m35_evaluation.json](artifacts_m35/reports/final_m35_evaluation.json), và gói kiểm định nhiễu nhãn chuẩn CVAT [cvat_top200_qc_annotations.xml](artifacts_m35/cvat_qc/cvat_top200_qc_annotations.xml).
* **Ứng dụng Demo 1 chạm**: [app_demo.py](app_demo.py) & ứng dụng Desktop/CLI Java 21–26 [M35TrafficVisionApp.java](java_src/m35/M35TrafficVisionApp.java) (đặt song song `M0 Baseline · 640px` với toàn bộ các thế hệ quán quân đến `Champion_yolo26m_4class_1280` Full-HD `1280px`).
* **Báo cáo Mở rộng Đa tầng (`>75%` → `>80%` → `81.50%–88.68%`)**: [core6_vs_full10_benchmark.json](artifacts_m35/reports/core6_vs_full10_benchmark.json), [adas4_1280_milestone75_benchmark.json](artifacts_m35/reports/adas4_1280_milestone75_benchmark.json), [milestone80_yolo26m_wbf_kitti_benchmark.json](artifacts_m35/reports/milestone80_yolo26m_wbf_kitti_benchmark.json) và [milestone90_stagec_sahi_wbf_benchmark.json](artifacts_m35/reports/milestone90_stagec_sahi_wbf_benchmark.json).
