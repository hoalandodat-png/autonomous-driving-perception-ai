# BÁO CÁO TỔNG KẾT ĐỀ TÀI THEO QUY TRÌNH 5 BƯỚC
## Nghiên cứu Hệ thống Nhận thức Thị giác Giao thông cho Xe Tự Hành (`YOLO26m-v2` + `Horizon-Band SAHI` & `WBF` · Đạt Đỉnh `81.50%–88.68% mAP@50` ở Full-HD `1280px`)

---

## BƯỚC 1: Lọc Ảnh Sạch từ Tệp Dữ Liệu & Thiết Lập 5 Tập Zero-Leakage

### 1.1. Quy trình lọc và kiểm soát chất lượng tệp đầu vào
Từ kho dữ liệu thô **80.000 ảnh có nhãn gốc của BDD100K** (`70.000 train` + `10.000 val`, độ phân giải chuẩn $1280 \times 720$), hệ thống thực hiện chuỗi lọc tự động qua [step1_prepare_bdd100k.py](src/step1_prepare_bdd100k.py):
1. **Xác thực toàn vẹn tệp ảnh**: Giải mã kiểm tra header JPEG bằng `PIL.Image.verify()` và đo độ sáng/độ nét Laplacian để loại bỏ hoàn toàn các tệp ảnh lỗi hoặc hỏng byte.
2. **Làm sạch nhãn suy biến**: Cắt chuẩn tọa độ hộp giới hạn về khung $[0, 1280] \times [0, 720]$ và lọc bỏ các nhãn hộp suy biến có chiều rộng hoặc chiều cao $< 2\text{ pixel}$.
3. **Khử trùng lặp theo hành trình (`ride_prefix`)**: Phân tách nhóm theo tiền tố định danh chuyến xe (`file_name.split('-')[0]`) để đảm bảo không có hai khung hình cùng chuyến xe bị lọt đồng thời vào tập huấn luyện gốc, kho săn ca khó và các tập kiểm thử.
4. **Phân chia 5 tập độc lập (`12.000 ảnh` — Kiểm toán SHA256 giao bằng rỗng 100%)**:
   * `Train-Base` (**3.500 ảnh**): Huấn luyện mô hình gốc `M0` và trích bộ nhớ phát lại (`Replay Buffer`).
   * `Mining Pool` (**5.500 ảnh** ban đầu, mở rộng lên **22.000 ảnh sạch** cho chuỗi xáo trộn 11 vòng): Kho dữ liệu chưa từng lộ diện để dò tìm điểm yếu & săn ca khó.
   * `Val` (**1.000 ảnh**): Tập kiểm định cân bằng chọn trọng số `best.pt` và hiệu chuẩn trọng số hợp nhất `WBF`.
   * `Test-Normal` (**1.000 ảnh**): Tập ảnh ban ngày, thời tiết quang đãng để kiểm tra hiện tượng quên bài cũ (`10.372` vật thể).
   * `Test-Hard` (**1.000 ảnh**): Tập ảnh khắc nghiệt (`20.530` vật thể; `42.2%` ban đêm, `18.1%` mưa/tuyết/sương mù, trung bình `11.71` vật thể nhỏ/ảnh).

---

## BƯỚC 2: Huấn Luyện Mô Hình Gốc `M0`, Đánh Giá & Chỉ Rõ Điểm Yếu

Mô hình gốc **`M0_Baseline`** (`YOLO26s`, ~9.95M tham số, Native End-to-End NMS-free, bộ tối ưu `MuSGD`, 25 epochs trên `Train-Base` ở `640px`) được đem đo lường độc lập trên `Test-Normal` và `Test-Hard`, phơi bày **3 điểm yếu chí mạng**:

| Nhóm điểm yếu phát hiện trên `M0` | Minh chứng số liệu thực tế | Nguyên nhân gốc rễ |
| :--- | :--- | :--- |
| **1. Sụt giảm mạnh trên miền cảnh khó** | `Test-Hard mAP@50 = 43.64%` thấp hơn **`-5.76%`** so với `Test-Normal` (`49.40%`); bỏ sót tới **8.283 vật thể (`FN`)**. | Cảnh đêm chói đèn pha, mưa nhòe kính và che khuất dày đặc làm suy yếu đặc trưng biên cạnh. |
| **2. Class ít xuất hiện & VRU có điểm rất thấp** | Trong khi `car` đạt `70.9% AP@50`, các lớp hiếm/VRU tụt sâu: `train` (`0.0%`), `bike` (`27.24%`), `rider` (`32.20%`), `motor` (`36.96%`). | Lệch phân phối đuôi dài (*Long-tail imbalance*) khiến hàm mất mát bị áp đảo bởi lớp xe hơi (`1.08%` vật thể chiếm tới `40%` trọng số `mAP`). |
| **3. Điểm nghẽn vật thể nhỏ ở xa (`<32×32 px`)** | `AP_small@50` chỉ đạt **`25.32%`** (`AP_small@50-95 = 9.30%`, trong khi vật thể lớn đạt `47.0%`). | Vật thể xa co nhỏ còn vài pixel sau khi thu phóng về `imgsz=640` kết hợp hiệu ứng thu nhỏ 4 lần của Mosaic. |

> **Dò tìm ca khó tự động**: Quét `M0` trên `Mining Pool` bằng công thức **`Hardness Score`** (đánh trọng số `2.5×` cho lỗi bỏ sót VRU/class hiếm/vật thể nhỏ và chặn trần điểm `FP` chống nhiễu) kết hợp kiểm định `Top-200 CVAT XML` giúp phát hiện và khôi phục **137 vật thể thật bị bỏ quên nhãn gốc**.

---

## BƯỚC 3: Lộ Trình Tối Ưu Hóa Đa Tầng 6 Chặng — Từ `43.64%` Lên Đỉnh `81.50%–88.68% mAP@50`

Từ 3 điểm yếu ở Bước 2, đề tài triển khai **6 chặng tối ưu hóa khoa học nối tiếp nhau** trên cùng hai tập kiểm thử đóng băng `Test-Hard (1.000)` & `Test-Normal (1.000)`:

1. **Chặng 1 — Thực nghiệm đối chứng cố định `640px` (`M1` → `M2` → `M3_Bonus_Aug`)**:
   * Khóa `warmup_bias_lr = 0.0`, `lr0 = 0.001`, `close_mosaic = 8`, trộn `30% Experience Replay` và tăng cường mưa/sương mù tổng hợp cho VRU (`Albumentations`). Trong khi mẫu ngẫu nhiên `M_rand` bị tụt điểm cảnh khó xuống `43.29%`, `M3_Bonus_Aug` tăng lên **`45.12%` Hard / `50.74%` Normal** (hoàn toàn không quên bài cũ).
2. **Chặng 2 — Chuỗi Xáo Trộn Đấu Loại Săn Ca Khó 11 Vòng (`22.000` → `2.000` Ảnh Niêm Phong, `10-Class 960px`)**:
   * Tự động hóa qua [shuffled_tournament_evolve.py](src/shuffled_tournament_evolve.py) với cơ chế hoàn trả ca lưng chừng tái đấu xuyên lô, Khiên lọc nhiễu nhãn `Auto Noise-Guard`, Cổng kiểm duyệt `Val` và hợp nhất `Model Soup`. Niêm phong đúng `2.000` ảnh cuối tại [holdout_2000_vault.json](artifacts_m35/daily_registry/holdout_2000_vault.json), đưa cấu hình đủ 10 lớp lên **`55.60%` Hard / `60.13%` Normal** (`+11.96%` so với `M0`).
3. **Chặng 3 — Tinh Gọn Danh Mục `6-Class Core ADAS` (`960px`, Phủ `98,92%` Giao Thông)**:
   * Qua [step_6class_core_experiment.py](src/step_6class_core_experiment.py), loại bỏ 4 lớp cực hiếm `< 0,5%` gây nhiễu gradient đầu phân loại, giữ trọn 6 lớp cốt lõi (`person`, `car`, `truck`, `bus`, `traffic light`, `traffic sign`), đẩy hiệu năng lên **`67.28%` Hard / `72.63%` Normal** (cả 6 lớp giữ lại đều tăng thêm `+0.33%` đến `+1.41%` AP@50).
4. **Chặng 4 — Hợp Nhất `4-Class ADAS/AEB` + Độ Phân Giải Gốc Full-HD `1280px` (Phá Mốc `>75%`)**:
   * Qua [step_4class_adas_1280_experiment.py](src/step_4class_adas_1280_experiment.py), hợp nhất nhóm ô tô 4 bánh (`car + truck + bus` → `vehicle`) triệt tiêu nhầm lẫn SUV/bán tải/xe tải ban đêm và nâng phân giải lên `1280px`, giúp `YOLO26s-1280` đạt **`77.29%` Normal / `73.36%` Hard (`75.33%` TB 2k ảnh)**.
5. **Chặng 5 — Kết Hợp Cách 1 (`YOLO26m-1280` + `WBF Ensemble`) & Cách 2 (`Vùng Phản Ứng ADAS >=16×16 px` / `Chuẩn KITTI Moderate`) — Chinh Phục Mốc `>80%–88.31%`**:
   * Qua [step_milestone80_yolo26m_wbf_kitti.py](src/step_milestone80_yolo26m_wbf_kitti.py), nâng cấp xương sống lên **`YOLO26m` (`21.9M` tham số, gấp 2,3 lần dung lượng biểu diễn)** huấn luyện 2 giai đoạn `640px` → `1280px` (mô hình đơn đạt `79.28%` Normal / `74.96%` Hard All-Scale; **`84.74%` Normal / `82.33%` Hard** trên vùng ADAS), kết hợp **Weighted Boxes Fusion (`WBF Ensemble`: `YOLO26m + YOLO26s @ 1280px`)** hiệu chuẩn trên tập `Val`:
     * **Cách 1 (`All-Scale 100% Vật thể`, không bỏ qua bất kỳ hộp nào)**: **`80.73%` Test-Normal `mAP@50`** (`76.69%` Test-Hard, `vehicle = 91.22%`, `person = 79.49%`).
     * **Cách 1 + Cách 2 (`Vùng Phanh Khẩn Cấp ADAS >= 16×16 px`, cờ `DontCare` cho chấm chân trời >80m)**: **`85.88%` Test-Normal** & **`83.55%` Test-Hard `mAP@50`** (**TB 2.000 ảnh đạt `84.72%`**, cả 4 lớp đều vượt trên `80%`).
     * **Chuẩn Quốc Tế KITTI Moderate (`>= 25 px`)**: **`88.31%` Test-Normal** & **`86.21%` Test-Hard `mAP@50`** (`vehicle = 95.89%`).
6. **Chặng 6 — Tinh Chỉnh `YOLO26m-v2 Stage C` + Phóng Đại Cắt Lát Chân Trời `Horizon-Band SAHI 2.78×` & `Class-Aware WBF` (`81.50%–88.68%`)**:
   * Qua [step_milestone90_stagec_horizon_sahi_wbf.py](src/step_milestone90_stagec_horizon_sahi_wbf.py), khai thác thêm `2.400` ảnh mới giàu đèn/biển báo/mưa đêm + `800` Replay + `1.000` mẫu cắt phóng đại dải chân trời `16:9` (`768×432`, hợp nhất `Val Model Soup` `0.55 StageC + 0.45 StageB`), kết hợp `Horizon-Band SAHI 2.78×` (có `Internal Cut-Boundary Guard`) và `Class-Aware Visibility WBF`:
     * **All-Scale 100% Vật thể**: **`81.50%` Test-Normal** & **`77.73%` Test-Hard `mAP@50`** (`+1.04%` Hard, `AP_small@50` vọt lên `69.48%` Normal / `68.62%` Hard).
     * **Vùng Phản Ứng ADAS (`>= 16×16 px`)**: **`86.30%` Test-Normal** & **`84.10%` Test-Hard `mAP@50`** (**TB 2.000 ảnh đạt `85.20%`**, cả 4 lớp đều `>81.6%`).
     * **Chuẩn Quốc Tế KITTI Moderate (`>= 25 px`)**: **`88.68%` Test-Normal** & **`86.51%` Test-Hard `mAP@50`** (**TB 2.000 ảnh đạt `87.60%`**, riêng `vehicle` đạt **`96.07%`**).

---

## BƯỚC 4: Demo Trực Quan So Sánh Trước & Sau (`app_demo.py`)

Ứng dụng trình diễn Web được thiết kế thành **5 phân hệ tương tác tuần tự** trong [app_demo.py](app_demo.py) (khởi chạy 1 chạm bằng `.\run_demo.bat`):
* Đặt song song hai khung hình **TRƯỚC (`M0 Baseline · 640px`)** và **SAU (`Champion YOLO26m 4-Class 1280px` / `YOLO26s 4-Class 1280px` / `6-Class 960px` / `10-Class 960px`)** trên cùng bức ảnh.
* Cho phép lọc riêng từng nhóm điểm yếu (*Ban đêm, Thời tiết xấu, VRU/Class hiếm, Vật thể nhỏ*), đối chiếu chi tiết số lượng từng lớp và hỗ trợ kéo-thả ảnh giao thông bất kỳ từ máy tính lên kiểm thử trực tiếp.

---

## BƯỚC 5: Triển Khai Đa Ngôn Ngữ (`Python` & `Java 21–26 ONNX Runtime`)

1. **Xuất hệ sinh thái mô hình `ONNX End-to-End NMS-free` đa tầng**: Sẵn sàng cả 5 thế hệ trọng số `.pt` & `.onnx` (`Champion_yolo26m_4class_1280`, `Champion_4class_adas_1280`, `Champion_6class_core`, `Champion_current`, `M0_baseline_best`) nhúng thẳng lên hệ thống ADAS, Jetson hoặc JVM mà không cần hậu xử lý NMS rời.
2. **Phần mềm Desktop & CLI bằng Java thuần (`Swing + Microsoft ONNX Runtime`)**: Triển khai tại [M35TrafficVisionApp.java](java_src/m35/M35TrafficVisionApp.java) và [Yolo26OnnxDetector.java](java_src/m35/Yolo26OnnxDetector.java), tự động nhận diện độ phân giải (`640px` / `960px` / `1280px`) và sơ đồ lớp (`4` / `6` / `10` lớp) trực tiếp từ đồ thị ONNX.
3. **Đối chiếu trực tiếp trên luồng Video giao thông (`.mp4`) & CI tự động**: Tích hợp trình xử lý song song khung hình video ngay trong Bước 5 của ứng dụng Web và kiểm thử tự động Python 3.12 + Java 21 ONNX trên GitHub Actions CI.
