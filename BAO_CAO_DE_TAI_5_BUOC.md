# BÁO CÁO TỔNG KẾT ĐỀ TÀI THEO QUY TRÌNH 5 BƯỚC
## Tối ưu Mô hình Nhận diện Giao thông `YOLO26s` trên BDD100K bằng Săn Ca Khó & Chống Quên Bài Cũ

---

## BƯỚC 1: Lọc Ảnh Sạch từ Tệp Dữ Liệu & Thiết Lập 5 Tập Zero-Leakage

### 1.1. Quy trình lọc và kiểm soát chất lượng tệp đầu vào
Từ kho dữ liệu thô **80.000 ảnh có nhãn gốc của BDD100K** (`70.000 train` + `10.000 val`, độ phân giải chuẩn $1280 \times 720$), hệ thống thực hiện chuỗi lọc tự động qua [step1_prepare_bdd100k.py](file:///F:/ĐỀ%20TÀI/src/step1_prepare_bdd100k.py):
1. **Xác thực toàn vẹn tệp ảnh**: Giải mã kiểm tra header JPEG bằng `PIL.Image.verify()` và đo độ sáng/độ nét Laplacian để loại bỏ hoàn toàn các tệp ảnh lỗi hoặc hỏng byte.
2. **Làm sạch nhãn suy biến**: Cắt chuẩn tọa độ hộp giới hạn về khung $[0, 1280] \times [0, 720]$ và lọc bỏ các nhãn hộp suy biến có chiều rộng hoặc chiều cao $< 2\text{ pixel}$.
3. **Khử trùng lặp theo hành trình (`ride_prefix`)**: Phân tách nhóm theo tiền tố định danh chuyến xe (`file_name.split('-')[0]`) để đảm bảo không có hai khung hình cùng chuyến xe bị lọt đồng thời vào tập huấn luyện gốc và kho săn ca khó.
4. **Phân chia 5 tập độc lập (`12.000 ảnh` — Kiểm toán SHA256 giao bằng rỗng 100%)**:
   * `Train-Base` (**3.500 ảnh**): Huấn luyện mô hình gốc `M0` và trích bộ nhớ phát lại (`Replay Buffer`).
   * `Mining Pool` (**5.500 ảnh**): Kho dữ liệu chưa từng lộ diện để dò tìm điểm yếu & ca khó.
   * `Val` (**1.000 ảnh**): Tập kiểm định cân bằng chọn trọng số `best.pt`.
   * `Test-Normal` (**1.000 ảnh**): Tập ảnh ban ngày, thời tiết quang đãng để kiểm tra hiện tượng quên bài cũ.
   * `Test-Hard` (**1.000 ảnh**): Tập ảnh khắc nghiệt (42.2% ban đêm, 18.1% mưa/tuyết/sương mù, trung bình 11.71 vật thể nhỏ/ảnh).

---

## BƯỚC 2: Huấn Luyện Mô Hình Gốc `M0`, Đánh Giá & Chỉ Rõ Điểm Yếu

Mô hình gốc **`M0_Baseline`** (`YOLO26s`, ~9.95M tham số, Native End-to-End NMS-free, bộ tối ưu `MuSGD`, 25 epochs trên `Train-Base`) được đem đo lường độc lập trên `Test-Normal` và `Test-Hard`, phơi bày **3 điểm yếu chí mạng**:

| Nhóm điểm yếu phát hiện trên `M0` | Minh chứng số liệu thực tế | Nguyên nhân gốc rễ |
| :--- | :--- | :--- |
| **1. Sụt giảm mạnh trên miền cảnh khó** | `Test-Hard mAP@50 = 43.64%` thấp hơn **`-5.76%`** so với `Test-Normal` (`49.40%`); bỏ sót tới **8.283 vật thể (`FN`)**. | Cảnh đêm chói đèn pha, mưa nhòe kính và che khuất dày đặc làm suy yếu đặc trưng biên cạnh. |
| **2. Class ít xuất hiện & VRU có điểm rất thấp** | Trong khi `car` đạt `70.9% AP@50`, các lớp hiếm/VRU tụt sâu: `train` (`0.0%` — chỉ có 19 mẫu train), `motor` (`29.5%`), `bike` (`34.9%`), `rider` (`41.4%`). | Lệch phân phối đuôi dài (*Long-tail imbalance*) khiến hàm mất mát bị áp đảo bởi lớp xe hơi. |
| **3. Điểm nghẽn vật thể nhỏ ở xa (`<32×32 px`)** | `AP_small@50-95` chỉ đạt **`9.30%`** (trong khi vật thể lớn đạt **`47.0%`**). | Vật thể xa co nhỏ còn vài pixel sau khi thu phóng về `imgsz=640` kết hợp hiệu ứng thu nhỏ 4 lần của Mosaic. |

> **Dò tìm ca khó tự động**: Quét `M0` trên `5.500 ảnh Mining Pool` bằng công thức **`Hardness Score`** (đánh trọng số `2.5×` cho lỗi bỏ sót VRU/class hiếm/vật thể nhỏ và chặn trần điểm `FP` chống nhiễu) giúp gom đúng **1.200 ca khó nhất** (kéo điểm độ khó trung bình từ `1.015` vọt lên **`1.825`**).

---

## BƯỚC 3: Tối Ưu Mô Hình Từ Các Điểm Yếu & Bộ Giải Pháp Khắc Phục

Từ 3 điểm yếu ở Bước 2, đề tài triển khai **chuỗi 3 giải pháp kỹ thuật có đối chứng chặt chẽ**:

1. **Giải pháp 1 — Tuyển chọn ca khó phân tầng + Kiểm soát nhiễu nhãn (`M1_Hard_Only`)**:
   * Rà soát Top 200 ảnh nghi vấn thiếu nhãn gốc BDD100K (xuất gói chuẩn `CVAT 1.1 XML` và khôi phục 11 vật thể thật bị bỏ sót nhãn), sau đó lấy mẫu phân tầng đúng **1.200 ca khó** (`30% Đêm · 20% Thời tiết xấu · 30% VRU/Class hiếm · 20% Nhỏ & Khuất`).
2. **Giải pháp 2 — Tinh chỉnh kết hợp Bộ nhớ Phát lại (`Experience Replay 30%`) & Chống sốc `MuSGD` (`M2_Hard_Replay`)**:
   * Trộn thêm `350 ảnh` từ `Train-Base` vào tập ca khó (`1.550 ảnh`), hạ `lr0 = 0.001`, khóa `warmup_bias_lr = 0.0` (ngăn hiện tượng vọt tốc độ học đầu phân loại của `MuSGD`) và tắt Mosaic sớm (`close_mosaic = 8`) để giữ nguyên chi tiết vật thể nhỏ mà không quên ảnh thường.
3. **Giải pháp 3 — Tăng cường tổng hợp thời tiết xấu riêng cho VRU/Class hiếm (`M3_Bonus_Aug`)**:
   * Dùng `Albumentations` mô phỏng mưa, sương mù và thiếu sáng có mục tiêu cho `240 ảnh` giàu nhóm người đi xe đạp, mô tô, người lái (`bike`, `motor`, `rider`, `person`).

### Bảng tổng hợp hiệu quả sau tối ưu:
* **`M_rand` (1.200 ảnh ngẫu nhiên đối chứng)**: Bị **tụt điểm** trên miền khó xuống `43.29% mAP@50` (`-0.35%`).
* **`M2_Hard_Replay`**: Tăng `Test-Hard mAP@50` lên **`44.59%` (+0.95%)**, tăng `Precision` lên **`69.13%` (+2.17%)**, kéo **`VRU Recall` từ `44.99%` lên `47.47%` (+2.48%)**, cứu sống ròng **217 vật thể khó (`FN → TP`)** trên **489/1.000 ảnh**, đồng thời tăng cả `Test-Normal mAP@50` lên **`50.85%` (+1.45%)**.
* **`M3_Bonus_Aug` (Kết hợp đủ 3 giải pháp)**: Đạt đỉnh toàn diện với `Test-Hard mAP@50 = 45.12%` (**+1.48%** so với `M0`, **+1.83%** so với `M_rand`), `Recall = 42.53%` (**+2.97%**), `Night mAP@50 = 46.20%` (**+1.81%**), và hoàn toàn không quên bài cũ (`Test-Normal mAP@50 = 50.74%`, **+1.34%**).

---

## BƯỚC 4: Demo Trực Quan So Sánh Trước & Sau (`app_demo.py`)

Ứng dụng trình diễn Web đã được thiết kế thành **5 phân hệ tương tác tuần tự** ngay trong [app_demo.py](file:///F:/ĐỀ%20TÀI/app_demo.py) (khởi chạy 1 chạm bằng `.\run_demo.bat` hoặc nút `▶️ Run` trên góc phải IDE):
* Đặt song song hai khung hình **TRƯỚC (`M0 Baseline`)** và **SAU (`M3 / M2`)** trên cùng bức ảnh.
* Cho phép lọc riêng từng nhóm điểm yếu (*Ban đêm, Thời tiết xấu, VRU/Class hiếm, Vật thể nhỏ*) và đếm chênh lệch từng lớp vật thể ngay bên dưới ảnh.
* Hỗ trợ kéo-thả ảnh mới bất kỳ từ máy tính lên để kiểm thử trực tiếp trên GPU RTX 2070.

---

## BƯỚC 5: Mở Rộng Triển Khai & Định Hướng Phát Triển

1. **Xuất mô hình `ONNX End-to-End NMS-free` sẵn sàng nhúng biên**: Tận dụng đầu dự đoán `one-to-one` không cần NMS của `YOLO26s` để xuất thẳng sang đồ thị `M3_bonus_aug_best.onnx` kèm phép đo tốc độ thực tế (`FPS` trên GPU FP16 và ONNX Runtime CPU).
2. **Đối chiếu trực tiếp trên luồng Video giao thông (`.mp4`)**: Tích hợp sẵn trình xử lý song song từng khung hình video ngay trong Tab Bước 5 của ứng dụng Demo.
3. **Vòng lặp dữ liệu chủ động (*Multi-Round Active Learning Flywheel*)**: Dùng `M3` tiếp tục quét phần còn lại của `70k ảnh BDD100K` và kết hợp huấn luyện độ phân giải cao (`imgsz = 960/1280`) ở chu kỳ kế tiếp để nâng trần nhận diện vật thể siêu nhỏ từ khoảng cách xa.
