# Nội dung Giải mã Các File Mô hình Nhị phân (`.pt`)

> **Lưu ý:** File `.pt` (PyTorch Checkpoint) là định dạng nén nhị phân (ZIP + Pickle Tensor) chứa hàng triệu con số thực FP16/FP32 của mạng nơ-ron. Mở trực tiếp `.pt` bằng trình soạn thảo chữ sẽ hiện ký tự máy (`PK`, `NUL`, `ETX`). File này giải mã toàn bộ nội dung bên trong để bạn đọc trực tiếp trên IDE.

---

## 📦 File: `Champion_4class_adas_1280.pt`
- **Đường dẫn**: `checkpoints/Champion_4class_adas_1280.pt`
- **Dung lượng**: `19.47 MB`
- **Ngày lưu**: `2026-12-24T01:55:07.840988+07:00`
- **Tổng số tham số (Parameters)**: `9,950,960` (`torch.float16`)
- **Số lượng Class (`nc`)**: `4` -> `['person', 'vehicle', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.00048`, `epochs=12`, `imgsz=1280`, `batch=4`

---

## 📦 File: `Champion_6class_core.pt`
- **Đường dẫn**: `checkpoints/Champion_6class_core.pt`
- **Dung lượng**: `19.44 MB`
- **Ngày lưu**: `2026-12-23T20:01:40.666008+07:00`
- **Tổng số tham số (Parameters)**: `9,952,508` (`torch.float16`)
- **Số lượng Class (`nc`)**: `6` -> `['person', 'car', 'truck', 'bus', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.00035`, `epochs=10`, `imgsz=960`, `batch=8`

---

## 📦 File: `Champion_current.pt`
- **Đường dẫn**: `checkpoints/Champion_current.pt`
- **Dung lượng**: `19.43 MB`
- **Ngày lưu**: `2026-12-23T19:07:32.936732+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.000195`, `epochs=8`, `imgsz=960`, `batch=8`

---

## 📦 File: `Champion_yolo26m_4class_1280.pt`
- **Đường dẫn**: `checkpoints/Champion_yolo26m_4class_1280.pt`
- **Dung lượng**: `42.09 MB`
- **Ngày lưu**: `2026-12-26T15:57:06.206895+07:00`
- **Tổng số tham số (Parameters)**: `21,779,056` (`torch.float16`)
- **Số lượng Class (`nc`)**: `4` -> `['person', 'vehicle', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.00055`, `epochs=10`, `imgsz=1280`, `batch=2`

---

## 📦 File: `M0_baseline_best.pt`
- **Đường dẫn**: `checkpoints/M0_baseline_best.pt`
- **Dung lượng**: `19.40 MB`
- **Ngày lưu**: `2026-12-04T08:35:35.973928+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.01`, `epochs=25`, `imgsz=640`, `batch=16`

---

## 📦 File: `M1_hard_only_best.pt`
- **Đường dẫn**: `checkpoints/M1_hard_only_best.pt`
- **Dung lượng**: `19.39 MB`
- **Ngày lưu**: `2026-12-04T11:16:36.107845+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.001`, `epochs=15`, `imgsz=640`, `batch=16`

---

## 📦 File: `M2_hard_replay_best.pt`
- **Đường dẫn**: `checkpoints/M2_hard_replay_best.pt`
- **Dung lượng**: `19.39 MB`
- **Ngày lưu**: `2026-12-04T11:24:28.324042+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.001`, `epochs=15`, `imgsz=640`, `batch=16`

---

## 📦 File: `M3_bonus_aug_best.pt`
- **Đường dẫn**: `checkpoints/M3_bonus_aug_best.pt`
- **Dung lượng**: `19.39 MB`
- **Ngày lưu**: `2026-12-04T14:08:23.974871+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.001`, `epochs=15`, `imgsz=640`, `batch=16`

---

## 📦 File: `M_rand_best.pt`
- **Đường dẫn**: `checkpoints/M_rand_best.pt`
- **Dung lượng**: `19.39 MB`
- **Ngày lưu**: `2026-12-04T10:55:37.754263+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.001`, `epochs=15`, `imgsz=640`, `batch=16`

---

## 📦 File: `M_rand_replay_best.pt`
- **Đường dẫn**: `checkpoints/M_rand_replay_best.pt`
- **Dung lượng**: `19.39 MB`
- **Ngày lưu**: `2026-12-04T11:08:38.545258+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.001`, `epochs=15`, `imgsz=640`, `batch=16`

---

## 🧠 Bảng Kiến trúc Chi tiết Từng Tầng (`YOLO26m — Flagship 4-Class Full-HD 1280px`)

| Layer # | Tên Module | Số lượng Tham số | Cấu hình Đầu vào / Kênh |
| :---: | :--- | ---: | :--- |
| `0` | `Conv` | `1,856` | `from=-1` |
| `1` | `Conv` | `73,984` | `from=-1` |
| `2` | `C3k2` | `111,872` | `from=-1` |
| `3` | `Conv` | `590,336` | `from=-1` |
| `4` | `C3k2` | `444,928` | `from=-1` |
| `5` | `Conv` | `2,360,320` | `from=-1` |
| `6` | `C3k2` | `1,380,352` | `from=-1` |
| `7` | `Conv` | `2,360,320` | `from=-1` |
| `8` | `C3k2` | `1,380,352` | `from=-1` |
| `9` | `SPPF` | `656,896` | `from=-1` |
| `10` | `C2PSA` | `990,976` | `from=-1` |
| `11` | `Upsample` | `0` | `from=-1` |
| `12` | `Concat` | `0` | `from=[-1, 6]` |
| `13` | `C3k2` | `1,642,496` | `from=-1` |
| `14` | `Upsample` | `0` | `from=-1` |
| `15` | `Concat` | `0` | `from=[-1, 4]` |
| `16` | `C3k2` | `542,720` | `from=-1` |
| `17` | `Conv` | `590,336` | `from=-1` |
| `18` | `Concat` | `0` | `from=[-1, 13]` |
| `19` | `C3k2` | `1,511,424` | `from=-1` |
| `20` | `Conv` | `2,360,320` | `from=-1` |
| `21` | `Concat` | `0` | `from=[-1, 10]` |
| `22` | `C3k2` | `1,974,784` | `from=-1` |
| `23` | `Detect` | `2,804,784` | `from=[16, 19, 22]` |

---

## 🧠 Bảng Kiến trúc Chi tiết Từng Tầng (`YOLO26s — Lightweight Multi-Tier Backbone`)

| Layer # | Tên Module | Số lượng Tham số | Cấu hình Đầu vào / Kênh |
| :---: | :--- | ---: | :--- |
| `0` | `Conv` | `928` | `from=-1` |
| `1` | `Conv` | `18,560` | `from=-1` |
| `2` | `C3k2` | `26,080` | `from=-1` |
| `3` | `Conv` | `147,712` | `from=-1` |
| `4` | `C3k2` | `103,360` | `from=-1` |
| `5` | `Conv` | `590,336` | `from=-1` |
| `6` | `C3k2` | `346,112` | `from=-1` |
| `7` | `Conv` | `1,180,672` | `from=-1` |
| `8` | `C3k2` | `1,380,352` | `from=-1` |
| `9` | `SPPF` | `656,896` | `from=-1` |
| `10` | `C2PSA` | `990,976` | `from=-1` |
| `11` | `Upsample` | `0` | `from=-1` |
| `12` | `Concat` | `0` | `from=[-1, 6]` |
| `13` | `C3k2` | `477,184` | `from=-1` |
| `14` | `Upsample` | `0` | `from=-1` |
| `15` | `Concat` | `0` | `from=[-1, 4]` |
| `16` | `C3k2` | `136,192` | `from=-1` |
| `17` | `Conv` | `147,712` | `from=-1` |
| `18` | `Concat` | `0` | `from=[-1, 13]` |
| `19` | `C3k2` | `378,880` | `from=-1` |
| `20` | `Conv` | `590,336` | `from=-1` |
| `21` | `Concat` | `0` | `from=[-1, 10]` |
| `22` | `C3k2` | `1,843,712` | `from=-1` |
| `23` | `Detect` | `934,960` | `from=[16, 19, 22]` |

