# Nội dung Giải mã Các File Mô hình Nhị phân (`.pt`)

> **Lưu ý:** File `.pt` (PyTorch Checkpoint) là định dạng nén nhị phân (ZIP + Pickle Tensor) chứa hàng triệu con số thực FP16/FP32 của mạng nơ-ron. Mở trực tiếp `.pt` bằng trình soạn thảo chữ sẽ hiện ký tự máy (`PK`, `NUL`, `ETX`). File này giải mã toàn bộ nội dung bên trong để bạn đọc trực tiếp trên IDE.

---

## 📦 File: `yolo26s.pt`
- **Đường dẫn**: `F:\ĐỀ TÀI\yolo26s.pt`
- **Dung lượng**: `19.48 MB`
- **Ngày lưu**: `2026-01-05T19:02:41.086829`
- **Tổng số tham số (Parameters)**: `10,009,784` (`torch.float16`)
- **Số lượng Class (`nc`)**: `80` -> `['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light']...`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.00038`, `epochs=70`, `imgsz=640`, `batch=128`

---

## 📦 File: `M0_baseline_best.pt`
- **Đường dẫn**: `F:\ĐỀ TÀI\checkpoints\M0_baseline_best.pt`
- **Dung lượng**: `19.40 MB`
- **Ngày lưu**: `2026-12-04T08:35:35.973928+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.01`, `epochs=25`, `imgsz=640`, `batch=16`

---

## 📦 File: `M1_hard_only_best.pt`
- **Đường dẫn**: `F:\ĐỀ TÀI\checkpoints\M1_hard_only_best.pt`
- **Dung lượng**: `19.39 MB`
- **Ngày lưu**: `2026-12-04T11:16:36.107845+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.001`, `epochs=15`, `imgsz=640`, `batch=16`

---

## 📦 File: `M2_hard_replay_best.pt`
- **Đường dẫn**: `F:\ĐỀ TÀI\checkpoints\M2_hard_replay_best.pt`
- **Dung lượng**: `19.39 MB`
- **Ngày lưu**: `2026-12-04T11:24:28.324042+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.001`, `epochs=15`, `imgsz=640`, `batch=16`

---

## 📦 File: `M3_bonus_aug_best.pt`
- **Đường dẫn**: `F:\ĐỀ TÀI\checkpoints\M3_bonus_aug_best.pt`
- **Dung lượng**: `19.39 MB`
- **Ngày lưu**: `2026-12-04T14:08:23.974871+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.001`, `epochs=15`, `imgsz=640`, `batch=16`

---

## 📦 File: `M_rand_best.pt`
- **Đường dẫn**: `F:\ĐỀ TÀI\checkpoints\M_rand_best.pt`
- **Dung lượng**: `19.39 MB`
- **Ngày lưu**: `2026-12-04T10:55:37.754263+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.001`, `epochs=15`, `imgsz=640`, `batch=16`

---

## 📦 File: `M_rand_replay_best.pt`
- **Đường dẫn**: `F:\ĐỀ TÀI\checkpoints\M_rand_replay_best.pt`
- **Dung lượng**: `19.39 MB`
- **Ngày lưu**: `2026-12-04T11:08:38.545258+07:00`
- **Tổng số tham số (Parameters)**: `9,955,604` (`torch.float16`)
- **Số lượng Class (`nc`)**: `10` -> `['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike', 'traffic light', 'traffic sign']`
- **Cấu hình Huấn luyện lưu kèm**: `optimizer=MuSGD`, `lr0=0.001`, `epochs=15`, `imgsz=640`, `batch=16`

---

## 🧠 Bảng Kiến trúc Chi tiết Từng Tầng (Layer-by-Layer Architecture — `YOLO26s`)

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
| `23` | `Detect` | `939,604` | `from=[16, 19, 22]` |
