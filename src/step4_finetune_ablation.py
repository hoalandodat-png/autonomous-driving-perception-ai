"""
================================================================================
GIAI ĐOẠN 4: TINH CHỈNH MÔ HÌNH (FINE-TUNING) & ĐỐI CHỨNG KHOA HỌC (ABLATION)
================================================================================
Vai trò:
Từ cùng một điểm xuất phát duy nhất là `M0_baseline_best.pt`, huấn luyện 5 biến thể
đối chứng trong cùng điều kiện siêu tham số để bóc tách đóng góp của từng kỹ thuật:
1. `M_rand`         : 1.200 ảnh lấy ngẫu nhiên từ Pool (Đối chứng cơ sở cho M1).
2. `M_rand_replay`  : 1.200 ảnh ngẫu nhiên + 350 ảnh Replay (Đối chứng công bằng về
                      tổng số ảnh 1.550 và số bước cập nhật gradient so với M2).
3. `M1_hard_only`   : 1.200 ảnh ca khó sạch (Đo hiệu quả thuần của Hard Mining).
4. `M2_hard_replay` : 1.200 ảnh ca khó sạch + 350 ảnh Replay (~30%) chống quên bài cũ.
5. `M3_bonus_aug`   : M2 + 240 ảnh tăng cường tổng hợp mưa/sương/thiếu sáng cho VRU hiếm.

Điểm kỹ thuật quan trọng:
- Đặt `warmup_bias_lr = 0.0` để ngăn hiện tượng vọt tốc độ học (mặc định 0.1) ở tầng
  phân loại của `MuSGD` làm xáo trộn trọng số đã hội tụ của M0 trong 2 epoch đầu.
- Đặt `mosaic = 0.4` và `close_mosaic = 8` (tắt Mosaic trong 8/15 epoch cuối) để mô hình
  tinh chỉnh trên kích thước vật thể thật, bảo vệ độ chính xác vật thể nhỏ.
================================================================================
"""
from __future__ import annotations

import shutil
from pathlib import Path

from ultralytics import YOLO

from config import (
    BATCH_SIZE,
    CONFIGS_DIR,
    FT_CLOSE_MOSAIC,
    FT_EPOCHS,
    FT_LR0,
    FT_LRF,
    IMGSZ,
    ROOT_DIR,
    RUNS_DIR,
    SEED,
    WORKERS,
)

# Danh sách 5 kịch bản thực nghiệm đối chứng (Ablation Matrix)
ABLATION_RUNS = [
    ("M_rand", "ft_m_rand.yaml"),
    ("M_rand_replay", "ft_m_rand_replay.yaml"),
    ("M1_hard_only", "ft_m1_hard_only.yaml"),
    ("M2_hard_replay", "ft_m2_hard_replay.yaml"),
    ("M3_bonus_aug", "ft_m3_bonus_aug.yaml"),
]


def main() -> None:
    """Thực thi tuần tự các nhánh Fine-Tuning từ trọng số gốc M0."""
    m0_ckpt = ROOT_DIR / "checkpoints" / "M0_baseline_best.pt"
    assert m0_ckpt.exists(), f"Locked M0 checkpoint not found at {m0_ckpt}"
    ckpt_dir = ROOT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for model_tag, yaml_name in ABLATION_RUNS:
        out_ckpt = ckpt_dir / f"{model_tag}_best.pt"
        # Tự động bỏ qua nếu nhánh thực nghiệm này đã huấn luyện và lưu checkpoint xong
        if out_ckpt.exists():
            print(f"[{model_tag}] Checkpoint already exists at {out_ckpt}, skipping re-train.")
            continue

        print(f"\n=== Stage 4 Fine-Tuning: {model_tag} (Init from M0, lr0={FT_LR0}, MuSGD, cos_lr=True) ===")
        # Luôn nạp mới lại đúng trọng số M0 cho mỗi nhánh đối chứng độc lập
        model = YOLO(str(m0_ckpt))
        model.train(
            data=str(CONFIGS_DIR / yaml_name),
            project=str(RUNS_DIR),
            name=model_tag,
            exist_ok=True,
            epochs=FT_EPOCHS,
            patience=8,
            imgsz=IMGSZ,
            batch=BATCH_SIZE,
            workers=WORKERS,
            optimizer="MuSGD",
            lr0=FT_LR0,             # Tốc độ học nhỏ 0.001 tránh phá vỡ đặc trưng của M0
            lrf=FT_LRF,
            warmup_epochs=2.0,      # Khởi động mềm tốc độ học trong 2 vòng đầu
            warmup_bias_lr=0.0,     # Giữ bias warmup xuất phát từ 0.0 tránh gây sốc gradient đầu dự đoán
            cos_lr=True,
            mosaic=0.4,             # Giảm cường độ ghép ảnh Mosaic khi tinh chỉnh
            close_mosaic=FT_CLOSE_MOSAIC,
            amp=True,
            seed=SEED,
            deterministic=True,
            plots=True,
        )
        best_pt = RUNS_DIR / model_tag / "weights" / "best.pt"
        assert best_pt.exists(), f"Missing best.pt for {model_tag} at {best_pt}"
        shutil.copy2(best_pt, out_ckpt)
        print(f"[{model_tag}] Saved best checkpoint -> {out_ckpt}")


if __name__ == "__main__":
    main()
