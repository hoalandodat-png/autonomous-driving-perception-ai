"""
Stage 4: Controlled Fine-Tuning & Fair Ablation Study from Locked Checkpoint M0.
Trains:
1. M_rand         : 1,200 Random from Mining Pool (Control 1 - matches M1 budget)
2. M_rand_replay  : 1,200 Random + 350 Replay from Train-Base (Fair Control 2 - matches M2 total steps & replay!)
3. M1_hard_only   : 1,200 Clean Hard-Train (Tests pure Hard Mining & exposes Catastrophic Forgetting risk)
4. M2_hard_replay : 1,200 Clean Hard-Train + 350 Replay (~30%) [RECOMMENDED MAIN MODEL]
5. M3_bonus_aug   : M2 + Targeted Albumentations Rain/Fog/Low-light VRU Augmentation [BONUS]

All models initialize strictly from M0_baseline_best.pt with:
optimizer='MuSGD', lr0=0.001, lrf=0.05, cos_lr=True, close_mosaic=8, mosaic=0.4, Val best.pt selection.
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

# Ghép tên mỗi mô hình với YAML xác định tập huấn luyện của nhánh đó.
ABLATION_RUNS = [
    ("M_rand", "ft_m_rand.yaml"),
    ("M_rand_replay", "ft_m_rand_replay.yaml"),
    ("M1_hard_only", "ft_m1_hard_only.yaml"),
    ("M2_hard_replay", "ft_m2_hard_replay.yaml"),
    ("M3_bonus_aug", "ft_m3_bonus_aug.yaml"),
]


def main() -> None:
    m0_ckpt = ROOT_DIR / "checkpoints" / "M0_baseline_best.pt"
    assert m0_ckpt.exists(), f"Locked M0 checkpoint not found at {m0_ckpt}"
    ckpt_dir = ROOT_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for model_tag, yaml_name in ABLATION_RUNS:
        out_ckpt = ckpt_dir / f"{model_tag}_best.pt"
        # Bỏ qua lượt huấn luyện của nhánh khi đã có tệp checkpoint đích.
        if out_ckpt.exists():
            print(f"[{model_tag}] Checkpoint already exists at {out_ckpt}, skipping re-train.")
            continue

        print(f"\n=== Stage 4 Fine-Tuning: {model_tag} (Init from M0, lr0={FT_LR0}, MuSGD, cos_lr=True) ===")
        # Luôn khởi tạo một mô hình mới từ M0 để các nhánh có cùng điểm xuất phát.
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
            lr0=FT_LR0,
            lrf=FT_LRF,
            warmup_epochs=2.0,
            warmup_bias_lr=0.0,
            cos_lr=True,
            mosaic=0.4,
            close_mosaic=FT_CLOSE_MOSAIC,
            amp=True,
            seed=SEED,
            deterministic=True,
            plots=True,
        )
        # Đưa checkpoint được chọn bằng Val vào thư mục dùng chung cho đánh giá và demo.
        best_pt = RUNS_DIR / model_tag / "weights" / "best.pt"
        assert best_pt.exists(), f"Missing best.pt for {model_tag} at {best_pt}"
        shutil.copy2(best_pt, out_ckpt)
        print(f"[{model_tag}] Saved best checkpoint -> {out_ckpt}")


if __name__ == "__main__":
    main()
