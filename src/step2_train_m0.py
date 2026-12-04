"""
Stage 2: Train Baseline M0 (YOLO26s) on Train-Base (3,500) and Evaluate BEFORE on Test-Hard & Test-Normal.
- Uses pretrained yolo26s.pt (9.5M params, Native End-to-End NMS-free, STAL + ProgLoss).
- Locks M0 architecture and saves best.pt selected strictly via Val (1,000).
- Evaluates BEFORE metrics on Test-Hard (1,000) and Test-Normal (1,000).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from ultralytics import YOLO

from config import (
    BATCH_SIZE,
    CONFIGS_DIR,
    DATASET_DIR,
    IMGSZ,
    M0_EPOCHS,
    M0_LR0,
    PRETRAINED_WEIGHTS,
    REPORTS_DIR,
    ROOT_DIR,
    RUNS_DIR,
    SEED,
    SPLITS_DIR,
    WORKERS,
)
from utils_eval import evaluate_checkpoint_full


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    m0_ckpt_target = ROOT_DIR / "checkpoints" / "M0_baseline_best.pt"
    m0_ckpt_target.parent.mkdir(parents=True, exist_ok=True)

    # Huấn luyện M0 từ YOLO26s tiền huấn luyện khi thư mục checkpoint chưa có M0.
    if not m0_ckpt_target.exists():
        print(f"=== Stage 2: Training Baseline M0 from {PRETRAINED_WEIGHTS} ===")
        model = YOLO(PRETRAINED_WEIGHTS)
        model.train(
            data=str(CONFIGS_DIR / "m0_baseline.yaml"),
            project=str(RUNS_DIR),
            name="M0_baseline",
            exist_ok=True,
            epochs=M0_EPOCHS,
            patience=8,
            imgsz=IMGSZ,
            batch=BATCH_SIZE,
            workers=WORKERS,
            optimizer="MuSGD",
            lr0=M0_LR0,
            cos_lr=True,
            close_mosaic=5,
            amp=True,
            seed=SEED,
            deterministic=True,
            plots=True,
        )
        # Sao chép checkpoint tốt nhất do Ultralytics chọn bằng Val để các nhánh sau
        # dùng chung.
        trained_best = RUNS_DIR / "M0_baseline" / "weights" / "best.pt"
        assert trained_best.exists(), f"Expected best.pt at {trained_best}"
        shutil.copy2(trained_best, m0_ckpt_target)
        print(f"Locked Baseline Checkpoint M0 -> {m0_ckpt_target}")
    else:
        print(f"Found existing locked Baseline M0 -> {m0_ckpt_target}")

    print("=== Running Stage 2 BEFORE Evaluation (M0 on Test-Hard & Test-Normal) ===")
    # Đo hiệu năng M0 trên hai tập test cố định để làm mốc so sánh sau fine-tuning.
    before_hard = evaluate_checkpoint_full(
        weights_path=m0_ckpt_target,
        yaml_path=CONFIGS_DIR / "eval_test_hard.yaml",
        split_meta_path=SPLITS_DIR / "test_hard_meta.json",
        img_dir=DATASET_DIR / "images" / "test_hard",
        tag="M0_Before_TestHard",
        save_preds_path=REPORTS_DIR / "per_image_M0_test_hard.json",
    )
    before_normal = evaluate_checkpoint_full(
        weights_path=m0_ckpt_target,
        yaml_path=CONFIGS_DIR / "eval_test_normal.yaml",
        split_meta_path=SPLITS_DIR / "test_normal_meta.json",
        img_dir=DATASET_DIR / "images" / "test_normal",
        tag="M0_Before_TestNormal",
        save_preds_path=REPORTS_DIR / "per_image_M0_test_normal.json",
    )

    summary = {"M0_test_hard": before_hard, "M0_test_normal": before_normal}
    out_path = REPORTS_DIR / "stage2_before_m0.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved Stage 2 BEFORE metrics -> {out_path}")
    print(
        f"[M0 BEFORE] Test-Hard mAP@50={before_hard['mAP50']:.4f}, mAP@50-95={before_hard['mAP50_95']:.4f}, "
        f"AP_small={before_hard['AP_small_50_95']:.4f}, Recall={before_hard['Recall']:.4f} | "
        f"Test-Normal mAP@50={before_normal['mAP50']:.4f}, mAP@50-95={before_normal['mAP50_95']:.4f}"
    )


if __name__ == "__main__":
    main()
