"""
================================================================================
GIAI ĐOẠN 2: HUẤN LUYỆN MÔ HÌNH GỐC BASELINE (M0) & ĐO LƯỜNG TRƯỚC TỐI ƯU (BEFORE)
================================================================================
Vai trò trong quy trình nghiên cứu:
1. Khởi tạo mô hình từ trọng số tiền huấn luyện `yolo26s.pt` (~9.5M tham số sau fuse,
   kiến trúc Native End-to-End NMS-free, hỗ trợ vật thể nhỏ STAL + cân bằng ProgLoss).
2. Huấn luyện mô hình gốc `M0` trên tập `Train-Base` (3.500 ảnh phân phối tự nhiên)
   với bộ tối ưu lai `MuSGD`, chọn trọng số `best.pt` khách quan qua tập `Val` (1.000 ảnh).
3. Đóng băng (khóa) checkpoint `M0_baseline_best.pt` làm điểm xuất phát chung cho mọi
   nhánh tinh chỉnh ở Giai đoạn 4.
4. Thực hiện phép đo BEFORE trên hai tập kiểm thử độc lập `Test-Hard` (1.000 ảnh khó)
   và `Test-Normal` (1.000 ảnh thường) để làm mốc tham chiếu chẩn đoán điểm yếu.
================================================================================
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
    """Huấn luyện M0 (nếu chưa có checkpoint khóa) và xuất báo cáo đánh giá BEFORE."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    # Đường dẫn lưu trữ cố định của trọng số mốc M0
    m0_ckpt_target = ROOT_DIR / "checkpoints" / "M0_baseline_best.pt"
    m0_ckpt_target.parent.mkdir(parents=True, exist_ok=True)

    # Chỉ huấn luyện lại nếu chưa có file M0_baseline_best.pt đã khóa
    if not m0_ckpt_target.exists():
        print(f"=== Stage 2: Training Baseline M0 from {PRETRAINED_WEIGHTS} ===")
        model = YOLO(PRETRAINED_WEIGHTS)
        model.train(
            data=str(CONFIGS_DIR / "m0_baseline.yaml"),
            project=str(RUNS_DIR),
            name="M0_baseline",
            exist_ok=True,
            epochs=M0_EPOCHS,
            patience=8,             # Dừng sớm nếu sau 8 epoch liên tiếp tập Val không cải thiện
            imgsz=IMGSZ,
            batch=BATCH_SIZE,
            workers=WORKERS,
            optimizer="MuSGD",      # Khai báo tường minh MuSGD để không bị chế độ 'auto' ghi đè lr0
            lr0=M0_LR0,
            cos_lr=True,            # Giảm tốc độ học mượt theo hàm Cosine
            close_mosaic=5,         # Tắt ghép ảnh Mosaic ở 5 vòng cuối để ổn định định vị hộp
            amp=True,               # Huấn luyện độ chính xác hỗn hợp FP16 tăng tốc trên RTX 2070
            seed=SEED,
            deterministic=True,
            plots=True,
        )
        trained_best = RUNS_DIR / "M0_baseline" / "weights" / "best.pt"
        assert trained_best.exists(), f"Expected best.pt at {trained_best}"
        shutil.copy2(trained_best, m0_ckpt_target)
        print(f"Locked Baseline Checkpoint M0 -> {m0_ckpt_target}")
    else:
        print(f"Found existing locked Baseline M0 -> {m0_ckpt_target}")

    # Đánh giá toàn diện mô hình gốc M0 trên cả Test-Hard và Test-Normal
    print("=== Running Stage 2 BEFORE Evaluation (M0 on Test-Hard & Test-Normal) ===")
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

    # Lưu kết quả BEFORE ra định dạng JSON phục vụ phân tích điểm yếu ở Bước 2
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
