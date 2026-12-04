"""
================================================================================
TRÌNH ĐIỀU PHỐI TỔNG THỂ 5 GIAI ĐOẠN (MASTER PIPELINE ORCHESTRATOR) — M35
================================================================================
Vai trò:
- Chạy tuần tự từ Giai đoạn 1 đến Giai đoạn 5 chỉ với một lệnh duy nhất.
- Tự động bật chế độ mã hóa UTF-8 (PYTHONUTF8=1) trên Windows để xử lý an toàn
  đường dẫn thư mục có dấu tiếng Việt (ví dụ: F:\\ĐỀ TÀI).
- Vì từng giai đoạn con đều có cơ chế kiểm tra checkpoint đã tồn tại, trình điều
  phối này hoàn toàn an toàn khi chạy lại (tự động bỏ qua bước đã hoàn thành).
================================================================================
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

# Bắt buộc kích hoạt UTF-8 cho toàn bộ tiến trình con trên hệ điều hành Windows
os.environ["PYTHONUTF8"] = "1"

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"

# Danh sách 5 giai đoạn tuần tự của Pipeline M35
STAGES = [
    ("Stage 1: Data Preparation & 5-Way Zero-Leakage Split (12,000 BDD100K images)", SRC_DIR / "step1_prepare_bdd100k.py"),
    ("Stage 2: Baseline M0 Training (YOLO26s) & BEFORE Evaluation", SRC_DIR / "step2_train_m0.py"),
    ("Stage 3: Hard Example Mining, Hardness Scoring & CVAT Noise QC", SRC_DIR / "step3_hard_mining_qc.py"),
    ("Stage 4: Controlled Fine-Tuning & Fair Ablation (M_rand, M_rand_replay, M1, M2, M3)", SRC_DIR / "step4_finetune_ablation.py"),
    ("Stage 5: Final AFTER Evaluation, Hypothesis Testing & Visual Error Analysis", SRC_DIR / "step5_evaluate_and_report.py"),
]


def main() -> None:
    """Thực thi lần lượt từng script giai đoạn và ghi nhận thời gian hoàn thành."""
    t0 = time.time()
    for title, script in STAGES:
        print("\n" + "=" * 80)
        print(f"RUNNING {title}")
        print("=" * 80, flush=True)
        s0 = time.time()
        # Gọi đúng Python interpreter của môi trường ảo hiện hành (.venv)
        subprocess.run([sys.executable, str(script)], check=True, cwd=str(ROOT_DIR))
        print(f"Finished {script.name} in {(time.time() - s0)/60.0:.2f} minutes.", flush=True)
    print(f"\nALL 5 STAGES OF PIPELINE M35 COMPLETED IN {(time.time() - t0)/60.0:.2f} MINUTES!", flush=True)


if __name__ == "__main__":
    main()
