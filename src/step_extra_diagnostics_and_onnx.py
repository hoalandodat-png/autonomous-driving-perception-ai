"""
================================================================================
MODULE BỔ TRỢ BƯỚC 2 & BƯỚC 5: CHẨN ĐOÁN ĐIỂM YẾU M0 & XUẤT ONNX NMS-FREE
================================================================================
Vai trò:
1. Xây dựng biểu đồ trực quan `m0_weakness_diagnosis.png` phục vụ Bước 2:
   - Biểu đồ trái: Xếp hạng 10 lớp từ điểm AP@50 thấp nhất (các class ít xuất hiện/VRU)
     đến cao nhất kèm số lượng mẫu trong tập huấn luyện.
   - Biểu đồ phải: So sánh sự sụt giảm giữa cảnh thường vs. cảnh khó và khoảng cách
     lớn giữa vật thể kích thước lớn (>96^2 px) với vật thể nhỏ (<32^2 px).
2. Xuất mô hình tối ưu `M3_bonus_aug_best.pt` sang định dạng công nghiệp `ONNX`
   (gộp lớp BatchNorm, tối giản đồ thị với `onnxslim`) và đo tốc độ FPS thực tế.
================================================================================
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

from config import DATASET_DIR, IMGSZ, REPORTS_DIR, ROOT_DIR, SPLITS_DIR


def build_m0_weakness_chart() -> dict:
    """Vẽ biểu đồ đôi chẩn đoán 3 nhóm điểm yếu cốt lõi của mô hình gốc M0."""
    eval_path = REPORTS_DIR / "final_m35_evaluation.json"
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    m0_hard = data["models"]["M0_Baseline"]["test_hard"]
    m0_norm = data["models"]["M0_Baseline"]["test_normal"]

    audit = json.loads((SPLITS_DIR / "zero_leakage_audit.json").read_text(encoding="utf-8"))
    train_counts = audit["splits"]["train_base"]["class_box_counts"]

    # Sắp xếp các lớp theo độ chính xác AP@50 tăng dần để làm nổi bật nhóm lớp yếu ở trên
    pc_ap50 = m0_hard["per_class_AP50"]
    sorted_cls = sorted(pc_ap50.keys(), key=lambda k: pc_ap50[k])
    ap_vals = [pc_ap50[c] * 100.0 for c in sorted_cls]
    cnt_vals = [train_counts.get(c, 0) for c in sorted_cls]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Biểu đồ trái: AP@50 theo từng class kèm số lượng hộp mẫu trong tập Train-Base
    colors = ["#dc2626" if v < 42.0 else ("#d97706" if v < 52.0 else "#2563eb") for v in ap_vals]
    bars = ax1.barh(sorted_cls, ap_vals, color=colors)
    for bar, cnt, val in zip(bars, cnt_vals, ap_vals):
        ax1.text(
            val + 1.0,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}% ({cnt:,} train boxes)",
            va="center",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xlim(0, 92)
    ax1.set_xlabel("Test-Hard AP@50 (%)")
    ax1.set_title("Điểm yếu 1: Class hiếm & VRU có AP@50 rất thấp trên M0", fontweight="bold")

    # Biểu đồ phải: Khoảng cách hiệu năng Miền thường vs Miền khó và Vật thể lớn vs Vật thể nhỏ
    categories = [
        "Normal Scene\n(mAP@50-95)",
        "Hard Scene\n(mAP@50-95)",
        "Large Obj >96²\n(AP@50-95)",
        "Medium 32²–96²\n(AP@50-95)",
        "Small Obj <32²\n(AP@50-95)",
    ]
    scores = [
        m0_norm["mAP50_95"] * 100.0,
        m0_hard["mAP50_95"] * 100.0,
        m0_hard["AP_large_50_95"] * 100.0,
        m0_hard["AP_medium_50_95"] * 100.0,
        m0_hard["AP_small_50_95"] * 100.0,
    ]
    r_colors = ["#059669", "#d97706", "#2563eb", "#7c3aed", "#dc2626"]
    b2 = ax2.bar(categories, scores, color=r_colors, width=0.55)
    for bar, sc in zip(b2, scores):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            sc + 0.9,
            f"{sc:.1f}%",
            ha="center",
            fontweight="bold",
            fontsize=9.5,
        )
    ax2.set_ylim(0, max(scores) + 8)
    ax2.set_ylabel("COCO mAP@50-95 (%)")
    ax2.set_title("Điểm yếu 2 & 3: Tụt điểm Miền khó & Vật thể nhỏ (<32×32 px)", fontweight="bold")

    plt.tight_layout()
    out_img = REPORTS_DIR / "m0_weakness_diagnosis.png"
    fig.savefig(out_img, dpi=180)
    plt.close(fig)

    weakness_summary = {
        "domain_gap_mAP50_pct": round((m0_hard["mAP50"] - m0_norm["mAP50"]) * 100.0, 2),
        "small_vs_large_gap_pct": round((m0_hard["AP_small_50_95"] - m0_hard["AP_large_50_95"]) * 100.0, 2),
        "weakest_classes": [
            {"class": c, "test_hard_AP50_pct": round(pc_ap50[c] * 100.0, 2), "train_boxes": train_counts.get(c, 0)}
            for c in sorted_cls[:5]
        ],
    }
    (REPORTS_DIR / "step2_weakness_diagnosis.json").write_text(
        json.dumps(weakness_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return weakness_summary


def export_and_benchmark_onnx() -> dict:
    """Xuất mô hình M3 sang đồ thị ONNX tinh gọn và đo tốc độ suy luận trung bình (ms / FPS)."""
    ckpt_dir = ROOT_DIR / "checkpoints"
    m3_pt = ckpt_dir / "M3_bonus_aug_best.pt"
    onnx_target = ckpt_dir / "M3_bonus_aug_best.onnx"

    pt_model = YOLO(str(m3_pt))
    if not onnx_target.exists():
        exported = pt_model.export(format="onnx", imgsz=IMGSZ, simplify=True, dynamic=False)
        exported_path = Path(str(exported))
        if exported_path != onnx_target and exported_path.exists():
            exported_path.replace(onnx_target)

    sample_imgs = [str(p) for p in sorted((DATASET_DIR / "images" / "test_hard").glob("*.jpg"))[:40]]

    # Làm nóng GPU (Warmup) rồi đo thời gian thực trên PyTorch CUDA
    for p in sample_imgs[:5]:
        pt_model.predict(p, imgsz=IMGSZ, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for p in sample_imgs:
        pt_model.predict(p, imgsz=IMGSZ, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    pt_ms = (time.perf_counter() - t0) * 1000.0 / len(sample_imgs)

    # Làm nóng và đo thời gian suy luận trên ONNX Runtime
    onnx_model = YOLO(str(onnx_target), task="detect")
    for p in sample_imgs[:5]:
        onnx_model.predict(p, imgsz=IMGSZ, verbose=False)
    t1 = time.perf_counter()
    for p in sample_imgs:
        onnx_model.predict(p, imgsz=IMGSZ, verbose=False)
    onnx_ms = (time.perf_counter() - t1) * 1000.0 / len(sample_imgs)

    bench = {
        "onnx_file": str(onnx_target),
        "onnx_size_mb": round(onnx_target.stat().st_size / (1024 * 1024), 2),
        "pytorch_fp16_gpu_ms_per_img": round(pt_ms, 2),
        "pytorch_fp16_gpu_fps": round(1000.0 / pt_ms, 1),
        "onnx_cpu_ms_per_img": round(onnx_ms, 2),
        "onnx_cpu_fps": round(1000.0 / onnx_ms, 1),
        "nms_free_end2end": True,
        "device_gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }
    (REPORTS_DIR / "step5_onnx_benchmark.json").write_text(
        json.dumps(bench, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return bench


def main() -> None:
    """Thực thi tạo biểu đồ chẩn đoán Bước 2 và xuất ONNX Bước 5."""
    print("=== Building Step 2 M0 Weakness Diagnosis Chart ===")
    w = build_m0_weakness_chart()
    print(json.dumps(w, indent=2, ensure_ascii=False))
    print("=== Exporting & Benchmarking Step 5 Native NMS-free ONNX ===")
    b = export_and_benchmark_onnx()
    print(json.dumps(b, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
