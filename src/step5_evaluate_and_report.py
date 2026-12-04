"""
================================================================================
GIAI ĐOẠN 5: ĐÁNH GIÁ TỔNG HỢP SAU TỐI ƯU (AFTER), KIỂM ĐỊNH GIẢ THUYẾT (H1–H3)
             & PHÂN TÍCH LỖI TRỰC QUAN TRƯỚC VS. SAU
================================================================================
Vai trò của module:
1. Đo lường đồng loạt cả 6 mô hình (`M0`, `M_rand`, `M_rand_replay`, `M1`, `M2`, `M3`)
   trên cùng bộ kiểm thử đóng băng `Test-Hard (1.000)` và `Test-Normal (1.000)`.
2. Xuất bảng tổng hợp `final_ablation_metrics.csv` kèm độ lệch chống quên bài cũ
   (`Forgetting_Delta_Normal_mAP50_95`).
3. Vẽ 3 biểu đồ khoa học chất lượng cao:
   - `ablation_bar_chart.png`      : So sánh mAP@50, Recall, AP_small và điểm Normal.
   - `stability_vs_plasticity.png` : Biểu đồ kiểm chứng không xảy ra Catastrophic Forgetting.
   - `per_class_ap50_delta.png`    : Độ chênh lệch AP@50 của từng lớp giữa M2 và M0.
4. Đối chiếu từng ảnh giữa M0 và M2 trên `Test-Hard` để đếm chính xác số vật thể bị sót
   được cứu sống (`FN -> TP`) và kết xuất ảnh ghép 6 ca tiêu biểu `before_vs_after_rescued_cases.jpg`.
================================================================================
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO

from config import (
    CLASSES,
    CONFIGS_DIR,
    DATASET_DIR,
    IMGSZ,
    REPORTS_DIR,
    ROOT_DIR,
    SPLITS_DIR,
)
from utils_eval import evaluate_checkpoint_full

# Danh sách toàn bộ 6 mô hình đưa lên bàn cân đánh giá công bằng ở Giai đoạn 5
MODEL_SPECS = [
    ("M0_Baseline", "M0_baseline_best.pt"),
    ("M_rand", "M_rand_best.pt"),
    ("M_rand_replay", "M_rand_replay_best.pt"),
    ("M1_Hard_Only", "M1_hard_only_best.pt"),
    ("M2_Hard_Replay", "M2_hard_replay_best.pt"),
    ("M3_Bonus_Aug", "M3_bonus_aug_best.pt"),
]


def render_charts(df: pd.DataFrame, all_res: dict[str, Any]) -> None:
    """Vẽ bộ 3 biểu đồ trực quan phục vụ báo cáo khóa luận và giao diện Dashboard."""
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Biểu đồ cột nhóm: Đối chiếu hiệu năng miền khó & độ giữ vững miền thường
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df))
    w = 0.20
    ax.bar(x - 1.5 * w, df["Hard_mAP50"] * 100, w, label="Test-Hard mAP@50 (%)", color="#2563eb")
    ax.bar(x - 0.5 * w, df["Hard_Recall"] * 100, w, label="Test-Hard Recall (%)", color="#16a34a")
    ax.bar(x + 0.5 * w, df["Hard_AP_small50"] * 100, w, label="Test-Hard AP_small@50 (%)", color="#d97706")
    ax.bar(x + 1.5 * w, df["Normal_mAP50"] * 100, w, label="Test-Normal mAP@50 (No-Forgetting) (%)", color="#7c3aed")

    ax.set_xticks(x)
    ax.set_xticklabels(df["Model"], rotation=15, fontweight="bold")
    ax.set_ylabel("Score (%)")
    ax.set_title("M35 Ablation Benchmark: Hard-Domain Gains vs. Normal-Domain Retention (YOLO26s on BDD100K)", fontweight="bold")
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "ablation_bar_chart.png", dpi=180)
    plt.close(fig)

    # 2. Biểu đồ phân tán 2 chiều: Độ dẻo học miền mới (Plasticity) vs. Độ bền nhớ bài cũ (Stability)
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#64748b", "#94a3b8", "#0ea5e9", "#ef4444", "#10b981", "#f59e0b"]
    for idx, row in df.iterrows():
        c = colors[idx % len(colors)]
        ax.scatter(row["Normal_mAP50_95"] * 100, row["Hard_mAP50_95"] * 100, s=180, color=c, edgecolors="black", zorder=4)
        ax.annotate(
            row["Model"],
            (row["Normal_mAP50_95"] * 100, row["Hard_mAP50_95"] * 100),
            xytext=(8, 6),
            textcoords="offset points",
            fontweight="bold",
        )
    m0_norm = float(df.loc[df["Model"] == "M0_Baseline", "Normal_mAP50_95"].iloc[0]) * 100
    m0_hard = float(df.loc[df["Model"] == "M0_Baseline", "Hard_mAP50_95"].iloc[0]) * 100
    ax.axvline(m0_norm, linestyle="--", color="#ef4444", alpha=0.6, label="M0 Normal Baseline (Forgetting Threshold)")
    ax.axhline(m0_hard, linestyle=":", color="#2563eb", alpha=0.6, label="M0 Hard Baseline")
    ax.set_xlabel("Stability: Test-Normal mAP@50-95 (%) -> Higher = Less Forgetting")
    ax.set_ylabel("Plasticity: Test-Hard mAP@50-95 (%) -> Higher = Better Hard Detection")
    ax.set_title("Plasticity–Stability Trade-off (Catastrophic Forgetting Check)", fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(REPORTS_DIR / "stability_vs_plasticity.png", dpi=180)
    plt.close(fig)

    # 3. Biểu đồ thanh ngang: Độ cải thiện AP@50 từng lớp trên Test-Hard (M2 trừ M0)
    if "M0_Baseline" in all_res and "M2_Hard_Replay" in all_res:
        m0_pc = all_res["M0_Baseline"]["test_hard"]["per_class_AP50"]
        m2_pc = all_res["M2_Hard_Replay"]["test_hard"]["per_class_AP50"]
        common_cls = [c for c in CLASSES if c in m0_pc and c in m2_pc]
        deltas = [(m2_pc[c] - m0_pc[c]) * 100.0 for c in common_cls]

        fig, ax = plt.subplots(figsize=(10, 5))
        bar_colors = ["#10b981" if d >= 0 else "#ef4444" for d in deltas]
        ax.barh(common_cls, deltas, color=bar_colors)
        ax.axvline(0.0, color="black", linewidth=1)
        ax.set_xlabel("AP@50 Improvement: M2 (Hard+Replay) minus M0 (percentage points)")
        ax.set_title("Per-Class Test-Hard AP@50 Gain (M2 vs. M0 Baseline)", fontweight="bold")
        plt.tight_layout()
        fig.savefig(REPORTS_DIR / "per_class_ap50_delta.png", dpi=180)
        plt.close(fig)


def render_before_after_rescued_gallery(
    m0_ckpt: Path,
    m2_ckpt: Path,
    m0_per_img: dict[str, Any],
    m2_per_img: dict[str, Any],
) -> dict[str, Any]:
    """Đếm số vật thể cứu sống (FN -> TP) trên từng ảnh Test-Hard và ghép ảnh trực quan 6 ca tiêu biểu nhất."""
    rescued_rank = []
    total_fn_before = 0
    total_fn_after = 0
    total_fp_before = 0
    total_fp_after = 0
    improved_images = 0

    for fname, b_stat in m0_per_img.items():
        a_stat = m2_per_img.get(fname)
        if not a_stat:
            continue
        total_fn_before += b_stat["fn"]
        total_fn_after += a_stat["fn"]
        total_fp_before += b_stat["fp"]
        total_fp_after += a_stat["fp"]

        rescued_tp = a_stat["tp"] - b_stat["tp"]
        reduced_fp = b_stat["fp"] - a_stat["fp"]
        if rescued_tp > 0 or reduced_fp > 0:
            improved_images += 1
        rescued_rank.append((rescued_tp * 2 + reduced_fp, rescued_tp, reduced_fp, fname))

    rescued_rank.sort(reverse=True)
    top_cases = [item[3] for item in rescued_rank[:6]]

    m0_model = YOLO(str(m0_ckpt))
    m2_model = YOLO(str(m2_ckpt))
    hard_img_dir = DATASET_DIR / "images" / "test_hard"

    rows_vis = []
    for fname in top_cases:
        p = hard_img_dir / fname
        if not p.exists():
            continue
        r0 = m0_model.predict(str(p), imgsz=IMGSZ, conf=0.25, verbose=False)[0]
        r2 = m2_model.predict(str(p), imgsz=IMGSZ, conf=0.25, verbose=False)[0]
        im0 = cv2.resize(r0.plot(line_width=2, font_size=10), (640, 360))
        im2 = cv2.resize(r2.plot(line_width=2, font_size=10), (640, 360))

        b_s = m0_per_img[fname]
        a_s = m2_per_img[fname]
        cv2.putText(
            im0,
            f"BEFORE (M0) | TP={b_s['tp']}/{b_s['gt']} FP={b_s['fp']}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 0, 255),
            2,
        )
        cv2.putText(
            im2,
            f"AFTER (M2 Hard+Replay) | TP={a_s['tp']}/{a_s['gt']} FP={a_s['fp']}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 0),
            2,
        )
        rows_vis.append(np.hstack([im0, im2]))

    if rows_vis:
        gallery = np.vstack(rows_vis)
        cv2.imwrite(str(REPORTS_DIR / "before_vs_after_rescued_cases.jpg"), gallery)

    return {
        "test_hard_images_improved": improved_images,
        "total_fn_before_M0": total_fn_before,
        "total_fn_after_M2": total_fn_after,
        "net_objects_rescued_FN_to_TP": total_fn_before - total_fn_after,
        "total_fp_before_M0": total_fp_before,
        "total_fp_after_M2": total_fp_after,
        "net_fp_change": total_fp_after - total_fp_before,
        "top_rescued_filenames": top_cases,
    }


def main() -> None:
    """Thực thi Giai đoạn 5: Đánh giá toàn bộ 6 mô hình, vẽ biểu đồ và lưu báo cáo cuối cùng."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT_DIR / "checkpoints"

    all_results: dict[str, Any] = {}
    table_rows: list[dict[str, Any]] = []

    for label, ckpt_name in MODEL_SPECS:
        w_path = ckpt_dir / ckpt_name
        if not w_path.exists():
            print(f"[Skip] {label}: checkpoint {w_path} not found.")
            continue

        print(f"=== Stage 5 Evaluating {label} on Frozen Test-Hard & Test-Normal ===")
        hard_res = evaluate_checkpoint_full(
            weights_path=w_path,
            yaml_path=CONFIGS_DIR / "eval_test_hard.yaml",
            split_meta_path=SPLITS_DIR / "test_hard_meta.json",
            img_dir=DATASET_DIR / "images" / "test_hard",
            tag=f"{label}_TestHard",
            save_preds_path=REPORTS_DIR / f"per_image_{label}_test_hard.json",
        )
        norm_res = evaluate_checkpoint_full(
            weights_path=w_path,
            yaml_path=CONFIGS_DIR / "eval_test_normal.yaml",
            split_meta_path=SPLITS_DIR / "test_normal_meta.json",
            img_dir=DATASET_DIR / "images" / "test_normal",
            tag=f"{label}_TestNormal",
            save_preds_path=REPORTS_DIR / f"per_image_{label}_test_normal.json",
        )
        all_results[label] = {"test_hard": hard_res, "test_normal": norm_res}

        table_rows.append({
            "Model": label,
            "Hard_mAP50": hard_res["mAP50"],
            "Hard_mAP50_95": hard_res["mAP50_95"],
            "Hard_Recall": hard_res["Recall"],
            "Hard_Precision": hard_res["Precision"],
            "Hard_AP_small50": hard_res["AP_small_50"],
            "Hard_AP_small50_95": hard_res["AP_small_50_95"],
            "Hard_Night_mAP50": hard_res["Night_mAP50"],
            "Hard_VRU_mAP50": hard_res["VRU_mAP50"],
            "Hard_VRU_Recall_op": hard_res["operational_conf025"]["VRU_Recall"],
            "Normal_mAP50": norm_res["mAP50"],
            "Normal_mAP50_95": norm_res["mAP50_95"],
            "Normal_Recall": norm_res["Recall"],
        })

    df = pd.DataFrame(table_rows)
    m0_norm_map = float(df.loc[df["Model"] == "M0_Baseline", "Normal_mAP50_95"].iloc[0])
    df["Forgetting_Delta_Normal_mAP50_95"] = (df["Normal_mAP50_95"] - m0_norm_map).round(4)

    csv_path = REPORTS_DIR / "final_ablation_metrics.csv"
    df.to_csv(csv_path, index=False)

    render_charts(df, all_results)

    m0_pi = json.loads((REPORTS_DIR / "per_image_M0_Baseline_test_hard.json").read_text(encoding="utf-8"))
    m2_pi = json.loads((REPORTS_DIR / "per_image_M2_Hard_Replay_test_hard.json").read_text(encoding="utf-8"))
    err_analysis = render_before_after_rescued_gallery(
        m0_ckpt=ckpt_dir / "M0_baseline_best.pt",
        m2_ckpt=ckpt_dir / "M2_hard_replay_best.pt",
        m0_per_img=m0_pi,
        m2_per_img=m2_pi,
    )

    # Đối chiếu tự động 3 giả thuyết nghiên cứu cốt lõi H1, H2, H3
    m0_h = all_results["M0_Baseline"]["test_hard"]
    m2_h = all_results["M2_Hard_Replay"]["test_hard"]
    mr_h = all_results["M_rand"]["test_hard"]
    mrr_h = all_results["M_rand_replay"]["test_hard"]
    m0_n = all_results["M0_Baseline"]["test_normal"]
    m2_n = all_results["M2_Hard_Replay"]["test_normal"]

    hypotheses = {
        "H1_Hard_Set_Gain_M2_vs_M0": {
            "passed": bool(m2_h["mAP50_95"] > m0_h["mAP50_95"] and m2_h["Recall"] > m0_h["Recall"]),
            "delta_mAP50": round(m2_h["mAP50"] - m0_h["mAP50"], 4),
            "delta_mAP50_95": round(m2_h["mAP50_95"] - m0_h["mAP50_95"], 4),
            "delta_Recall": round(m2_h["Recall"] - m0_h["Recall"], 4),
            "delta_AP_small_50": round(m2_h["AP_small_50"] - m0_h["AP_small_50"], 4),
        },
        "H2_Hard_Mining_Beats_Random_Control": {
            "passed_vs_M_rand": bool(m2_h["mAP50_95"] > mr_h["mAP50_95"]),
            "passed_vs_M_rand_replay_fair": bool(m2_h["mAP50_95"] > mrr_h["mAP50_95"]),
            "delta_vs_M_rand_mAP50_95": round(m2_h["mAP50_95"] - mr_h["mAP50_95"], 4),
            "delta_vs_M_rand_replay_mAP50_95": round(m2_h["mAP50_95"] - mrr_h["mAP50_95"], 4),
        },
        "H3_No_Catastrophic_Forgetting_TestNormal": {
            "passed": bool((m2_n["mAP50_95"] - m0_n["mAP50_95"]) >= -0.005),
            "delta_Normal_mAP50": round(m2_n["mAP50"] - m0_n["mAP50"], 4),
            "delta_Normal_mAP50_95": round(m2_n["mAP50_95"] - m0_n["mAP50_95"], 4),
        },
    }

    master_payload = {
        "hypotheses_verification": hypotheses,
        "error_analysis_M0_vs_M2": err_analysis,
        "models": all_results,
    }
    (REPORTS_DIR / "final_m35_evaluation.json").write_text(
        json.dumps(master_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== STAGE 5 FINAL ABLATION TABLE ===")
    print(df.to_string(index=False))
    print("\n=== HYPOTHESES VERIFICATION ===")
    print(json.dumps(hypotheses, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
