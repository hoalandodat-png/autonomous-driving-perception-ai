"""
Bộ máy Tiến hóa Mô hình Hàng ngày (Daily Continual Data Flywheel — Champion vs. Challenger).

Vai trò của module:
1. Quản lý kho 61.000 ảnh BDD100K chưa khai thác với kỷ luật Zero Data Leakage tuyệt đối
   (không trùng `file_name`, không trùng `ride_prefix`, không bao giờ chạm vào `Test-Hard` / `Test-Normal`).
2. Hỗ trợ 3 chế độ nâng cấp liên tục theo từng ngày:
   - `rare_tail`     (Ngày 1): Quét gom toàn bộ ảnh chứa lớp cực hiếm `train` (tàu hỏa) + ca khó VRU
                               (`bike`, `rider`, `motor`), nhân bản tăng cường có mục tiêu để xóa điểm 0%.
   - `hires_960`     (Ngày 2): Nâng độ phân giải huấn luyện & suy luận lên `imgsz = 960` (`batch = 8`),
                               tăng 2.25 lần mật độ điểm ảnh cho vật thể nhỏ ở xa.
   - `active_mining` (Ngày 3+): Tự động rút lô ảnh mới mỗi ngày từ 61.000 ảnh còn lại, dùng Champion hiện tại
                               chấm điểm `Hardness + Entropy`, lọc ca khó trộn với Dynamic Replay Buffer.
3. Cổng Thăng hạng Tự động (Automated Promotion Gate trên tập `Val` 1.000 ảnh):
   Chỉ thăng hạng Challenger lên làm Champion mới nếu điểm trên `Val` cải thiện mà không gây suy thoái,
   sau đó tự động xuất tệp `Champion_current.onnx` và ghi sổ lịch sử `daily_evolution_log.csv`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import albumentations as A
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
    RARE_CLASS_IDS,
    REPORTS_DIR,
    ROOT_DIR,
    RUNS_DIR,
    SEED,
    SPLITS_DIR,
    VRU_CLASS_IDS,
    WORKERS,
)
from step1_prepare_bdd100k import load_raw_metadata, materialize_split
from utils_eval import compute_iou_matrix, evaluate_checkpoint_full

REGISTRY_DIR = ROOT_DIR / "artifacts_m35" / "daily_registry"
STATE_PATH = REGISTRY_DIR / "evolution_state.json"
LOG_CSV_PATH = REGISTRY_DIR / "daily_evolution_log.csv"
CURVE_PNG_PATH = REGISTRY_DIR / "daily_evolution_curve.png"


def init_registry_if_needed() -> dict[str, Any]:
    """Khởi tạo sổ theo dõi tiến hóa hàng ngày từ kết quả Vòng 1 (M0 -> M3) nếu chưa tồn tại."""
    REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT_DIR / "checkpoints"
    champ_pt = ckpt_dir / "Champion_current.pt"
    champ_onnx = ckpt_dir / "Champion_current.onnx"

    if STATE_PATH.exists() and LOG_CSV_PATH.exists() and champ_pt.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))

    eval_json = json.loads((REPORTS_DIR / "final_m35_evaluation.json").read_text(encoding="utf-8"))
    tb = json.loads((SPLITS_DIR / "train_base_meta.json").read_text(encoding="utf-8"))
    mp = json.loads((SPLITS_DIR / "mining_pool_meta.json").read_text(encoding="utf-8"))

    used_files = sorted({r["file_name"] for r in tb + mp})
    used_prefixes = sorted({r["ride_prefix"] for r in tb + mp})

    m3_pt = ckpt_dir / "M3_bonus_aug_best.pt"
    shutil.copy2(m3_pt, champ_pt)
    m3_onnx = ckpt_dir / "M3_bonus_aug_best.onnx"
    if m3_onnx.exists():
        shutil.copy2(m3_onnx, champ_onnx)

    # Ghi 2 mốc lịch sử nền (Day -1: M0_Baseline và Day 0: M3_Bonus_Aug)
    seed_rows = []
    for day_idx, m_key, label in [(-1, "M0_Baseline", "Day 0.0 - M0 Baseline"), (0, "M3_Bonus_Aug", "Day 0.5 - M3 Round1")]:
        mh = eval_json["models"][m_key]["test_hard"]
        mn = eval_json["models"][m_key]["test_normal"]
        seed_rows.append({
            "day": day_idx,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "model_tag": m_key,
            "stage_label": label,
            "imgsz": 640,
            "promoted": True,
            "hard_mAP50": mh["mAP50"],
            "hard_mAP50_95": mh["mAP50_95"],
            "hard_Recall": mh["Recall"],
            "hard_AP_small50": mh["AP_small_50"],
            "hard_AP_small50_95": mh["AP_small_50_95"],
            "hard_Night_mAP50": mh["Night_mAP50"],
            "hard_train_cls_AP50": mh["per_class_AP50"].get("train", 0.0),
            "hard_bike_AP50": mh["per_class_AP50"].get("bike", 0.0),
            "hard_rider_AP50": mh["per_class_AP50"].get("rider", 0.0),
            "hard_motor_AP50": mh["per_class_AP50"].get("motor", 0.0),
            "normal_mAP50": mn["mAP50"],
            "normal_mAP50_95": mn["mAP50_95"],
        })
    pd.DataFrame(seed_rows).to_csv(LOG_CSV_PATH, index=False)

    # Đo điểm Val chuẩn cho Champion khởi đầu (M3)
    val_yaml = CONFIGS_DIR / "eval_val_gate.yaml"
    if not val_yaml.exists():
        names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
        val_yaml.write_text(
            f"train: {(SPLITS_DIR / 'train_base.txt').as_posix()}\n"
            f"val: {(SPLITS_DIR / 'val.txt').as_posix()}\n"
            f"test: {(SPLITS_DIR / 'val.txt').as_posix()}\n\n"
            f"nc: {len(CLASSES)}\nnames:\n{names_block}\n",
            encoding="utf-8",
        )
    m3_val_res = YOLO(str(champ_pt)).val(
        data=str(val_yaml), split="val", imgsz=640, batch=16, workers=WORKERS, conf=0.001, verbose=False, plots=False
    )
    champ_val_fit = round(0.1 * float(m3_val_res.box.map50) + 0.9 * float(m3_val_res.box.map), 5)

    state = {
        "current_day": 0,
        "champion_tag": "M3_Bonus_Aug",
        "champion_weights": str(champ_pt),
        "champion_imgsz": 640,
        "champion_val_fitness": champ_val_fit,
        "champion_val_mAP50": round(float(m3_val_res.box.map50), 4),
        "champion_val_mAP50_95": round(float(m3_val_res.box.map), 4),
        "used_train_files": used_files,
        "used_ride_prefixes": used_prefixes,
    }
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    return state


def compute_hardness_and_entropy(
    champ_weights: Path,
    champ_imgsz: int,
    records: list[dict[str, Any]],
    img_dir: Path,
) -> list[dict[str, Any]]:
    """Chấm điểm kết hợp Độ khó (Hardness Score) + Độ bất định dự đoán (Shannon Entropy) bằng Champion."""
    model = YOLO(str(champ_weights))
    img_paths = [str(img_dir / r["file_name"]) for r in records]
    preds_map: dict[str, dict[str, np.ndarray]] = {}
    chunk = 96
    pred_batch = 8 if champ_imgsz > 640 else 32
    for s in range(0, len(img_paths), chunk):
        res_list = model.predict(
            source=img_paths[s : s + chunk], imgsz=champ_imgsz, conf=0.15, batch=pred_batch, verbose=False
        )
        for r in res_list:
            fname = Path(r.path).name
            if r.boxes is not None and len(r.boxes) > 0:
                preds_map[fname] = {
                    "boxes": r.boxes.xyxy.cpu().numpy().astype(np.float32),
                    "conf": r.boxes.conf.cpu().numpy().astype(np.float32),
                    "cls": r.boxes.cls.cpu().numpy().astype(np.int32),
                }
            else:
                preds_map[fname] = {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "conf": np.zeros((0,), dtype=np.float32),
                    "cls": np.zeros((0,), dtype=np.int32),
                }

    scored = []
    for rec in records:
        p = preds_map[rec["file_name"]]
        pboxes, pconfs, pcls = p["boxes"], p["conf"], p["cls"]
        order = np.argsort(-pconfs)
        pboxes, pconfs, pcls = pboxes[order], pconfs[order], pcls[order]

        # Tính độ bất định dự đoán (Binary Entropy cao nhất quanh ngưỡng nhập nhằng conf ~ 0.35 - 0.55)
        entropy_sum = 0.0
        for c_val in pconfs:
            cp = min(0.99, max(0.01, float(c_val)))
            entropy_sum += -(cp * math.log2(cp) + (1.0 - cp) * math.log2(1.0 - cp))

        gboxes = np.array([[b["bbox_xywh"][0], b["bbox_xywh"][1], b["bbox_xywh"][0] + b["bbox_xywh"][2], b["bbox_xywh"][1] + b["bbox_xywh"][3]] for b in rec["boxes"]], dtype=np.float32)
        gcls = np.array([b["cid"] for b in rec["boxes"]], dtype=np.int32)
        g_matched = np.zeros(len(gboxes), dtype=bool)
        ious = compute_iou_matrix(pboxes, gboxes) if (len(pboxes) > 0 and len(gboxes) > 0) else np.zeros((len(pboxes), len(gboxes)))

        n_fp = 0
        for pi in range(len(pboxes)):
            if pconfs[pi] < 0.25:
                continue
            best_g = -1
            best_iou = 0.50
            for gi in range(len(gboxes)):
                if not g_matched[gi] and pcls[pi] == gcls[gi] and ious[pi, gi] >= best_iou:
                    best_iou = float(ious[pi, gi])
                    best_g = gi
            if best_g >= 0:
                g_matched[best_g] = True
            elif pconfs[pi] >= 0.60 and (float(ious[pi].max()) if len(gboxes) else 0.0) < 0.25:
                n_fp += 1

        n_fn = sum(1 for gi in range(len(gboxes)) if not g_matched[gi])
        n_fn_crit = sum(
            1 for gi, b in enumerate(rec["boxes"])
            if not g_matched[gi] and (b["cid"] in VRU_CLASS_IDS or b["cid"] in RARE_CLASS_IDS or b["small"])
        )
        has_train_bonus = 6.0 if 5 in rec["classes"] else 0.0
        score = (1.5 * n_fn + 2.8 * n_fn_crit + min(2.5, float(n_fp)) + 0.35 * min(8.0, entropy_sum)) / float(max(len(gboxes), 1) + 2) + has_train_bonus

        item = dict(rec)
        item["flywheel_score"] = round(float(score), 5)
        scored.append(item)

    scored.sort(key=lambda x: x["flywheel_score"], reverse=True)
    return scored


def generate_rare_tail_aug(
    rare_records: list[dict[str, Any]],
    src_img_dir: Path,
    src_lbl_dir: Path,
    out_tag: str,
    rng: random.Random,
) -> list[str]:
    """Nhân bản tăng cường có kiểm soát cho lớp tàu hỏa ('train') và xe 2 bánh hiếm trong điều kiện khắc nghiệt."""
    aug_img_dir = DATASET_DIR / "images" / out_tag
    aug_lbl_dir = DATASET_DIR / "labels" / out_tag
    aug_img_dir.mkdir(parents=True, exist_ok=True)
    aug_lbl_dir.mkdir(parents=True, exist_ok=True)

    transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=(-0.25, 0.20), contrast_limit=(-0.15, 0.20), p=1.0),
            A.RandomFog(fog_coef_range=(0.08, 0.22), alpha_coef=0.08, p=1.0),
            A.RandomRain(brightness_coefficient=0.88, drop_width=1, blur_value=3, p=1.0),
        ], p=0.85),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.35))

    created_paths: list[str] = []
    for rec in rare_records:
        fname = rec["file_name"]
        im_p = src_img_dir / fname
        lb_p = src_lbl_dir / (Path(fname).stem + ".txt")
        if not im_p.exists() or not lb_p.exists():
            continue
        im = cv2.imread(str(im_p))
        if im is None:
            continue
        bboxes = []
        cls_ids = []
        for ln in lb_p.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) == 5:
                cls_ids.append(int(parts[0]))
                cx, cy, bw, bh = [float(v) for v in parts[1:]]
                # Đảm bảo tọa độ nằm chặt trong khoảng hợp lệ của Albumentations (0, 1]
                bw = min(bw, 2.0 * min(cx, 1.0 - cx))
                bh = min(bh, 2.0 * min(cy, 1.0 - cy))
                if bw > 1e-4 and bh > 1e-4:
                    bboxes.append([cx, cy, bw, bh])
                else:
                    cls_ids.pop()
        if not bboxes:
            continue

        # Nhân 2 bản tăng cường cho ảnh chứa tàu hỏa (class 5), 1 bản cho ảnh VRU hiếm
        n_copies = 2 if (5 in cls_ids) else 1
        im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        for k in range(n_copies):
            try:
                res = transform(image=im_rgb, bboxes=bboxes, class_labels=cls_ids)
                if not res["bboxes"]:
                    continue
                out_name = f"aug{k}_{fname}"
                out_im = aug_img_dir / out_name
                out_lb = aug_lbl_dir / f"aug{k}_{Path(fname).stem}.txt"
                cv2.imwrite(str(out_im), cv2.cvtColor(res["image"], cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                lb_lines = [
                    f"{int(c)} {bx[0]:.6f} {bx[1]:.6f} {bx[2]:.6f} {bx[3]:.6f}"
                    for c, bx in zip(res["class_labels"], res["bboxes"])
                ]
                out_lb.write_text("\n".join(lb_lines) + "\n", encoding="utf-8")
                created_paths.append(out_im.as_posix())
            except Exception:
                continue
    return created_paths


def build_dynamic_replay_paths(rng: random.Random, base_quota: int = 300, hard_r1_quota: int = 200) -> list[str]:
    """Trích xuất Bộ đệm Phát lại Động (Dynamic Replay Buffer) gồm cả ảnh thường (Train-Base) và ca khó Vòng 1."""
    tb = json.loads((SPLITS_DIR / "train_base_meta.json").read_text(encoding="utf-8"))
    h1 = json.loads((SPLITS_DIR / "hard_train_1200_meta.json").read_text(encoding="utf-8"))
    rng.shuffle(tb)
    rng.shuffle(h1)

    tb_rare = [r for r in tb if r["has_rare"]][:70]
    tb_used = {r["file_name"] for r in tb_rare}
    tb_sel = tb_rare + [r for r in tb if r["file_name"] not in tb_used][: max(0, base_quota - len(tb_rare))]
    h1_sel = h1[:hard_r1_quota]

    paths = [(DATASET_DIR / "images" / "train_base" / r["file_name"]).as_posix() for r in tb_sel]
    paths += [(DATASET_DIR / "images" / "mining_pool_qc" / r["file_name"]).as_posix() for r in h1_sel]
    return paths


def plot_evolution_curve() -> None:
    """Vẽ biểu đồ đường theo dõi sự tiến bộ của mô hình qua từng ngày (Day-by-Day Growth Curve)."""
    if not LOG_CSV_PATH.exists():
        return
    df = pd.read_csv(LOG_CSV_PATH)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    x = np.arange(len(df))
    labels = df["stage_label"].tolist()

    ax1.plot(x, df["hard_mAP50"] * 100, marker="o", linewidth=2.5, color="#2563eb", label="Test-Hard mAP@50 (%)")
    ax1.plot(x, df["normal_mAP50"] * 100, marker="s", linewidth=2.2, color="#059669", label="Test-Normal mAP@50 (%)")
    ax1.plot(x, df["hard_Night_mAP50"] * 100, marker="^", linewidth=2.0, linestyle="--", color="#7c3aed", label="Night mAP@50 (%)")
    for xi, val in zip(x, df["hard_mAP50"] * 100):
        ax1.annotate(f"{val:.2f}%", (xi, val), xytext=(0, 8), textcoords="offset points", ha="center", fontweight="bold", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, fontweight="bold")
    ax1.set_ylabel("mAP@50 (%)")
    ax1.set_title("Đường cong Tiến hóa Tổng thể qua Từng Ngày", fontweight="bold")
    ax1.legend(loc="best")

    ax2.plot(x, df["hard_train_cls_AP50"] * 100, marker="D", linewidth=2.4, color="#dc2626", label="Class 'train' (Tàu hỏa) AP@50 (%)")
    ax2.plot(x, df["hard_bike_AP50"] * 100, marker="o", linewidth=2.0, color="#d97706", label="Class 'bike' AP@50 (%)")
    ax2.plot(x, df["hard_AP_small50"] * 100, marker="P", linewidth=2.2, color="#0284c7", label="Vật thể nhỏ AP_small@50 (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=18, fontweight="bold")
    ax2.set_ylabel("AP@50 (%)")
    ax2.set_title("Đột phá trên Lớp Hiếm & Vật thể Nhỏ qua Từng Ngày", fontweight="bold")
    ax2.legend(loc="best")

    plt.tight_layout()
    fig.savefig(CURVE_PNG_PATH, dpi=180)
    plt.close(fig)


def run_evolution_day(mode: str) -> None:
    """Thực thi trọn vẹn 1 chu kỳ nâng cấp hàng ngày: Khai thác -> Huấn luyện Challenger -> Cổng Thăng hạng -> ONNX."""
    state = init_registry_if_needed()
    next_day = int(state["current_day"]) + 1
    rng = random.Random(SEED + next_day * 101)

    champ_pt = Path(state["champion_weights"])
    if not champ_pt.is_absolute():
        champ_pt = ROOT_DIR / champ_pt
    champ_imgsz = int(state["champion_imgsz"])
    used_files = set(state["used_train_files"])
    used_prefixes = set(state["used_ride_prefixes"])

    day_tag = f"M_Day{next_day}_{mode}"
    print(f"\n>>> BẮT ĐẦU CHU KỲ TIẾN HÓA NGÀY {next_day}: {day_tag} (Khởi tạo từ Champion: {state['champion_tag']}) <<<")

    replay_paths = build_dynamic_replay_paths(rng, base_quota=320, hard_r1_quota=220)
    new_used_files: list[str] = []
    new_used_prefixes: list[str] = []

    if mode in {"rare_tail", "active_mining"}:
        all_tr = load_raw_metadata("train")
        rem = [r for r in all_tr if r["file_name"] not in used_files and r["ride_prefix"] not in used_prefixes]
        rng.shuffle(rem)

        if mode == "rare_tail":
            # Gom toàn bộ ảnh chứa tàu hỏa (class 5) + 950 ảnh giàu xe 2 bánh/người lái/đêm từ 61k ảnh còn lại
            train_cls_recs = [r for r in rem if 5 in r["classes"]]
            vru_hard_recs = [
                r for r in rem
                if (5 not in r["classes"]) and ((set(r["classes"]) & {1, 6, 7}) or (r["env_hard"] and r["n_vru"] >= 2))
            ]
            target_stream = train_cls_recs + vru_hard_recs[: max(0, 1100 - len(train_cls_recs))]
            reserve_stream = vru_hard_recs[1100:1400]
        else:
            # Chế độ hàng ngày tự động (Day 3+): Rút lô 1.600 ảnh mới chưa từng thấy để quét Active Mining
            target_stream = rem[:1600]
            reserve_stream = rem[1600:1900]

        split_folder_name = f"day{next_day}_stream"
        ready_stream = materialize_split(split_folder_name, target_stream, reserve_stream)
        new_used_files = [r["file_name"] for r in ready_stream]
        new_used_prefixes = list({r["ride_prefix"] for r in ready_stream})

        scored = compute_hardness_and_entropy(
            champ_weights=champ_pt,
            champ_imgsz=champ_imgsz,
            records=ready_stream,
            img_dir=DATASET_DIR / "images" / split_folder_name,
        )
        # Giữ toàn bộ ảnh có tàu hỏa + Top 750 ca điểm cao nhất
        selected_recs = scored[:880]
        (REGISTRY_DIR / f"day{next_day}_selected_meta.json").write_text(json.dumps(selected_recs, indent=2), encoding="utf-8")

        stream_paths = [(DATASET_DIR / "images" / split_folder_name / r["file_name"]).as_posix() for r in selected_recs]
        rare_focus = [r for r in selected_recs if (5 in r["classes"]) or (set(r["classes"]) & {1, 6, 7})][:260]
        aug_paths = generate_rare_tail_aug(
            rare_records=rare_focus,
            src_img_dir=DATASET_DIR / "images" / split_folder_name,
            src_lbl_dir=DATASET_DIR / "labels" / split_folder_name,
            out_tag=f"day{next_day}_aug",
            rng=rng,
        )
        train_manifest_paths = stream_paths + aug_paths + replay_paths
        target_imgsz = 640 if mode == "rare_tail" else champ_imgsz
        target_batch = 16 if target_imgsz <= 640 else 8
        target_epochs = 14
        target_lr0 = 0.0008
    elif mode == "hires_960":
        # Ngày nâng cấp độ phân giải 960px: Tái sử dụng các ca khó tinh hoa nhất từ Ngày trước + Vòng 1 + Replay
        prev_day_files = sorted(REGISTRY_DIR.glob("day*_selected_meta.json"))
        prev_paths: list[str] = []
        for pf in prev_day_files:
            d_num = pf.stem.split("_")[0]  # e.g. day1
            recs = json.loads(pf.read_text(encoding="utf-8"))
            prev_paths.extend([(DATASET_DIR / "images" / f"{d_num}_stream" / r["file_name"]).as_posix() for r in recs])
            aug_d = DATASET_DIR / "images" / f"{d_num}_aug"
            if aug_d.exists():
                prev_paths.extend([p.as_posix() for p in sorted(aug_d.glob("*.jpg"))])

        train_manifest_paths = prev_paths + replay_paths
        target_imgsz = 960
        target_batch = 8
        target_epochs = 12
        target_lr0 = 0.0006
    else:
        raise ValueError(f"Unsupported evolution mode: {mode}")

    # Lưu manifest & YAML cho Challenger ngày hiện tại
    manifest_txt = SPLITS_DIR / f"ft_{day_tag}.txt"
    manifest_txt.write_text("\n".join(train_manifest_paths) + "\n", encoding="utf-8")
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    day_yaml = CONFIGS_DIR / f"ft_{day_tag}.yaml"
    day_yaml.write_text(
        f"train: {manifest_txt.as_posix()}\n"
        f"val: {(SPLITS_DIR / 'val.txt').as_posix()}\n"
        f"test: {(SPLITS_DIR / 'test_hard.txt').as_posix()}\n\n"
        f"nc: {len(CLASSES)}\nnames:\n{names_block}\n",
        encoding="utf-8",
    )

    challenger_ckpt = ROOT_DIR / "checkpoints" / f"{day_tag}_best.pt"
    if not challenger_ckpt.exists():
        print(f"=== Huấn luyện Challenger {day_tag} (imgsz={target_imgsz}, batch={target_batch}, samples={len(train_manifest_paths)}) ===")
        challenger_model = YOLO(str(champ_pt))
        challenger_model.train(
            data=str(day_yaml),
            project=str(RUNS_DIR),
            name=day_tag,
            exist_ok=True,
            epochs=target_epochs,
            patience=6,
            imgsz=target_imgsz,
            batch=target_batch,
            workers=WORKERS,
            optimizer="MuSGD",
            lr0=target_lr0,
            lrf=0.05,
            warmup_epochs=2.0,
            warmup_bias_lr=0.0,
            cos_lr=True,
            mosaic=0.35,
            close_mosaic=max(5, target_epochs // 2),
            amp=True,
            seed=SEED + next_day,
            deterministic=True,
            plots=True,
        )
        shutil.copy2(RUNS_DIR / day_tag / "weights" / "best.pt", challenger_ckpt)
        # Dọn ngay trọng số trùng lặp và ảnh lô dữ liệu trong runs_m35 để giữ dự án tối ưu, không lưu ảnh dữ liệu thừa
        shutil.rmtree(RUNS_DIR / day_tag / "weights", ignore_errors=True)
        for batch_jpg in (RUNS_DIR / day_tag).glob("*.jpg"):
            batch_jpg.unlink(missing_ok=True)

    # Kiểm tra qua Cổng Thăng hạng Tự động (Promotion Gate) hoàn toàn trên tập Val (1.000 ảnh)
    val_yaml = CONFIGS_DIR / "eval_val_gate.yaml"
    chal_val = YOLO(str(challenger_ckpt)).val(
        data=str(val_yaml),
        split="val",
        imgsz=target_imgsz,
        batch=target_batch,
        workers=WORKERS,
        conf=0.001,
        verbose=False,
        plots=False,
    )
    chal_val_map50 = round(float(chal_val.box.map50), 4)
    chal_val_map95 = round(float(chal_val.box.map), 4)
    chal_val_fit = round(0.1 * chal_val_map50 + 0.9 * chal_val_map95, 5)

    old_fit = float(state["champion_val_fitness"])
    promoted = bool(
        (chal_val_fit >= old_fit - 0.0015 and chal_val_map50 >= float(state["champion_val_mAP50"]))
        or (chal_val_fit > old_fit)
    )

    print(
        f"[PROMOTION GATE ON VAL] Challenger {day_tag}: fit={chal_val_fit:.5f} (mAP50={chal_val_map50:.4f}) "
        f"vs Champion {state['champion_tag']}: fit={old_fit:.5f} => PROMOTED={promoted}"
    )

    # Đo chỉ số theo dõi trên Test-Hard & Test-Normal để ghi vào biểu đồ tiến hóa hàng ngày
    hard_res = evaluate_checkpoint_full(
        weights_path=challenger_ckpt,
        yaml_path=CONFIGS_DIR / "eval_test_hard.yaml",
        split_meta_path=SPLITS_DIR / "test_hard_meta.json",
        img_dir=DATASET_DIR / "images" / "test_hard",
        tag=f"{day_tag}_TestHard",
        eval_imgsz=target_imgsz,
    )
    norm_res = evaluate_checkpoint_full(
        weights_path=challenger_ckpt,
        yaml_path=CONFIGS_DIR / "eval_test_normal.yaml",
        split_meta_path=SPLITS_DIR / "test_normal_meta.json",
        img_dir=DATASET_DIR / "images" / "test_normal",
        tag=f"{day_tag}_TestNormal",
        eval_imgsz=target_imgsz,
    )

    if promoted:
        champ_dest = ROOT_DIR / "checkpoints" / "Champion_current.pt"
        shutil.copy2(challenger_ckpt, champ_dest)
        # Tự động xuất Champion_current.onnx phục vụ ngay cho App Desktop Java & hệ thống biên
        exported_onnx = YOLO(str(champ_dest)).export(format="onnx", imgsz=target_imgsz, simplify=True, dynamic=False)
        exp_p = Path(str(exported_onnx))
        champ_onnx_dest = ROOT_DIR / "checkpoints" / "Champion_current.onnx"
        if exp_p != champ_onnx_dest and exp_p.exists():
            exp_p.replace(champ_onnx_dest)

        state["champion_tag"] = day_tag
        state["champion_weights"] = "checkpoints/Champion_current.pt"
        state["champion_imgsz"] = target_imgsz
        state["champion_val_fitness"] = chal_val_fit
        state["champion_val_mAP50"] = chal_val_map50
        state["champion_val_mAP50_95"] = chal_val_map95

    # Xóa bản sao checkpoint ngày trung gian sau khi đã đánh giá và cập nhật Champion_current.pt
    if challenger_ckpt.exists():
        challenger_ckpt.unlink(missing_ok=True)

    state["current_day"] = next_day
    state["used_train_files"] = sorted(used_files | set(new_used_files))
    state["used_ride_prefixes"] = sorted(used_prefixes | set(new_used_prefixes))
    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    # Lưu dòng nhật ký mới vào bảng CSV lịch sử tiến hóa
    df_log = pd.read_csv(LOG_CSV_PATH)
    new_row = {
        "day": next_day,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "model_tag": day_tag,
        "stage_label": f"Day {next_day} - {mode} ({target_imgsz}px)",
        "imgsz": target_imgsz,
        "promoted": promoted,
        "hard_mAP50": hard_res["mAP50"],
        "hard_mAP50_95": hard_res["mAP50_95"],
        "hard_Recall": hard_res["Recall"],
        "hard_AP_small50": hard_res["AP_small_50"],
        "hard_AP_small50_95": hard_res["AP_small_50_95"],
        "hard_Night_mAP50": hard_res["Night_mAP50"],
        "hard_train_cls_AP50": hard_res["per_class_AP50"].get("train", 0.0),
        "hard_bike_AP50": hard_res["per_class_AP50"].get("bike", 0.0),
        "hard_rider_AP50": hard_res["per_class_AP50"].get("rider", 0.0),
        "hard_motor_AP50": hard_res["per_class_AP50"].get("motor", 0.0),
        "normal_mAP50": norm_res["mAP50"],
        "normal_mAP50_95": norm_res["mAP50_95"],
    }
    df_log = pd.concat([df_log, pd.DataFrame([new_row])], ignore_index=True)
    df_log.to_csv(LOG_CSV_PATH, index=False)
    (REGISTRY_DIR / f"eval_{day_tag}.json").write_text(
        json.dumps({"test_hard": hard_res, "test_normal": norm_res, "val_gate": {"fitness": chal_val_fit, "promoted": promoted}}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    plot_evolution_curve()
    print(f"=== HOÀN TẤT NGÀY {next_day} ({day_tag}) ===")
    print(df_log.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="M35 Daily Continual Model Evolution Engine")
    parser.add_argument(
        "--mode",
        choices=["rare_tail", "hires_960", "active_mining", "auto"],
        default="auto",
        help="Chế độ nâng cấp trong ngày (mặc định 'auto' tự chọn bước kế tiếp phù hợp nhất)",
    )
    args = parser.parse_args()

    state = init_registry_if_needed()
    chosen_mode = args.mode
    if chosen_mode == "auto":
        cur = int(state["current_day"])
        if cur == 0:
            chosen_mode = "rare_tail"
        elif cur == 1:
            chosen_mode = "hires_960"
        else:
            chosen_mode = "active_mining"

    run_evolution_day(chosen_mode)


if __name__ == "__main__":
    main()
