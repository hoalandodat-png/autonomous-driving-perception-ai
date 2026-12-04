"""
Stage 3: Hard Example Mining on Mining Pool (5,500 images), Noise-Aware Hardness Scoring,
CVAT 1.1 XML + Visual QC Package Generation (Top 200), Stratified Top-1,200 Selection,
and Ablation Dataset / Synthetic Augmentation (M3) Construction.
"""
from __future__ import annotations

import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
from ultralytics import YOLO

from config import (
    BATCH_SIZE,
    CLASSES,
    CONFIGS_DIR,
    CVAT_QC_TOP_K,
    DATASET_DIR,
    HARD_TRAIN_QUOTA,
    IMGSZ,
    QC_DIR,
    RARE_CLASS_IDS,
    REPLAY_QUOTA,
    REPORTS_DIR,
    ROOT_DIR,
    SEED,
    SPLITS_DIR,
    VRU_CLASS_IDS,
)
from utils_eval import compute_iou_matrix


def score_mining_pool(
    m0_weights: Path,
    pool_records: list[dict[str, Any]],
    pool_img_dir: Path,
) -> list[dict[str, Any]]:
    """Run M0 inference on 5,500 unseen Mining Pool images and compute Noise-Aware Hardness Scores."""
    model = YOLO(str(m0_weights))
    # Dùng M0 suy luận các ảnh trong Mining Pool và lưu box, lớp, confidence theo tên
    # ảnh.
    img_paths = [str(pool_img_dir / r["file_name"]) for r in pool_records]

    preds_map: dict[str, dict[str, np.ndarray]] = {}
    chunk = 128
    for start in range(0, len(img_paths), chunk):
        # Tính điểm độ khó từ dự đoán M0 chạy ở chế độ NMS mặc định.
        res_list = model.predict(
            source=img_paths[start : start + chunk],
            imgsz=IMGSZ,
            conf=0.20,
            batch=BATCH_SIZE * 2,
            verbose=False,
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

    scored: list[dict[str, Any]] = []
    for rec in pool_records:
        fname = rec["file_name"]
        pred = preds_map[fname]
        pboxes, pconfs, pcls = pred["boxes"], pred["conf"], pred["cls"]
        order = np.argsort(-pconfs)
        pboxes, pconfs, pcls = pboxes[order], pconfs[order], pcls[order]

        gboxes_list = []
        gcls_list = []
        for b in rec["boxes"]:
            x, y, w, h = b["bbox_xywh"]
            gboxes_list.append([x, y, x + w, y + h])
            gcls_list.append(b["cid"])

        gboxes = np.array(gboxes_list, dtype=np.float32)
        gcls = np.array(gcls_list, dtype=np.int32)
        g_matched = np.zeros(len(gboxes), dtype=bool)
        matched_ious: list[float] = []

        ious = compute_iou_matrix(pboxes, gboxes) if (len(pboxes) > 0 and len(gboxes) > 0) else np.zeros((len(pboxes), len(gboxes)))

        n_fp_hard = 0
        suspected_missing_gt_boxes: list[dict[str, Any]] = []

        # Ghép dự đoán theo thứ tự confidence với nhãn gốc cùng lớp, IoU từ 0,5 và mỗi
        # nhãn ghép tối đa một lần.
        for pi in range(len(pboxes)):
            best_g = -1
            best_iou = 0.50
            for gi in range(len(gboxes)):
                if not g_matched[gi] and pcls[pi] == gcls[gi] and ious[pi, gi] >= best_iou:
                    best_iou = float(ious[pi, gi])
                    best_g = gi
            if best_g >= 0:
                g_matched[best_g] = True
                matched_ious.append(best_iou)
            else:
                max_any_iou = float(ious[pi].max()) if len(gboxes) > 0 else 0.0
                conf_val = float(pconfs[pi])
                # Đánh dấu dự đoán rất tự tin gần như không giao với nhãn gốc để kiểm
                # tra nghi thiếu nhãn.
                if conf_val >= 0.80 and max_any_iou < 0.10:
                    # Strong candidate for Missing Annotation in original BDD100K crowd labels!
                    suspected_missing_gt_boxes.append({
                        "cid": int(pcls[pi]),
                        "conf": round(conf_val, 4),
                        "xyxy": [round(float(v), 2) for v in pboxes[pi]],
                    })
                elif conf_val >= 0.60 and max_any_iou < 0.25:
                    n_fp_hard += 1

        n_fn = 0
        n_fn_crit = 0
        for gi, b in enumerate(rec["boxes"]):
            if not g_matched[gi]:
                n_fn += 1
                if (b["cid"] in VRU_CLASS_IDS) or (b["cid"] in RARE_CLASS_IDS) or b["small"]:
                    n_fn_crit += 1

        low_iou_term = sum(max(0.0, 1.0 - v) for v in matched_ious if v < 0.75)
        n_gt = len(gboxes)

        # Normalized ErrorRate Hardness Score with FP capping (prevents missing-GT noise takeover)
        # Tính điểm độ khó từ vật thể bị bỏ sót, độ lệch vị trí box và dự đoán sai tự
        # tin cao. Điểm được chuẩn hóa theo số nhãn trong ảnh.
        raw_num = (
            1.5 * n_fn
            + 2.5 * n_fn_crit
            + 1.2 * low_iou_term
            + min(3.0, 1.0 * n_fp_hard)
        )
        hardness_score = raw_num / float(max(n_gt, 1) + 2)
        noise_suspicion_score = len(suspected_missing_gt_boxes) * 2.0 + (1.0 if n_fp_hard >= 4 else 0.0)

        entry = dict(rec)
        entry["mining"] = {
            "hardness_score": round(float(hardness_score), 5),
            "n_fn": n_fn,
            "n_fn_crit": n_fn_crit,
            "n_fp_hard": n_fp_hard,
            "low_iou_penalty": round(float(low_iou_term), 4),
            "noise_suspicion_score": round(float(noise_suspicion_score), 3),
            "suspected_missing_gt": suspected_missing_gt_boxes,
        }
        scored.append(entry)

    return scored


def perform_cvat_qc_and_clean(
    scored_pool: list[dict[str, Any]],
    pool_img_dir: Path,
    pool_lbl_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Execute Stage 3 Data QC:
    1. Rank top CVAT_QC_TOP_K (200) images with highest error / suspected BDD100K missing-label noise.
    2. Export CVAT 1.1 XML annotation file + visual contact sheet of top suspected label-noise cases.
    3. Clean the pool:
       - Severely corrupted unannotated frames (>=3 ultra-confident M0 detections >=0.85 with zero GT match)
         are quarantined from Hard-Train so false background gradients cannot hurt Recall.
       - Clean high-confidence single missing annotations (>=0.85, non-overlapping) within the Top-200 QC
         set are repaired into clean Hard-Train labels, mimicking CVAT human-in-the-loop verification.
    """
    QC_DIR.mkdir(parents=True, exist_ok=True)
    # Tạo bản sao nhãn riêng cho nhánh QC để các nhánh ngẫu nhiên vẫn đọc nhãn gốc.
    clean_lbl_dir = DATASET_DIR / "labels" / "mining_pool_qc"
    if clean_lbl_dir.exists():
        shutil.rmtree(clean_lbl_dir)
    shutil.copytree(pool_lbl_dir, clean_lbl_dir)

    qc_ranked = sorted(
        scored_pool,
        key=lambda r: (r["mining"]["noise_suspicion_score"], r["mining"]["hardness_score"]),
        reverse=True,
    )
    top_qc = qc_ranked[:CVAT_QC_TOP_K]
    top_qc_names = {r["file_name"] for r in top_qc}

    # Build CVAT 1.1 XML for the Top-200 QC batch
    # Xuất CVAT XML cho 200 ảnh nghi vấn, gồm nhãn gốc và box M0 đề xuất.
    root_el = ET.Element("annotations")
    ET.SubElement(root_el, "version").text = "1.1"
    meta_el = ET.SubElement(root_el, "meta")
    task_el = ET.SubElement(meta_el, "task")
    ET.SubElement(task_el, "name").text = "M35_BDD100K_Top200_QuickQC"
    ET.SubElement(task_el, "size").text = str(len(top_qc))
    labels_el = ET.SubElement(task_el, "labels")
    for cname in CLASSES:
        lbl_el = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl_el, "name").text = cname

    quarantined_files: set[str] = set()
    repaired_files_count = 0
    repaired_boxes_count = 0

    for idx, rec in enumerate(top_qc):
        fname = rec["file_name"]
        img_el = ET.SubElement(
            root_el,
            "image",
            id=str(idx),
            name=fname,
            width="1280",
            height="720",
        )
        for b in rec["boxes"]:
            x, y, w, h = b["bbox_xywh"]
            ET.SubElement(
                img_el,
                "box",
                label=CLASSES[b["cid"]],
                occluded="1" if b["occluded"] else "0",
                xtl=f"{x:.2f}",
                ytl=f"{y:.2f}",
                xbr=f"{x + w:.2f}",
                ybr=f"{y + h:.2f}",
                source="BDD100K_GT",
            )
        sus = rec["mining"]["suspected_missing_gt"]
        for sb in sus:
            x1, y1, x2, y2 = sb["xyxy"]
            ET.SubElement(
                img_el,
                "box",
                label=CLASSES[sb["cid"]],
                occluded="0",
                xtl=f"{x1:.2f}",
                ytl=f"{y1:.2f}",
                xbr=f"{x2:.2f}",
                ybr=f"{y2:.2f}",
                source=f"M0_SuspectedMissingGT_conf{sb['conf']:.2f}",
            )

        # QC Decision Rule:
        # Áp dụng QC tự động. Các box bổ sung là nhãn giả lấy từ dự đoán M0 theo ngưỡng
        # confidence.
        ultra_sus = [s for s in sus if s["conf"] >= 0.85]
        if len(sus) >= 3:
            quarantined_files.add(fname)
        elif 1 <= len(ultra_sus) <= 2:
            # Append verified missing box to mining_pool_qc label file
            lbl_file = clean_lbl_dir / (Path(fname).stem + ".txt")
            extra_lines = []
            for s in ultra_sus:
                x1, y1, x2, y2 = s["xyxy"]
                bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
                cx = max(0.0, min(1.0, (x1 + bw / 2.0) / 1280.0))
                cy = max(0.0, min(1.0, (y1 + bh / 2.0) / 720.0))
                nw = max(1e-5, min(1.0, bw / 1280.0))
                nh = max(1e-5, min(1.0, bh / 720.0))
                extra_lines.append(f"{s['cid']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            with open(lbl_file, "a", encoding="utf-8") as lf:
                lf.write("\n".join(extra_lines) + "\n")
            repaired_files_count += 1
            repaired_boxes_count += len(extra_lines)

    # Also quarantine extreme unreviewed missing-GT outliers outside Top-200 if any
    for rec in scored_pool:
        if rec["file_name"] not in top_qc_names and len(rec["mining"]["suspected_missing_gt"]) >= 3:
            quarantined_files.add(rec["file_name"])

    xml_path = QC_DIR / "cvat_top200_qc_annotations.xml"
    ET.ElementTree(root_el).write(xml_path, encoding="utf-8", xml_declaration=True)

    # Render 3x3 visual QC sheet of top 9 suspected label-noise images
    tiles = []
    for rec in top_qc[:9]:
        img_p = pool_img_dir / rec["file_name"]
        im = cv2.imread(str(img_p))
        if im is None:
            continue
        for b in rec["boxes"]:
            x, y, w, h = [int(v) for v in b["bbox_xywh"]]
            cv2.rectangle(im, (x, y), (x + w, y + h), (0, 220, 0), 2)
        for s in rec["mining"]["suspected_missing_gt"]:
            x1, y1, x2, y2 = [int(v) for v in s["xyxy"]]
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 3)
            cv2.putText(
                im,
                f"MISS? {CLASSES[s['cid']]} {s['conf']:.2f}",
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
            )
        cv2.putText(
            im,
            f"{rec['file_name']} | H={rec['mining']['hardness_score']:.2f}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2,
        )
        tiles.append(cv2.resize(im, (480, 270)))

    if len(tiles) == 9:
        rows = [np.hstack(tiles[i : i + 3]) for i in range(0, 9, 3)]
        grid = np.vstack(rows)
        cv2.imwrite(str(QC_DIR / "qc_top_suspected_noise_grid.jpg"), grid)

    clean_candidates = [r for r in scored_pool if r["file_name"] not in quarantined_files]
    qc_report = {
        "pool_total": len(scored_pool),
        "cvat_qc_reviewed": len(top_qc),
        "quarantined_noisy_frames": len(quarantined_files),
        "repaired_missing_gt_frames": repaired_files_count,
        "repaired_missing_gt_boxes": repaired_boxes_count,
        "clean_candidates_remaining": len(clean_candidates),
        "cvat_xml_path": str(xml_path),
    }
    (QC_DIR / "qc_summary.json").write_text(json.dumps(qc_report, indent=2, ensure_ascii=False), encoding="utf-8")
    return clean_candidates, qc_report


def stratified_select_hard_1200(clean_candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Select Top 1,200 Hard-Train images according to the M35 stratified quotas:
    - Night: 30% (360)
    - Bad Weather / Dawn-Dusk: 20% (240)
    - Rare Class / VRU missed: 30% (360)
    - Small & Occluded: 20% (240)
    """
    ranked = sorted(clean_candidates, key=lambda r: r["mining"]["hardness_score"], reverse=True)
    selected: list[dict[str, Any]] = []
    chosen_names: set[str] = set()

    quotas = {
        "night_30pct": int(HARD_TRAIN_QUOTA * 0.30),         # 360
        "weather_20pct": int(HARD_TRAIN_QUOTA * 0.20),       # 240
        "vru_rare_30pct": int(HARD_TRAIN_QUOTA * 0.30),      # 360
        "small_occ_20pct": HARD_TRAIN_QUOTA - int(HARD_TRAIN_QUOTA * 0.80),  # 240
    }

    predicates = {
        "night_30pct": lambda r: r["is_night"],
        "weather_20pct": lambda r: r["is_bad_weather"] or r["timeofday"] == "dawn/dusk",
        "vru_rare_30pct": lambda r: r["has_rare"] or r["n_vru"] >= 2 or r["mining"]["n_fn_crit"] >= 1,
        "small_occ_20pct": lambda r: r["n_small"] >= 4 or r["n_occ"] >= 3,
    }

    actual_bucket_counts: dict[str, int] = {}
    # Chọn ảnh điểm cao theo nhóm đêm, thời tiết, VRU/lớp hiếm và vật thể nhỏ/che khuất.
    # Mỗi ảnh chiếm tối đa một suất.
    for bucket, q in quotas.items():
        pred_fn = predicates[bucket]
        cnt = 0
        for r in ranked:
            if cnt >= q:
                break
            if r["file_name"] not in chosen_names and pred_fn(r):
                selected.append(r)
                chosen_names.add(r["file_name"])
                cnt += 1
        actual_bucket_counts[bucket] = cnt

    # Fill any remaining slots by pure global Hardness Score rank
    for r in ranked:
        if len(selected) >= HARD_TRAIN_QUOTA:
            break
        if r["file_name"] not in chosen_names:
            selected.append(r)
            chosen_names.add(r["file_name"])

    return selected, actual_bucket_counts


def create_m3_synthetic_weather_vru(
    hard_selected: list[dict[str, Any]],
    src_img_dir: Path,
    src_lbl_dir: Path,
    rng: random.Random,
    max_synth: int = 240,
) -> list[str]:
    """
    Stage 4 Bonus (M3): Generate light realistic adverse-weather / low-light synthetic variants
    using Albumentations specifically for rare/VRU images (bike, motor, rider, person).
    """
    synth_img_dir = DATASET_DIR / "images" / "m3_synth"
    synth_lbl_dir = DATASET_DIR / "labels" / "m3_synth"
    synth_img_dir.mkdir(parents=True, exist_ok=True)
    synth_lbl_dir.mkdir(parents=True, exist_ok=True)

    vru_cands = [
        r for r in hard_selected
        if any(b["cid"] in {1, 6, 7} for b in r["boxes"]) or r["n_vru"] >= 2
    ]
    rng.shuffle(vru_cands)
    targets = vru_cands[:max_synth]

    # Tạo biến thể mưa, sương hoặc thiếu sáng cho M3. Biến đổi giữ tọa độ nên có thể
    # dùng lại nhãn ảnh nguồn.
    transform = A.Compose([
        A.OneOf([
            A.RandomRain(brightness_coefficient=0.85, drop_width=1, blur_value=3, p=1.0),
            A.RandomFog(fog_coef_range=(0.12, 0.28), alpha_coef=0.08, p=1.0),
            A.RandomBrightnessContrast(brightness_limit=(-0.32, -0.12), contrast_limit=(-0.15, 0.15), p=1.0),
        ], p=1.0),
        A.GaussNoise(std_range=(0.01, 0.03), p=0.4),
    ])

    synth_paths: list[str] = []
    for rec in targets:
        fname = rec["file_name"]
        src_im_path = src_img_dir / fname
        src_lb_path = src_lbl_dir / (Path(fname).stem + ".txt")
        im = cv2.imread(str(src_im_path))
        if im is None or not src_lb_path.exists():
            continue
        im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        aug_rgb = transform(image=im_rgb)["image"]
        aug_bgr = cv2.cvtColor(aug_rgb, cv2.COLOR_RGB2BGR)

        out_name = f"synth_{fname}"
        out_im_path = synth_img_dir / out_name
        out_lb_path = synth_lbl_dir / f"synth_{Path(fname).stem}.txt"
        cv2.imwrite(str(out_im_path), aug_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        shutil.copy2(src_lb_path, out_lb_path)
        synth_paths.append(out_im_path.as_posix())

    return synth_paths


def build_ablation_manifests_and_yamls(
    pool_records: list[dict[str, Any]],
    hard_selected: list[dict[str, Any]],
    train_base_records: list[dict[str, Any]],
    rng: random.Random,
) -> dict[str, int]:
    """
    Create exact image directories/manifests and Ultralytics YAML files for:
    - M_rand (1,200 random from Mining Pool)
    - M_rand_replay (1,200 random + 350 Replay from Train-Base = 1,550)
    - M1_hard_only (1,200 QC-cleaned Hard-Train)
    - M2_hard_replay (1,200 QC-cleaned Hard-Train + 350 Replay = 1,550)
    - M3_bonus_aug (M2 + ~240 Albumentations rare/VRU weather-augmented images)
    """
    # Prepare mining_pool_qc image symlink/copy view so Ultralytics resolves labels/mining_pool_qc/*.txt automatically!
    qc_img_dir = DATASET_DIR / "images" / "mining_pool_qc"
    raw_pool_img_dir = DATASET_DIR / "images" / "mining_pool"
    qc_lbl_dir = DATASET_DIR / "labels" / "mining_pool_qc"
    qc_img_dir.mkdir(parents=True, exist_ok=True)

    for rec in hard_selected:
        dst = qc_img_dir / rec["file_name"]
        if not dst.exists():
            shutil.copy2(raw_pool_img_dir / rec["file_name"], dst)

    # 1. Fixed Replay Buffer (~350 images = ~30% of 1,200) stratified from Train-Base
    base_copy = list(train_base_records)
    rng.shuffle(base_copy)
    # Ensure rare classes exist in Replay buffer too
    replay_rare = [r for r in base_copy if r["has_rare"]][:70]
    used_rep = {r["file_name"] for r in replay_rare}
    replay_rest = [r for r in base_copy if r["file_name"] not in used_rep][: (REPLAY_QUOTA - len(replay_rare))]
    # Dùng cùng 350 ảnh Train-Base làm bộ Replay cho nhánh ngẫu nhiên và nhánh ca khó.
    replay_records = replay_rare + replay_rest
    replay_paths = [(DATASET_DIR / "images" / "train_base" / r["file_name"]).as_posix() for r in replay_records]

    # 2. Random Control (1,200 random from raw Mining Pool - no hard mining, no QC)
    pool_copy = list(pool_records)
    rng.shuffle(pool_copy)
    rand_1200 = pool_copy[:HARD_TRAIN_QUOTA]
    rand_paths = [(raw_pool_img_dir / r["file_name"]).as_posix() for r in rand_1200]

    # 3. Clean Hard-Train (1,200 from mining_pool_qc)
    hard_paths = [(qc_img_dir / r["file_name"]).as_posix() for r in hard_selected]

    # 4. Bonus M3 synthetic paths
    synth_paths = create_m3_synthetic_weather_vru(hard_selected, qc_img_dir, qc_lbl_dir, rng, max_synth=240)

    # Khai báo ảnh huấn luyện của từng nhánh ablation. Tất cả cùng dùng manifest Val để
    # chọn checkpoint.
    manifests = {
        "ft_m_rand": rand_paths,
        "ft_m_rand_replay": rand_paths + replay_paths,
        "ft_m1_hard_only": hard_paths,
        "ft_m2_hard_replay": hard_paths + replay_paths,
        "ft_m3_bonus_aug": hard_paths + replay_paths + synth_paths,
    }

    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
    counts = {}
    for name, paths_list in manifests.items():
        txt_file = SPLITS_DIR / f"{name}.txt"
        txt_file.write_text("\n".join(paths_list) + "\n", encoding="utf-8")
        yaml_content = (
            f"# M35 Stage 4 Fine-Tuning Config: {name}\n"
            f"train: {txt_file.as_posix()}\n"
            f"val: {(SPLITS_DIR / 'val.txt').as_posix()}\n"
            f"test: {(SPLITS_DIR / 'test_hard.txt').as_posix()}\n\n"
            f"nc: {len(CLASSES)}\n"
            f"names:\n{names_block}\n"
        )
        (CONFIGS_DIR / f"{name}.yaml").write_text(yaml_content, encoding="utf-8")
        counts[name] = len(paths_list)

    return counts


def main() -> None:
    rng = random.Random(SEED)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    m0_weights = ROOT_DIR / "checkpoints" / "M0_baseline_best.pt"
    assert m0_weights.exists(), f"Missing M0 checkpoint at {m0_weights}. Run step2 first!"

    pool_records = json.loads((SPLITS_DIR / "mining_pool_meta.json").read_text(encoding="utf-8"))
    train_base_records = json.loads((SPLITS_DIR / "train_base_meta.json").read_text(encoding="utf-8"))

    print("=== Stage 3.1: Scoring 5,500 Mining Pool Images with M0 ===")
    scored_pool = score_mining_pool(
        m0_weights=m0_weights,
        pool_records=pool_records,
        pool_img_dir=DATASET_DIR / "images" / "mining_pool",
    )
    (REPORTS_DIR / "mining_pool_hardness_scores.json").write_text(
        json.dumps(scored_pool, indent=2), encoding="utf-8"
    )

    print("=== Stage 3.2: Running Noise-Aware Data QC & Exporting CVAT Top-200 Package ===")
    clean_candidates, qc_report = perform_cvat_qc_and_clean(
        scored_pool=scored_pool,
        pool_img_dir=DATASET_DIR / "images" / "mining_pool",
        pool_lbl_dir=DATASET_DIR / "labels" / "mining_pool",
    )

    print("=== Stage 3.3: Stratified Top-1,200 Hard-Train Selection & Ablation Manifests ===")
    hard_selected, bucket_counts = stratified_select_hard_1200(clean_candidates)
    (SPLITS_DIR / "hard_train_1200_meta.json").write_text(
        json.dumps(hard_selected, indent=2), encoding="utf-8"
    )

    manifest_counts = build_ablation_manifests_and_yamls(
        pool_records=pool_records,
        hard_selected=hard_selected,
        train_base_records=train_base_records,
        rng=rng,
    )

    stage3_summary = {
        "qc_report": qc_report,
        "stratified_hard_1200_buckets": bucket_counts,
        "ablation_manifest_sizes": manifest_counts,
        "avg_hardness_pool": round(float(np.mean([r["mining"]["hardness_score"] for r in scored_pool])), 4),
        "avg_hardness_selected_1200": round(float(np.mean([r["mining"]["hardness_score"] for r in hard_selected])), 4),
    }
    (REPORTS_DIR / "stage3_mining_summary.json").write_text(
        json.dumps(stage3_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== Stage 3 Complete ===")
    print(json.dumps(stage3_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
