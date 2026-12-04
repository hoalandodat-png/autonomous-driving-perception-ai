"""
================================================================================
BỘ ĐO LƯỜNG CHUNG & GHÉP CẶP HỘP GIỚI HẠN (UNIFIED EVALUATION ENGINE) — M35
================================================================================
Vai trò của module:
Cung cấp các phép đo chuẩn mực thống nhất cho cả Giai đoạn 2 (BEFORE), Giai đoạn 3
(Săn ca khó) và Giai đoạn 5 (AFTER):
1. Chỉ số chính thức từ Ultralytics `val()`: `mAP@50`, `mAP@50-95`, `Precision`, `Recall`
   và `AP` chi tiết cho từng lớp trong 10 lớp BDD100K.
2. Phân rã độ chính xác theo kích thước đối tượng chuẩn COCO (101 điểm nội suy):
   - `AP_small`  (diện tích < 32^2 px)
   - `AP_medium` (diện tích từ 32^2 đến 96^2 px)
   - `AP_large`  (diện tích > 96^2 px)
3. Phân rã theo lát cắt điều kiện khó: `Night mAP@50` (ban đêm) và `VRU mAP@50` (nhóm dễ tổn thương).
4. Đếm thực tế số ca Đúng (`TP`), Nhầm (`FP`), Bỏ sót (`FN`) tại ngưỡng vận hành cố định
   `conf = 0.25, IoU = 0.50` để phục vụ phân tích lỗi trực quan Trước vs. Sau.
================================================================================
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from ultralytics import YOLO

from config import (
    BATCH_SIZE,
    CLASSES,
    IMGSZ,
    ORIG_H,
    ORIG_W,
    SMALL_AREA_PX,
    VRU_CLASS_IDS,
    WORKERS,
)


def compute_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Tính ma trận chồng lấp IoU (Intersection over Union) từng đôi giữa mảng [N, 4] và [M, 4] (tọa độ xyxy)."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    x1 = np.maximum(boxes1[:, None, 0], boxes2[None, :, 0])
    y1 = np.maximum(boxes1[:, None, 1], boxes2[None, :, 1])
    x2 = np.minimum(boxes1[:, None, 2], boxes2[None, :, 2])
    y2 = np.minimum(boxes1[:, None, 3], boxes2[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area1 = np.maximum(0.0, (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1]))
    area2 = np.maximum(0.0, (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1]))
    union = area1[:, None] + area2[None, :] - inter + 1e-7
    return (inter / union).astype(np.float32)


def compute_voc_coco_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Tính diện tích dưới đường cong Precision-Recall theo chuẩn nội suy 101 điểm của COCO."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    # Làm trơn đường cong Precision đơn điệu giảm dần từ phải sang trái
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    return float(np.trapezoid(np.interp(x, mrec, mpre), x))


def compute_subset_map(
    records: list[dict[str, Any]],
    preds_by_file: dict[str, dict[str, np.ndarray]],
    area_range: tuple[float, float] | None = None,
    allowed_classes: set[int] | None = None,
    iou_thresholds: list[float] | None = None,
) -> dict[str, float]:
    """
    Tính chỉ số mAP@50 và mAP@50-95 trên một tập con ảnh, một dải kích thước (ví dụ: vật thể nhỏ)
    hoặc một nhóm lớp cụ thể (ví dụ: VRU).
    Áp dụng quy tắc 'ignore region' chuẩn của COCO để các dự đoán khớp với nhãn thật nằm ngoài
    dải kích thước đang xét không bị phạt oan thành dương tính giả (False Positive).
    """
    if iou_thresholds is None:
        iou_thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    target_classes = sorted(allowed_classes) if allowed_classes is not None else list(range(len(CLASSES)))

    aps_per_thr: dict[float, list[float]] = {t: [] for t in iou_thresholds}

    for cid in target_classes:
        gt_by_img: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        n_pos = 0
        for rec in records:
            fname = rec["file_name"]
            c_boxes = []
            c_ignore = []
            for b in rec["boxes"]:
                if b["cid"] != cid:
                    continue
                x, y, w, h = b["bbox_xywh"]
                area = w * h
                ignore = False
                if area_range is not None and not (area_range[0] <= area < area_range[1]):
                    ignore = True
                c_boxes.append([x, y, x + w, y + h])
                c_ignore.append(ignore)
                if not ignore:
                    n_pos += 1
            gt_by_img[fname] = (
                np.array(c_boxes, dtype=np.float32) if c_boxes else np.zeros((0, 4), dtype=np.float32),
                np.array(c_ignore, dtype=bool) if c_ignore else np.zeros((0,), dtype=bool),
            )

        if n_pos == 0:
            continue

        # Gom toàn bộ dự đoán thuộc lớp `cid` và sắp xếp giảm dần theo độ tự tin (confidence)
        all_preds: list[tuple[float, str, np.ndarray, float]] = []
        for rec in records:
            fname = rec["file_name"]
            p = preds_by_file.get(fname)
            if p is None or len(p["boxes"]) == 0:
                continue
            mask = p["cls"] == cid
            for box, sc in zip(p["boxes"][mask], p["conf"][mask]):
                if area_range is not None:
                    pw = max(0.0, float(box[2] - box[0]))
                    ph = max(0.0, float(box[3] - box[1]))
                    p_area = pw * ph
                else:
                    p_area = 0.0
                all_preds.append((float(sc), fname, box, p_area))

        all_preds.sort(key=lambda item: item[0], reverse=True)

        for thr in iou_thresholds:
            matched: dict[str, np.ndarray] = {
                fname: np.zeros(len(gt_by_img[fname][0]), dtype=bool) for fname in gt_by_img
            }
            tp = np.zeros(len(all_preds), dtype=np.float32)
            fp = np.zeros(len(all_preds), dtype=np.float32)
            valid_mask = np.ones(len(all_preds), dtype=bool)

            for idx, (_, fname, pbox, p_area) in enumerate(all_preds):
                gboxes, gignore = gt_by_img[fname]
                if len(gboxes) == 0:
                    if area_range is not None and not (area_range[0] <= p_area < area_range[1]):
                        valid_mask[idx] = False
                    else:
                        fp[idx] = 1.0
                    continue

                ious = compute_iou_matrix(pbox[None, :], gboxes)[0]
                # Ưu tiên ghép với hộp nhãn thật chưa ghép thuộc đúng dải kích thước trước
                best_iou = -1.0
                best_g = -1
                for g_idx in range(len(gboxes)):
                    if matched[fname][g_idx] or ious[g_idx] < thr:
                        continue
                    if best_g == -1:
                        best_iou = float(ious[g_idx])
                        best_g = g_idx
                    elif gignore[best_g] and not gignore[g_idx]:
                        best_iou = float(ious[g_idx])
                        best_g = g_idx
                    elif (gignore[best_g] == gignore[g_idx]) and ious[g_idx] > best_iou:
                        best_iou = float(ious[g_idx])
                        best_g = g_idx

                if best_g >= 0:
                    matched[fname][best_g] = True
                    if gignore[best_g]:
                        valid_mask[idx] = False
                    else:
                        tp[idx] = 1.0
                else:
                    if area_range is not None and not (area_range[0] <= p_area < area_range[1]):
                        valid_mask[idx] = False
                    else:
                        fp[idx] = 1.0

            tp = tp[valid_mask]
            fp = fp[valid_mask]
            if len(tp) == 0:
                aps_per_thr[thr].append(0.0)
                continue
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            rec_curve = tp_cum / float(n_pos)
            prec_curve = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            aps_per_thr[thr].append(compute_voc_coco_ap(rec_curve, prec_curve))

    map50 = float(np.mean(aps_per_thr[0.50])) if aps_per_thr[0.50] else 0.0
    map50_95_vals = [float(np.mean(v)) for v in aps_per_thr.values() if v]
    map50_95 = float(np.mean(map50_95_vals)) if map50_95_vals else 0.0
    return {"mAP50": round(map50, 4), "mAP50_95": round(map50_95, 4)}


def operational_error_tally(
    records: list[dict[str, Any]],
    preds_by_file: dict[str, dict[str, np.ndarray]],
    conf_thresh: float = 0.25,
    iou_thresh: float = 0.50,
) -> dict[str, Any]:
    """
    Thống kê chi tiết số ca bắt trúng (TP), bắt nhầm (FP), bỏ sót (FN) và tỉ lệ phát hiện (Recall)
    của nhóm VRU, vật thể nhỏ, bị che khuất, ban đêm tại ngưỡng vận hành thực tế `conf = 0.25`.
    """
    total_gt = 0
    total_tp = 0
    total_fp = 0
    vru_gt, vru_tp = 0, 0
    small_gt, small_tp = 0, 0
    night_gt, night_tp = 0, 0
    occ_gt, occ_tp = 0, 0

    per_image_outcome: dict[str, dict[str, int]] = {}

    for rec in records:
        fname = rec["file_name"]
        p = preds_by_file.get(fname, {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "conf": np.zeros((0,), dtype=np.float32),
            "cls": np.zeros((0,), dtype=np.int32),
        })
        keep = p["conf"] >= conf_thresh
        pboxes = p["boxes"][keep]
        pconfs = p["conf"][keep]
        pcls = p["cls"][keep]

        # Sắp xếp dự đoán giảm dần theo độ tự tin trước khi ghép cặp tham lam (Greedy IoU Matching)
        order = np.argsort(-pconfs)
        pboxes = pboxes[order]
        pcls = pcls[order]

        gboxes_list = []
        gcls_list = []
        gmeta_list = []
        for b in rec["boxes"]:
            x, y, w, h = b["bbox_xywh"]
            gboxes_list.append([x, y, x + w, y + h])
            gcls_list.append(b["cid"])
            gmeta_list.append(b)

        gboxes = np.array(gboxes_list, dtype=np.float32) if gboxes_list else np.zeros((0, 4), dtype=np.float32)
        gcls = np.array(gcls_list, dtype=np.int32)
        g_matched = np.zeros(len(gboxes), dtype=bool)

        img_tp = 0
        img_fp = 0
        ious = compute_iou_matrix(pboxes, gboxes) if (len(pboxes) > 0 and len(gboxes) > 0) else np.zeros((len(pboxes), len(gboxes)))

        for pi in range(len(pboxes)):
            best_g = -1
            best_iou = iou_thresh
            for gi in range(len(gboxes)):
                if not g_matched[gi] and pcls[pi] == gcls[gi] and ious[pi, gi] >= best_iou:
                    best_iou = float(ious[pi, gi])
                    best_g = gi
            if best_g >= 0:
                g_matched[best_g] = True
                img_tp += 1
            else:
                img_fp += 1

        img_fn = int(len(gboxes) - img_tp)
        total_gt += len(gboxes)
        total_tp += img_tp
        total_fp += img_fp

        for gi, meta in enumerate(gmeta_list):
            hit = int(g_matched[gi])
            if meta["cid"] in VRU_CLASS_IDS:
                vru_gt += 1
                vru_tp += hit
            if meta["small"]:
                small_gt += 1
                small_tp += hit
            if meta["occluded"]:
                occ_gt += 1
                occ_tp += hit
            if rec["is_night"]:
                night_gt += 1
                night_tp += hit

        per_image_outcome[fname] = {"tp": img_tp, "fp": img_fp, "fn": img_fn, "gt": len(gboxes)}

    total_fn = total_gt - total_tp
    prec = total_tp / max(total_tp + total_fp, 1)
    rec_all = total_tp / max(total_gt, 1)
    f1 = 2 * prec * rec_all / max(prec + rec_all, 1e-8)

    return {
        "conf_thresh": conf_thresh,
        "GT": total_gt,
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Precision_op": round(prec, 4),
        "Recall_op": round(rec_all, 4),
        "F1_op": round(f1, 4),
        "VRU_Recall": round(vru_tp / max(vru_gt, 1), 4),
        "Small_Recall": round(small_tp / max(small_gt, 1), 4),
        "Occluded_Recall": round(occ_tp / max(occ_gt, 1), 4),
        "Night_Recall": round(night_tp / max(night_gt, 1), 4),
        "per_image": per_image_outcome,
    }


def evaluate_checkpoint_full(
    weights_path: Path,
    yaml_path: Path,
    split_meta_path: Path,
    img_dir: Path,
    tag: str,
    save_preds_path: Path | None = None,
) -> dict[str, Any]:
    """Chạy kết hợp cả `model.val()` chuẩn Ultralytics và bộ phân tích chuyên sâu theo kích thước/ngữ cảnh."""
    model = YOLO(str(weights_path))
    val_res = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=IMGSZ,
        batch=BATCH_SIZE,
        workers=WORKERS,
        conf=0.001,
        verbose=False,
        plots=False,
    )

    per_class_ap50 = {}
    per_class_ap50_95 = {}
    ap50_arr = val_res.box.ap50
    ap_arr = val_res.box.ap
    ap_cls_idx = val_res.box.ap_class_index
    for idx_pos, cid in enumerate(ap_cls_idx):
        cname = CLASSES[int(cid)]
        per_class_ap50[cname] = round(float(ap50_arr[idx_pos]), 4)
        per_class_ap50_95[cname] = round(float(ap_arr[idx_pos]), 4)

    # Chạy dự đoán theo lô ở ngưỡng thấp conf=0.01 để phục vụ tính đường cong COCO AP_small và đếm lỗi
    records = json.loads(split_meta_path.read_text(encoding="utf-8"))
    img_paths = [str(img_dir / r["file_name"]) for r in records]

    preds_by_file: dict[str, dict[str, np.ndarray]] = {}
    chunk_size = 128
    for start in range(0, len(img_paths), chunk_size):
        batch_paths = img_paths[start : start + chunk_size]
        results = model.predict(
            source=batch_paths,
            imgsz=IMGSZ,
            conf=0.01,
            batch=BATCH_SIZE * 2,
            verbose=False,
        )
        for r in results:
            fname = Path(r.path).name
            if r.boxes is not None and len(r.boxes) > 0:
                preds_by_file[fname] = {
                    "boxes": r.boxes.xyxy.cpu().numpy().astype(np.float32),
                    "conf": r.boxes.conf.cpu().numpy().astype(np.float32),
                    "cls": r.boxes.cls.cpu().numpy().astype(np.int32),
                }
            else:
                preds_by_file[fname] = {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "conf": np.zeros((0,), dtype=np.float32),
                    "cls": np.zeros((0,), dtype=np.int32),
                }

    ap_small = compute_subset_map(records, preds_by_file, area_range=(0.0, SMALL_AREA_PX))
    ap_medium = compute_subset_map(records, preds_by_file, area_range=(SMALL_AREA_PX, 96.0 * 96.0))
    ap_large = compute_subset_map(records, preds_by_file, area_range=(96.0 * 96.0, float(ORIG_W * ORIG_H * 2)))

    night_records = [r for r in records if r["is_night"]]
    night_map = compute_subset_map(night_records, preds_by_file) if night_records else {"mAP50": 0.0, "mAP50_95": 0.0}
    vru_map = compute_subset_map(records, preds_by_file, allowed_classes=VRU_CLASS_IDS)

    tally = operational_error_tally(records, preds_by_file, conf_thresh=0.25, iou_thresh=0.50)
    per_image = tally.pop("per_image")

    if save_preds_path is not None:
        save_preds_path.parent.mkdir(parents=True, exist_ok=True)
        save_preds_path.write_text(json.dumps(per_image, indent=2), encoding="utf-8")

    return {
        "tag": tag,
        "weights": str(weights_path),
        "mAP50": round(float(val_res.box.map50), 4),
        "mAP50_95": round(float(val_res.box.map), 4),
        "Precision": round(float(val_res.box.mp), 4),
        "Recall": round(float(val_res.box.mr), 4),
        "AP_small_50": ap_small["mAP50"],
        "AP_small_50_95": ap_small["mAP50_95"],
        "AP_medium_50_95": ap_medium["mAP50_95"],
        "AP_large_50_95": ap_large["mAP50_95"],
        "Night_mAP50": night_map["mAP50"],
        "Night_mAP50_95": night_map["mAP50_95"],
        "VRU_mAP50": vru_map["mAP50"],
        "VRU_mAP50_95": vru_map["mAP50_95"],
        "operational_conf025": tally,
        "per_class_AP50": per_class_ap50,
        "per_class_AP50_95": per_class_ap50_95,
    }
