"""
Thực nghiệm Tối Đa Công Lực Trên 8GB VRAM: Kết hợp Giải pháp 2 (Tinh chỉnh YOLO26m-v2 Stage C
chuyên sâu Đêm / Đèn tín hiệu / Biển báo + Horizon Zoom Crops + Val-Gated Model Soup)
và Giải pháp 1 (Phóng đại Cắt lát Dải Chân trời Horizon-Band SAHI 2.78x + Class-Aware Visibility WBF).

Quy trình khoa học Zero-Leakage 100%:
1. Kiểm toán mã băm SHA-256 cho 3 tập đánh giá đóng băng `Val (1.000)`, `Test-Normal (1.000)`,
   `Test-Hard (1.000)` — tuyệt đối cách ly cả theo `file_name` lẫn mã hành trình `ride_prefix`.
2. Giải pháp 2 — Huấn luyện Pha C (`YOLO26m-v2` Full-HD `1280px`):
   - Khai thác 2.400 ảnh mới tinh giàu đèn tín hiệu, biển báo nhỏ và người đi bộ mưa/đêm chưa từng
     xuất hiện ở Stage A/B, kết hợp 800 ảnh Experience Replay chống quên bài cũ.
   - Sinh thêm 1.000 mẫu Cắt Phóng Đại Dải Chân Trời tỉ lệ 16:9 (`768x432`, bảo toàn >=60% diện tích
     nhãn thật, không hộp cắt cụt) để mạng học trực tiếp đặc trưng vật thể xa phóng đại 2,78 lần diện tích.
   - Qua Cổng kiểm duyệt `Val Model-Soup Gate` (`alpha * StageC + (1 - alpha) * StageB`), chỉ nâng cấp
     `Champion_yolo26m_4class_1280.pt` & `.onnx` khi điểm kiểm định `Val` vượt mô hình tiền nhiệm.
3. Giải pháp 1 — `Horizon-Band SAHI (2.78x Pixel Area)` + `Class-Aware Visibility-Normalized WBF`:
   - Cắt 2 lát chân trời chồng lấp `256px` (`Left [0,64,768,496]` & `Right [512,64,1280,496]`),
     áp dụng `Internal Cut-Boundary Guard` loại bỏ 100% hộp bị cắt ngang mép lát.
   - Hiệu chuẩn độc lập cho từng lớp (`person`, `vehicle`, `traffic light`, `traffic sign`) trên tập `Val`
     với chuẩn hóa xác suất theo vùng nhìn thấy (`Visibility-Aware Normalization`), sau đó đo mù một lần
     trên `Test-Hard (1.000)` và `Test-Normal (1.000)` theo cả 3 chuẩn: All-Scale, ADAS Zone & KITTI Moderate.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
import random
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Any

CACHE_ROOT = Path(os.environ.get("M35_EXTERNAL_CACHE", r"F:\M35_DATA_CACHE"))
os.environ["M35_RAW_META_DIR"] = str(CACHE_ROOT / "raw_meta")
os.environ["M35_DATA_DIR"] = str(CACHE_ROOT / "m90_dataset")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import ap_per_class, box_iou

from config import ORIG_H, ORIG_W, REPORTS_DIR, ROOT_DIR, RUNS_DIR, SEED, SPLITS_DIR, WORKERS
from step1_prepare_bdd100k import load_raw_metadata
from step_milestone80_yolo26m_wbf_kitti import (
    ADAS4_CLASSES,
    download_one_adas4,
    ensure_raw_metadata,
    evaluate_predictions_all_protocols,
    extract_predictions_stream,
    remap_record_to_adas4,
)
from utils_eval import compute_iou_matrix

M90_ROOT = CACHE_ROOT / "m90_dataset"
M90_SPLITS = CACHE_ROOT / "m90_splits"
M90_CONFIGS = CACHE_ROOT / "m90_configs"

# Cấu hình hình học của 2 lát cắt Dải Chân Trời 16:9 (768x432 -> Phóng đại 1.67x chiều dài = 2.78x diện tích pixel khi chạy imgsz=1280)
TILE_W = 768
TILE_H = 432
TILE_Y1 = 64
TILE_Y2 = TILE_Y1 + TILE_H  # 496
TILE_LEFT_X1 = 0
TILE_RIGHT_X1 = 512  # Vùng chồng lấp trung tâm [512..768] rộng 256px (mọi vật thể <=240px đều nằm trọn trong ít nhất 1 lát)
CUT_MARGIN_PX = 6.0


def materialize_split_m90(records4: list[dict[str, Any]], split_name: str, max_workers: int = 8) -> list[dict[str, Any]]:
    from concurrent.futures import ThreadPoolExecutor, as_completed

    img_dir = M90_ROOT / "images" / split_name
    lbl_dir = M90_ROOT / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    ok_names: set[str] = set()
    done_cnt = 0
    total_cnt = len(records4)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(download_one_adas4, r, img_dir, lbl_dir): r for r in records4}
        for fut in as_completed(fut_map):
            r = fut_map[fut]
            done_cnt += 1
            if fut.result():
                ok_names.add(r["file_name"])
            if done_cnt % 800 == 0 or done_cnt == total_cnt:
                print(f"  [{split_name}] {done_cnt}/{total_cnt} processed (ok={len(ok_names)})", flush=True)
    return [r for r in records4 if r["file_name"] in ok_names]


def generate_horizon_zoom_training_crops(
    source_records: list[dict[str, Any]],
    src_img_dir: Path,
    dst_img_dir: Path,
    dst_lbl_dir: Path,
    max_crops: int = 1000,
) -> list[Path]:
    """
    Sinh tập mẫu Cắt Phóng Đại Dải Chân Trời (`768x432`, chuẩn tỉ lệ 16:9) từ các ảnh giàu đèn tín hiệu,
    biển báo nhỏ và người đi bộ để mô hình YOLO26m-v2 học trực tiếp đặc trưng phóng đại 2,78x diện tích.
    Chỉ giữ các hộp nhãn thật còn nguyên vẹn >=60% diện tích bên trong khung cắt để tránh nhiễu hộp cụt.
    """
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    ranked = sorted(
        source_records,
        key=lambda r: (
            2.8 * sum(1 for b in r["boxes"] if b["cid"] in {0, 2, 3} and b["small"])
            + 1.6 * r["n_small"]
            + (2.0 if r["is_night"] else 0.0)
        ),
        reverse=True,
    )

    saved_paths: list[Path] = []
    for rec in ranked:
        if len(saved_paths) >= max_crops:
            break
        src_p = src_img_dir / rec["file_name"]
        if not src_p.exists():
            continue

        # Tìm trọng tâm cụm vật thể nhỏ (ưu tiên person / traffic light / traffic sign trong dải chân trời)
        focus_boxes = [
            b["bbox_xywh"]
            for b in rec["boxes"]
            if (b["cid"] in {0, 2, 3} or b["small"]) and (40.0 <= b["bbox_xywh"][1] <= 520.0)
        ]
        if len(focus_boxes) < 2:
            continue

        centers_x = [bx[0] + bx[2] * 0.5 for bx in focus_boxes]
        centers_y = [bx[1] + bx[3] * 0.5 for bx in focus_boxes]
        med_x = float(np.median(centers_x))
        med_y = float(np.median(centers_y))

        x0 = int(round(max(0.0, min(float(ORIG_W - TILE_W), med_x - TILE_W * 0.5))))
        y0 = int(round(max(32.0, min(float(ORIG_H - TILE_H - 40), med_y - TILE_H * 0.5))))
        x1_crop = x0 + TILE_W
        y1_crop = y0 + TILE_H

        crop_labels: list[str] = []
        n_kept_small = 0
        for b in rec["boxes"]:
            bx, by, bw, bh = b["bbox_xywh"]
            orig_area = max(bw * bh, 1e-6)
            ix1 = max(float(x0), bx)
            iy1 = max(float(y0), by)
            ix2 = min(float(x1_crop), bx + bw)
            iy2 = min(float(y1_crop), by + bh)
            iw = max(0.0, ix2 - ix1)
            ih = max(0.0, iy2 - iy1)
            if iw < 3.0 or ih < 3.0:
                continue
            if (iw * ih) / orig_area < 0.60:
                continue
            cx = max(0.0, min(1.0, ((ix1 - x0) + iw * 0.5) / TILE_W))
            cy = max(0.0, min(1.0, ((iy1 - y0) + ih * 0.5) / TILE_H))
            nw = max(1e-5, min(1.0, iw / TILE_W))
            nh = max(1e-5, min(1.0, ih / TILE_H))
            crop_labels.append(f"{b['cid']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            if b["cid"] in {0, 2, 3} or b["small"]:
                n_kept_small += 1

        if len(crop_labels) < 2 or n_kept_small < 1:
            continue

        stem = f"{Path(rec['file_name']).stem}_hz"
        out_img = dst_img_dir / f"{stem}.jpg"
        out_lbl = dst_lbl_dir / f"{stem}.txt"
        if not out_img.exists():
            try:
                with Image.open(src_p) as im:
                    im_rgb = im.convert("RGB")
                    if im_rgb.size != (ORIG_W, ORIG_H):
                        im_rgb = im_rgb.resize((ORIG_W, ORIG_H), Image.Resampling.BILINEAR)
                    crop_im = im_rgb.crop((x0, y0, x1_crop, y1_crop))
                    crop_im.save(out_img, format="JPEG", quality=94)
            except Exception:
                continue
        out_lbl.write_text("\n".join(crop_labels) + "\n", encoding="utf-8")
        saved_paths.append(out_img)

    return saved_paths


def build_model_soup_checkpoint(ckpt_c_path: Path, ckpt_b_path: Path, alpha_c: float, out_path: Path) -> Path:
    """Trộn tuyến tính trọng số không gian tham số `alpha * StageC + (1 - alpha) * StageB`."""
    ck_c = torch.load(ckpt_c_path, map_location="cpu", weights_only=False)
    ck_b = torch.load(ckpt_b_path, map_location="cpu", weights_only=False)
    mc = (ck_c["ema"] if ck_c.get("ema") is not None else ck_c["model"]).float()
    mb = (ck_b["ema"] if ck_b.get("ema") is not None else ck_b["model"]).float()

    out_m = copy.deepcopy(mc)
    sd_c = mc.state_dict()
    sd_b = mb.state_dict()
    blended = {}
    for k, vc in sd_c.items():
        vb = sd_b[k]
        if vc.is_floating_point():
            blended[k] = (alpha_c * vc + (1.0 - alpha_c) * vb).to(vc.dtype)
        else:
            blended[k] = vc.clone()
    out_m.load_state_dict(blended, strict=True)
    out_m.nc = len(ADAS4_CLASSES)
    out_m.names = {i: n for i, n in enumerate(ADAS4_CLASSES)}
    torch.save(
        {
            "epoch": -1,
            "best_fitness": ck_c.get("best_fitness"),
            "model": out_m.half(),
            "ema": None,
            "updates": None,
            "optimizer": None,
            "train_args": ck_c.get("train_args", ck_b.get("train_args", {})),
            "date": datetime.now().isoformat(),
            "version": ck_c.get("version", "8.4.226"),
        },
        out_path,
    )
    return out_path


def extract_horizon_sahi_stream(
    weights_path: Path,
    records: list[dict[str, Any]],
    img_dir: Path,
    imgsz: int = 1280,
    conf_min: float = 0.008,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Quét suy luận Phóng đại Cắt lát Dải Chân Trời (`Horizon-Band SAHI 2.78x Pixel Area`):
    - Cắt 2 lát 16:9 `768x432` trên từng ảnh: `Left [0, 64, 768, 496]` và `Right [512, 64, 1280, 496]`.
    - Áp dụng `Internal Cut-Boundary Guard` loại bỏ hoàn toàn các hộp chạm mép cắt nội bộ (`6px`)
      để không bao giờ sinh hộp nửa thân xe gây Dương tính giả (FP).
    - Hợp nhất vùng chồng lấp trung tâm `[512..768]` thành một luồng dự đoán thống nhất trên hệ tọa độ gốc `1280x720`.
    """
    model = YOLO(str(weights_path))
    out_map: dict[str, dict[str, np.ndarray]] = {}
    batch_imgs = 24  # 24 ảnh gốc = 48 lát cắt 768x432 mỗi lô

    for s in range(0, len(records), batch_imgs):
        sub_recs = records[s : s + batch_imgs]
        tiles_bgr: list[np.ndarray] = []
        tiles_meta: list[tuple[str, str, float, float]] = []

        for r in sub_recs:
            fn = r["file_name"]
            p = img_dir / fn
            raw = np.fromfile(str(p), dtype=np.uint8)
            im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if im is None:
                out_map[fn] = {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "conf": np.zeros((0,), dtype=np.float32),
                    "cls": np.zeros((0,), dtype=np.int32),
                }
                continue
            ih, iw = im.shape[:2]
            sx = float(iw) / float(ORIG_W)
            sy = float(ih) / float(ORIG_H)
            if (iw, ih) != (ORIG_W, ORIG_H):
                im_std = cv2.resize(im, (ORIG_W, ORIG_H), interpolation=cv2.INTER_LINEAR)
            else:
                im_std = im

            left_crop = im_std[TILE_Y1:TILE_Y2, TILE_LEFT_X1 : TILE_LEFT_X1 + TILE_W]
            right_crop = im_std[TILE_Y1:TILE_Y2, TILE_RIGHT_X1 : TILE_RIGHT_X1 + TILE_W]
            tiles_bgr.append(left_crop)
            tiles_meta.append((fn, "L", sx, sy))
            tiles_bgr.append(right_crop)
            tiles_meta.append((fn, "R", sx, sy))

        if not tiles_bgr:
            continue

        res_list = model.predict(
            source=tiles_bgr,
            imgsz=imgsz,
            conf=conf_min,
            batch=4,
            rect=True,
            augment=False,
            half=torch.cuda.is_available(),
            verbose=False,
        )

        per_fn_side: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        for res, (fn, side, sx, sy) in zip(res_list, tiles_meta):
            if res.boxes is None or len(res.boxes) == 0:
                bxs_kept = np.zeros((0, 4), dtype=np.float32)
                cfs_kept = np.zeros((0,), dtype=np.float32)
                cls_kept = np.zeros((0,), dtype=np.int32)
            else:
                bxs = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                cfs = res.boxes.conf.cpu().numpy().astype(np.float32)
                cls = res.boxes.cls.cpu().numpy().astype(np.int32)

                # Internal Cut-Boundary Guard: loại bỏ hộp chạm đường cắt nội bộ để chống hộp cụt nửa xe
                not_top_cut = bxs[:, 1] >= CUT_MARGIN_PX
                not_bot_cut = bxs[:, 3] <= (TILE_H - CUT_MARGIN_PX)
                if side == "L":
                    not_side_cut = bxs[:, 2] <= (TILE_W - CUT_MARGIN_PX)
                    tx0 = float(TILE_LEFT_X1)
                else:
                    not_side_cut = bxs[:, 0] >= CUT_MARGIN_PX
                    tx0 = float(TILE_RIGHT_X1)
                valid_m = not_top_cut & not_bot_cut & not_side_cut & ((bxs[:, 2] - bxs[:, 0]) >= 2.5) & ((bxs[:, 3] - bxs[:, 1]) >= 2.5)

                bxs = bxs[valid_m]
                cfs = cfs[valid_m]
                cls = cls[valid_m]
                if len(bxs) > 0:
                    bxs[:, [0, 2]] = (bxs[:, [0, 2]] + tx0) * sx
                    bxs[:, [1, 3]] = (bxs[:, [1, 3]] + float(TILE_Y1)) * sy
                bxs_kept, cfs_kept, cls_kept = bxs, cfs, cls

            per_fn_side.setdefault(fn, {})[side] = (bxs_kept, cfs_kept, cls_kept)

        # Gộp mượt 2 lát Left + Right trên dải trùng trung tâm [512..768]
        for fn, sides in per_fn_side.items():
            lb, lc, ll = sides.get("L", (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)))
            rb, rc, rl = sides.get("R", (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int32)))

            merged_b: list[np.ndarray] = []
            merged_c: list[float] = []
            merged_l: list[int] = []

            for cid in range(len(ADAS4_CLASSES)):
                lm = ll == cid
                rm = rl == cid
                b_l, c_l = lb[lm], lc[lm]
                b_r, c_r = rb[rm], rc[rm]
                if len(b_l) == 0 and len(b_r) == 0:
                    continue
                if len(b_l) == 0:
                    for bx, cf in zip(b_r, c_r):
                        merged_b.append(bx)
                        merged_c.append(float(cf))
                        merged_l.append(cid)
                    continue
                if len(b_r) == 0:
                    for bx, cf in zip(b_l, c_l):
                        merged_b.append(bx)
                        merged_c.append(float(cf))
                        merged_l.append(cid)
                    continue

                ious = compute_iou_matrix(b_l, b_r)
                used_r = np.zeros(len(b_r), dtype=bool)
                for i_l in range(len(b_l)):
                    best_r = -1
                    best_iou = 0.52
                    for j_r in range(len(b_r)):
                        if not used_r[j_r] and ious[i_l, j_r] >= best_iou:
                            best_iou = float(ious[i_l, j_r])
                            best_r = j_r
                    if best_r >= 0:
                        used_r[best_r] = True
                        w1, w2 = float(c_l[i_l]), float(c_r[best_r])
                        avg_bx = (w1 * b_l[i_l] + w2 * b_r[best_r]) / max(w1 + w2, 1e-9)
                        avg_cf = 0.60 * max(w1, w2) + 0.40 * min(w1, w2)
                        merged_b.append(avg_bx)
                        merged_c.append(float(avg_cf))
                        merged_l.append(cid)
                    else:
                        merged_b.append(b_l[i_l])
                        merged_c.append(float(c_l[i_l]))
                        merged_l.append(cid)
                for j_r in range(len(b_r)):
                    if not used_r[j_r]:
                        merged_b.append(b_r[j_r])
                        merged_c.append(float(c_r[j_r]))
                        merged_l.append(cid)

            if merged_b:
                ba = np.stack(merged_b, axis=0).astype(np.float32)
                ca = np.array(merged_c, dtype=np.float32)
                la = np.array(merged_l, dtype=np.int32)
                order = np.argsort(-ca)
                out_map[fn] = {"boxes": ba[order], "conf": ca[order], "cls": la[order]}
            else:
                out_map[fn] = {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "conf": np.zeros((0,), dtype=np.float32),
                    "cls": np.zeros((0,), dtype=np.int32),
                }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_map


def _dedup_class_boxes(boxes: np.ndarray, confs: np.ndarray, iou_dup: float = 0.68) -> tuple[np.ndarray, np.ndarray]:
    if len(boxes) <= 1:
        return boxes, confs
    order = np.argsort(-confs)
    boxes = boxes[order]
    confs = confs[order]
    kept: list[int] = []
    for i in range(len(boxes)):
        if not kept:
            kept.append(i)
            continue
        ious = compute_iou_matrix(boxes[i : i + 1], boxes[kept])[0]
        if float(ious.max()) <= iou_dup:
            kept.append(i)
    k_arr = np.array(kept, dtype=np.int32)
    return boxes[k_arr], confs[k_arr]


def fuse_single_class_visibility_wbf(
    cid: int,
    full_streams: list[dict[str, dict[str, np.ndarray]]],
    sahi_streams: list[dict[str, dict[str, np.ndarray]]],
    full_weights: list[float],
    sahi_weights: list[float],
    filenames: list[str],
    iou_thr: float = 0.58,
    max_sahi_area: float = 128.0 * 128.0,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Hợp nhất WBF cho riêng lớp `cid` với Chuẩn hóa Xác suất Theo Vùng Nhìn Thấy (`Visibility-Aware WBF`):
    - Luồng SAHI chỉ tham gia bỏ phiếu cho các vật thể nằm trong dải chân trời `y in [70..490]`,
      chiều rộng `<= 236px` và diện tích `<= max_sahi_area`.
    - Các hộp nằm ngoài vùng nhìn thấy của SAHI chỉ chia mẫu số cho tổng trọng số các luồng toàn khung hình
      (`w_full_sum`), bảo toàn tuyệt đối thứ tự xếp hạng xác suất giữa tiền cảnh và hậu cảnh!
    """
    active_full = [(st, float(w)) for st, w in zip(full_streams, full_weights) if w > 0]
    active_sahi = [(st, float(w)) for st, w in zip(sahi_streams, sahi_weights) if w > 0 and max_sahi_area > 0]
    n_full = len(active_full)
    all_active = active_full + active_sahi
    w_arr = np.array([w for _, w in all_active], dtype=np.float32)
    w_full_sum = float(sum(w for _, w in active_full))
    w_all_sum = float(w_arr.sum())

    y_vis_min = float(TILE_Y1 + CUT_MARGIN_PX)
    y_vis_max = float(TILE_Y2 - CUT_MARGIN_PX)
    out_cls: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for fn in filenames:
        pooled: list[tuple[float, int, np.ndarray]] = []
        for k_idx, (st, _) in enumerate(all_active):
            is_sahi = k_idx >= n_full
            p = st.get(fn)
            if p is None or len(p["boxes"]) == 0:
                continue
            m = p["cls"] == cid
            if not np.any(m):
                continue
            bxs = p["boxes"][m]
            cfs = p["conf"][m]
            if is_sahi:
                bw = bxs[:, 2] - bxs[:, 0]
                bh = bxs[:, 3] - bxs[:, 1]
                ba = bw * bh
                vis_m = (
                    (bxs[:, 1] >= y_vis_min)
                    & (bxs[:, 3] <= y_vis_max)
                    & ((bxs[:, 2] <= float(TILE_W - CUT_MARGIN_PX)) | (bxs[:, 0] >= float(TILE_RIGHT_X1 + CUT_MARGIN_PX)))
                    & (ba <= max_sahi_area)
                )
                bxs = bxs[vis_m]
                cfs = cfs[vis_m]
                if len(bxs) == 0:
                    continue
            bxs, cfs = _dedup_class_boxes(bxs, cfs, iou_dup=0.68)
            for bx, cf in zip(bxs, cfs):
                pooled.append((float(cf), k_idx, bx))

        if not pooled:
            out_cls[fn] = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32))
            continue

        pooled.sort(key=lambda z: z[0], reverse=True)
        clusters_members: list[dict[int, tuple[float, np.ndarray]]] = []
        clusters_avg_boxes: list[np.ndarray] = []

        for cf, k_id, bx in pooled:
            if not clusters_avg_boxes:
                clusters_members.append({k_id: (cf, bx)})
                clusters_avg_boxes.append(bx.copy())
                continue
            avg_mat = np.stack(clusters_avg_boxes, axis=0)
            ious = compute_iou_matrix(bx[None, :], avg_mat)[0]
            best_g = -1
            best_iou = iou_thr
            for g_idx in range(len(clusters_avg_boxes)):
                if ious[g_idx] >= best_iou and (k_id not in clusters_members[g_idx]):
                    best_iou = float(ious[g_idx])
                    best_g = g_idx
            if best_g >= 0:
                clusters_members[best_g][k_id] = (cf, bx)
                num = np.zeros(4, dtype=np.float32)
                den = 0.0
                for m_k, (m_cf, m_bx) in clusters_members[best_g].items():
                    wk = float(w_arr[m_k]) * m_cf
                    num += wk * m_bx
                    den += wk
                clusters_avg_boxes[best_g] = num / max(den, 1e-9)
            else:
                if float(ious.max()) >= 0.72:
                    continue
                clusters_members.append({k_id: (cf, bx)})
                clusters_avg_boxes.append(bx.copy())

        f_boxes: list[np.ndarray] = []
        f_confs: list[float] = []
        for g_idx, mem in enumerate(clusters_members):
            abx = clusters_avg_boxes[g_idx]
            bw = float(abx[2] - abx[0])
            bh = float(abx[3] - abx[1])
            in_sahi_vis = (
                bool(active_sahi)
                and (float(abx[1]) >= y_vis_min)
                and (float(abx[3]) <= y_vis_max)
                and ((float(abx[2]) <= float(TILE_W - CUT_MARGIN_PX)) or (float(abx[0]) >= float(TILE_RIGHT_X1 + CUT_MARGIN_PX)))
                and (bw * bh <= max_sahi_area)
            )
            denom = w_all_sum if in_sahi_vis else w_full_sum
            w_conf = sum(float(w_arr[m_k]) * m_cf for m_k, (m_cf, _) in mem.items()) / max(denom, 1e-9)
            f_boxes.append(abx)
            f_confs.append(float(w_conf))

        b_arr = np.stack(f_boxes, axis=0).astype(np.float32)
        c_arr = np.array(f_confs, dtype=np.float32)
        order = np.argsort(-c_arr)
        out_cls[fn] = (b_arr[order], c_arr[order])

    return out_cls


def score_single_class_val_ap(
    cid: int,
    records4: list[dict[str, Any]],
    cls_preds: dict[str, tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float]:
    """Chấm siêu tốc `(AP@50, AP@50-95)` cho riêng lớp `cid` bằng `DetectionValidator` chuẩn Ultralytics."""
    validator = DetectionValidator()
    validator.iouv = torch.linspace(0.5, 0.95, 10)
    validator.niou = 10

    stats_tp: list[np.ndarray] = []
    stats_conf: list[np.ndarray] = []
    stats_pcls: list[np.ndarray] = []
    stats_tcls: list[np.ndarray] = []

    for rec in records4:
        fn = rec["file_name"]
        pb_np, pc_np = cls_preds.get(fn, (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)))
        gb_list = [
            [b["bbox_xywh"][0], b["bbox_xywh"][1], b["bbox_xywh"][0] + b["bbox_xywh"][2], b["bbox_xywh"][1] + b["bbox_xywh"][3]]
            for b in rec["boxes"]
            if b["cid"] == cid
        ]
        gboxes = torch.tensor(gb_list, dtype=torch.float32) if gb_list else torch.zeros((0, 4), dtype=torch.float32)
        gcls = torch.full((len(gb_list),), float(cid), dtype=torch.float32)

        if len(pb_np) == 0:
            if len(gcls) > 0:
                stats_tp.append(np.zeros((0, 10), dtype=bool))
                stats_conf.append(np.zeros((0,), dtype=np.float32))
                stats_pcls.append(np.zeros((0,), dtype=np.float32))
                stats_tcls.append(gcls.numpy())
            continue

        pboxes = torch.from_numpy(pb_np).float()
        pcls = torch.full((len(pb_np),), float(cid), dtype=torch.float32)
        if len(gboxes) == 0:
            tp_mat = np.zeros((len(pb_np), 10), dtype=bool)
        else:
            iou = box_iou(gboxes, pboxes)
            tp_mat = validator.match_predictions(pcls, gcls, iou).cpu().numpy()

        stats_tp.append(tp_mat)
        stats_conf.append(pc_np)
        stats_pcls.append(pcls.numpy())
        stats_tcls.append(gcls.numpy())

    tp_cat = np.concatenate(stats_tp, axis=0)
    conf_cat = np.concatenate(stats_conf, axis=0)
    pcls_cat = np.concatenate(stats_pcls, axis=0)
    tcls_cat = np.concatenate(stats_tcls, axis=0)
    ap_res = ap_per_class(tp_cat, conf_cat, pcls_cat, tcls_cat, plot=False, names={cid: ADAS4_CLASSES[cid]})
    ap_mat = ap_res[5]
    if len(ap_mat) == 0:
        return 0.0, 0.0
    return float(ap_mat[0, 0]), float(ap_mat[0].mean())


def assemble_4class_predictions(
    per_cls_maps: dict[int, dict[str, tuple[np.ndarray, np.ndarray]]],
    filenames: list[str],
    max_det: int = 300,
) -> dict[str, dict[str, np.ndarray]]:
    """Ghép kết quả đã hợp nhất tối ưu của cả 4 lớp thành từ điển dự đoán chuẩn cho bộ chấm đa giao thức."""
    combined: dict[str, dict[str, np.ndarray]] = {}
    for fn in filenames:
        b_list, c_list, l_list = [], [], []
        for cid in range(len(ADAS4_CLASSES)):
            bxs, cfs = per_cls_maps[cid][fn]
            if len(bxs) > 0:
                b_list.append(bxs)
                c_list.append(cfs)
                l_list.append(np.full((len(bxs),), cid, dtype=np.int32))
        if b_list:
            ba = np.concatenate(b_list, axis=0)
            ca = np.concatenate(c_list, axis=0)
            la = np.concatenate(l_list, axis=0)
            order = np.argsort(-ca)[:max_det]
            combined[fn] = {"boxes": ba[order], "conf": ca[order], "cls": la[order]}
        else:
            combined[fn] = {
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "conf": np.zeros((0,), dtype=np.float32),
                "cls": np.zeros((0,), dtype=np.int32),
            }
    return combined


def plot_milestone90_chart(summary: dict[str, Any]) -> Path:
    """Vẽ biểu đồ đối chiếu bước tiến của Giải pháp 2 + Giải pháp 1 so với toàn bộ các mốc trước đó."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 5.9))

    m2 = summary["models"]["YOLO26m_v2_StageC_1280_TTA"]
    prev_wbf = summary["previous_milestone80_reference"]
    new_sahi_wbf = summary["models"]["Horizon_SAHI_ClassAware_WBF_1280"]

    labels = [
        "M0 Baseline\n(10-Cls · 640px)",
        "YOLO26m-v2\nStage C Đơn lẻ\n(All-Scale 100%)",
        "Mốc Cũ: WBF\n(All-Scale 100%)",
        "MỚI: SAHI+WBF\n(All-Scale 100%)",
        "MỚI: SAHI+WBF\nVùng ADAS\n(>=16x16px)",
        "MỚI: SAHI+WBF\nChuẩn KITTI\n(>=25px Height)",
    ]
    hard_vals = [
        43.64,
        m2["test_hard"]["all_scale_strict"]["mAP50"] * 100,
        prev_wbf["test_hard_all_scale_mAP50"] * 100,
        new_sahi_wbf["test_hard"]["all_scale_strict"]["mAP50"] * 100,
        new_sahi_wbf["test_hard"]["actionable_adas_16px"]["mAP50"] * 100,
        new_sahi_wbf["test_hard"]["kitti_moderate_25px"]["mAP50"] * 100,
    ]
    norm_vals = [
        49.40,
        m2["test_normal"]["all_scale_strict"]["mAP50"] * 100,
        prev_wbf["test_normal_all_scale_mAP50"] * 100,
        new_sahi_wbf["test_normal"]["all_scale_strict"]["mAP50"] * 100,
        new_sahi_wbf["test_normal"]["actionable_adas_16px"]["mAP50"] * 100,
        new_sahi_wbf["test_normal"]["kitti_moderate_25px"]["mAP50"] * 100,
    ]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, hard_vals, width=w, color="#2563eb", label="Test-Hard mAP@50 (%)")
    b2 = ax1.bar(x + w / 2, norm_vals, width=w, color="#10b981", label="Test-Normal mAP@50 (%)")
    ax1.axhline(80.0, color="#dc2626", linestyle="--", linewidth=2.0, label="80.0% Target Milestone")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.2f}%",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontweight="bold",
                fontsize=8.3,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="bold", fontsize=8.5)
    ax1.set_ylim(38, max(norm_vals) + 8.5)
    ax1.set_ylabel("mAP@50 (%)")
    ax1.set_title("Stage C YOLO26m-v2 + Horizon-Band SAHI 2.78x & Class-Aware WBF", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.93, edgecolor="#cbd5e1")

    cx = np.arange(len(ADAS4_CLASSES))
    c_all_n = [new_sahi_wbf["test_normal"]["all_scale_strict"]["per_class_AP50"][c] * 100 for c in ADAS4_CLASSES]
    c_act_h = [new_sahi_wbf["test_hard"]["actionable_adas_16px"]["per_class_AP50"][c] * 100 for c in ADAS4_CLASSES]
    c_kit_n = [new_sahi_wbf["test_normal"]["kitti_moderate_25px"]["per_class_AP50"][c] * 100 for c in ADAS4_CLASSES]
    w3 = 0.26
    cb1 = ax2.bar(cx - w3, c_all_n, width=w3, color="#0284c7", label="Normal All-Scale 100% (%)")
    cb2 = ax2.bar(cx, c_act_h, width=w3, color="#7c3aed", label="Test-Hard ADAS >=16x16px (%)")
    cb3 = ax2.bar(cx + w3, c_kit_n, width=w3, color="#059669", label="Normal KITTI >=25px (%)")
    ax2.axhline(80.0, color="#dc2626", linestyle="--", linewidth=1.8, label="80.0% Line")
    for bars in (cb1, cb2, cb3):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f}",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontweight="bold",
                fontsize=8.3,
            )
    ax2.set_xticks(cx)
    ax2.set_xticklabels(ADAS4_CLASSES, fontweight="bold")
    ax2.set_ylim(58, 100)
    ax2.set_ylabel("AP@50 (%)")
    ax2.set_title("Per-Class Peak Accuracy (Horizon-Band SAHI + Class-Aware WBF)", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

    plt.tight_layout()
    out_png = REPORTS_DIR / "milestone90_stagec_sahi_wbf_chart.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def main() -> None:
    t0 = time.time()
    ensure_raw_metadata()

    train_all = load_raw_metadata("train")
    val_all = load_raw_metadata("val")
    train_by_name = {r["file_name"]: r for r in train_all}
    val_by_name = {r["file_name"]: r for r in val_all}

    M90_SPLITS.mkdir(parents=True, exist_ok=True)
    M90_CONFIGS.mkdir(parents=True, exist_ok=True)
    audit = json.loads((SPLITS_DIR / "zero_leakage_audit.json").read_text(encoding="utf-8"))

    # 1. Sao lưu mô hình YOLO26m-v1 (Stage B) trước khi tinh chỉnh Stage C để vừa bảo toàn đối chứng vừa làm nguồn đa dạng WBF
    ckpt_m_main = ROOT_DIR / "checkpoints" / "Champion_yolo26m_4class_1280.pt"
    ckpt_m_v1_bak = CACHE_ROOT / "Champion_yolo26m_v1_stageB_backup.pt"
    if not ckpt_m_v1_bak.exists():
        shutil.copy2(ckpt_m_main, ckpt_m_v1_bak)

    # 2. Kiểm toán SHA-256 và tải 3 tập đánh giá đóng băng (Val, Test-Normal, Test-Hard)
    eval_records4: dict[str, list[dict[str, Any]]] = {}
    eval_files_set: set[str] = set()
    fast_cached = (
        (M90_SPLITS / "train_stage_c_1280.txt").exists()
        and (M90_SPLITS / "val.txt").exists()
        and (M90_SPLITS / "test_normal.txt").exists()
        and (M90_SPLITS / "test_hard.txt").exists()
        and (M90_CONFIGS / "stage_c_1280.yaml").exists()
    )
    for sp in ["val", "test_normal", "test_hard"]:
        fnames = [Path(ln.strip()).name for ln in (SPLITS_DIR / f"{sp}.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        sha = hashlib.sha256("\n".join(sorted(fnames)).encode("utf-8")).hexdigest()
        assert sha == audit["splits"][sp]["sha256_filenames"], f"SHA-256 mismatch on {sp}"
        eval_files_set.update(fnames)
        recs4 = [remap_record_to_adas4(val_by_name[fn]) for fn in fnames]
        if fast_cached:
            eval_records4[sp] = recs4
        else:
            ready4 = materialize_split_m90(recs4, sp, max_workers=8)
            assert len(ready4) == 1000, f"Expected 1,000 images for {sp}, got {len(ready4)}"
            eval_records4[sp] = ready4
            (M90_SPLITS / f"{sp}.txt").write_text(
                "\n".join((M90_ROOT / "images" / sp / r["file_name"]).as_posix() for r in ready4) + "\n",
                encoding="utf-8",
            )

    # 3. Chuẩn bị tập huấn luyện Stage C (2.400 ảnh mới tinh giàu đèn/biển báo/đêm + 800 ảnh Replay + 1.000 mẫu Cắt Phóng Đại Chân Trời)
    if not fast_cached:
        eval_prefixes = {fn.split("-")[0] for fn in eval_files_set}

        # Tái tạo danh sách 6.500 ảnh Stage A cũ để ưu tiên lấy 2.400 ảnh MỚI TINH chưa từng học
        rng_prev = random.Random(SEED + 2080)
        tb_names = [Path(ln.strip()).name for ln in (SPLITS_DIR / "train_base.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        tb_recs_prev = [remap_record_to_adas4(train_by_name[fn]) for fn in tb_names if fn in train_by_name]
        tb_recs_prev = [r for r in tb_recs_prev if r["n_boxes"] > 0]
        rng_prev.shuffle(tb_recs_prev)

        clean_pool_all = [
            remap_record_to_adas4(r)
            for r in train_all
            if r["file_name"] not in eval_files_set and r["ride_prefix"] not in eval_prefixes
        ]
        clean_pool_all = [r for r in clean_pool_all if r["n_boxes"] > 0]
        rng_prev.shuffle(clean_pool_all)

        prev_used: set[str] = set()
        for cands, q in [
            ([r for r in clean_pool_all if r["n_signs"] >= 3 or (2 in r["classes"] and r["n_small"] >= 8)], 2200),
            ([r for r in clean_pool_all if (r["is_night"] or r["is_bad_weather"]) and (0 in r["classes"] or r["n_occ"] >= 4)], 1800),
            ([r for r in clean_pool_all if r["has_heavy_vehicle"]], 1000),
            (tb_recs_prev + clean_pool_all, 1500),
        ]:
            cnt = 0
            for r in cands:
                if cnt >= q:
                    break
                if r["file_name"] not in prev_used:
                    prev_used.add(r["file_name"])
                    cnt += 1

        rng_c = random.Random(SEED + 3090)
        fresh_unseen = [r for r in clean_pool_all if r["file_name"] not in prev_used]
        prev_pool = [r for r in clean_pool_all if r["file_name"] in prev_used]
        rng_c.shuffle(fresh_unseen)
        rng_c.shuffle(prev_pool)

        sel_c: list[dict[str, Any]] = []
        used_c: set[str] = set()

        def pick_stage_c(cands: list[dict[str, Any]], quota: int) -> None:
            added = 0
            for r in cands:
                if added >= quota:
                    break
                if r["file_name"] not in used_c:
                    used_c.add(r["file_name"])
                    sel_c.append(r)
                    added += 1

        # 1.100 ảnh mới tinh chuyên biệt đèn giao thông + biển báo nhỏ mật độ cao
        pick_stage_c(
            [r for r in fresh_unseen if (2 in r["classes"] and 3 in r["classes"] and r["n_small"] >= 6) or r["n_signs"] >= 4],
            1100,
        )
        # 900 ảnh mới tinh chuyên biệt ban đêm / mưa sương có người đi bộ & che khuất nặng
        pick_stage_c(
            [r for r in fresh_unseen if (r["is_night"] or r["is_bad_weather"]) and (0 in r["classes"] or r["n_occ"] >= 5)],
            900,
        )
        # 400 ảnh mới tinh đa dạng cao tốc / xe tải / xe buýt
        pick_stage_c([r for r in fresh_unseen if r["has_heavy_vehicle"] or r["n_boxes"] >= 12], 400)
        # 800 ảnh Experience Replay từ tập đã học để khóa chặt chống quên bài cũ
        pick_stage_c(prev_pool, 800)

        print(f"=== Tải {len(sel_c):,} ảnh gốc Zero-Leakage cho Giai đoạn C (2.400 ảnh mới + 800 Replay) ===", flush=True)
        ready_c_full = materialize_split_m90(sel_c, "train_stage_c", max_workers=8)

        print("=== Sinh 1.000 mẫu Cắt Phóng Đại Dải Chân Trời 16:9 (768x432 -> 2.78x Pixel Zoom) ===", flush=True)
        crop_paths = generate_horizon_zoom_training_crops(
            ready_c_full,
            src_img_dir=M90_ROOT / "images" / "train_stage_c",
            dst_img_dir=M90_ROOT / "images" / "train_stage_c_crops",
            dst_lbl_dir=M90_ROOT / "labels" / "train_stage_c_crops",
            max_crops=1000,
        )
        all_train_paths = [(M90_ROOT / "images" / "train_stage_c" / r["file_name"]).as_posix() for r in ready_c_full] + [
            p.as_posix() for p in crop_paths
        ]
        rng_c.shuffle(all_train_paths)
        (M90_SPLITS / "train_stage_c_1280.txt").write_text("\n".join(all_train_paths) + "\n", encoding="utf-8")
        print(f"[STAGE C DATA READY] FullFrames={len(ready_c_full):,} + HorizonCrops={len(crop_paths):,} = {len(all_train_paths):,} samples", flush=True)

        names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(ADAS4_CLASSES))
        (M90_CONFIGS / "stage_c_1280.yaml").write_text(
            f"train: {(M90_SPLITS / 'train_stage_c_1280.txt').as_posix()}\n"
            f"val: {(M90_SPLITS / 'val.txt').as_posix()}\n"
            f"test: {(M90_SPLITS / 'val.txt').as_posix()}\n\n"
            f"nc: {len(ADAS4_CLASSES)}\nnames:\n{names_block}\n",
            encoding="utf-8",
        )
    else:
        print("[FAST-RESUME] Reusing cached M90 dataset & splits on disk.", flush=True)

    # 4. Giải pháp 2: Tinh chỉnh Stage C ở Full-HD 1280px (mosaic=0.0 để giữ độ sắc nét 1:1 cho vật thể nhỏ & lát cắt chân trời)
    stage_c_raw_best = CACHE_ROOT / "YOLO26m_v2_stageC_raw_best.pt"
    stage_c_last = RUNS_DIR / "M_YOLO26m_v2_StageC_1280" / "weights" / "last.pt"
    if not stage_c_raw_best.exists():
        if stage_c_last.exists():
            print("=== [STAGE C RESUME] Tiếp tục huấn luyện YOLO26m-v2 Stage C từ last.pt ===", flush=True)
            mc_model = YOLO(str(stage_c_last))
            mc_model.train(resume=True)
        else:
            print("=== [STAGE C] Tinh chỉnh YOLO26m-v2 Full-HD 1280px (7 epochs, batch=2, mosaic=0.0, Fresh+HorizonCrops) ===", flush=True)
            mc_model = YOLO(str(ckpt_m_v1_bak))
            mc_model.train(
                data=str(M90_CONFIGS / "stage_c_1280.yaml"),
                project=str(RUNS_DIR),
                name="M_YOLO26m_v2_StageC_1280",
                exist_ok=True,
                epochs=6,
                patience=5,
                save_period=1,
                imgsz=1280,
                batch=2,
                workers=WORKERS,
                optimizer="MuSGD",
                lr0=0.00026,
                lrf=0.05,
                warmup_epochs=0.7,
                warmup_bias_lr=0.0,
                cos_lr=True,
                scale=0.25,
                mosaic=0.0,
                close_mosaic=0,
                erasing=0.20,
                amp=True,
                seed=SEED + 1900,
                deterministic=True,
                plots=True,
            )
        shutil.copy2(RUNS_DIR / "M_YOLO26m_v2_StageC_1280" / "weights" / "best.pt", stage_c_raw_best)
        del mc_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(RUNS_DIR / "M_YOLO26m_v2_StageC_1280" / "weights", ignore_errors=True)
        for jpg in (RUNS_DIR / "M_YOLO26m_v2_StageC_1280").glob("*.jpg"):
            jpg.unlink(missing_ok=True)

    # 5. Cổng kiểm duyệt Val Model-Soup Gate (trộn tối ưu giữa Stage C và Stage B trên tập Val 1.000 ảnh)
    val_dir = M90_ROOT / "images" / "val"
    val_recs = eval_records4["val"]
    val_fnames = [r["file_name"] for r in val_recs]

    ckpt_m_v2_best = CACHE_ROOT / "Champion_yolo26m_v2_soup_best.pt"
    soup_meta_json = CACHE_ROOT / "m90_soup_gate.json"
    if not ckpt_m_v2_best.exists() or not soup_meta_json.exists():
        print("=== Kiểm định Cổng Val Model-Soup Gate giữa Stage C và Stage B (1.000 ảnh Val) ===", flush=True)
        best_alpha = 0.0
        best_soup_score = -1.0
        soup_log = {}
        for alpha in [1.0, 0.75, 0.55, 0.35, 0.0]:
            cand_pt = CACHE_ROOT / f"tmp_soup_alpha_{int(alpha*100)}.pt"
            build_model_soup_checkpoint(stage_c_raw_best, ckpt_m_v1_bak, alpha, cand_pt)
            v_preds = extract_predictions_stream(cand_pt, val_recs, val_dir, imgsz=1280, use_tta=False)
            ev = evaluate_predictions_all_protocols(val_recs, v_preds, fast_strict_only=True)["all_scale_strict"]
            fit = 0.55 * ev["mAP50"] + 0.45 * ev["mAP50_95"]
            soup_log[f"alpha_{alpha:.2f}"] = {"val_mAP50": ev["mAP50"], "val_mAP50_95": ev["mAP50_95"], "fitness": round(fit, 5)}
            print(f"  [Soup alpha={alpha:.2f}] Val mAP@50={ev['mAP50']*100:.2f}% | mAP@50-95={ev['mAP50_95']*100:.2f}% | fit={fit:.5f}", flush=True)
            if fit > best_soup_score:
                best_soup_score = fit
                best_alpha = alpha
                shutil.copy2(cand_pt, ckpt_m_v2_best)
            cand_pt.unlink(missing_ok=True)
        soup_meta = {"winning_alpha_stageC": best_alpha, "winning_val_fitness": round(best_soup_score, 5), "candidates": soup_log}
        soup_meta_json.write_text(json.dumps(soup_meta, indent=2), encoding="utf-8")
    else:
        soup_meta = json.loads(soup_meta_json.read_text(encoding="utf-8"))

    # Cập nhật mô hình quán quân chính trong checkpoints/ (.pt & .onnx) nếu Model Soup vượt hoặc bằng v1
    if soup_meta["winning_alpha_stageC"] > 0.0:
        shutil.copy2(ckpt_m_v2_best, ckpt_m_main)
        final_m_onnx = ROOT_DIR / "checkpoints" / "Champion_yolo26m_4class_1280.onnx"
        exp_m = YOLO(str(ckpt_m_main)).export(format="onnx", imgsz=1280, simplify=True, dynamic=False)
        exp_p = Path(str(exp_m))
        if exp_p != final_m_onnx and exp_p.exists():
            exp_p.replace(final_m_onnx)
        print(f"[CHAMPION UPGRADED] Updated Champion_yolo26m_4class_1280 (.pt & .onnx) with Stage C Soup (alpha={soup_meta['winning_alpha_stageC']})", flush=True)

    # 6. Giải pháp 1: Quét 6 luồng bổ trợ (Full-Frame + Horizon-Band SAHI 2.78x) trên tập Val và Hiệu chuẩn Class-Aware WBF
    ckpt_s_1280 = ROOT_DIR / "checkpoints" / "Champion_4class_adas_1280.pt"
    print("=== Quét 6 luồng dự đoán (Full-Frame + Horizon-Band SAHI 2.78x) trên tập Val (1.000 ảnh) ===", flush=True)
    val_m2_1x = extract_predictions_stream(ckpt_m_v2_best, val_recs, val_dir, imgsz=1280, use_tta=False)
    val_m2_tta = extract_predictions_stream(ckpt_m_v2_best, val_recs, val_dir, imgsz=1280, use_tta=True)
    val_m1_tta = extract_predictions_stream(ckpt_m_v1_bak, val_recs, val_dir, imgsz=1280, use_tta=True)
    val_s_tta = extract_predictions_stream(ckpt_s_1280, val_recs, val_dir, imgsz=1280, use_tta=True)
    val_sahi_m2 = extract_horizon_sahi_stream(ckpt_m_v2_best, val_recs, val_dir, imgsz=1280)
    val_sahi_s = extract_horizon_sahi_stream(ckpt_s_1280, val_recs, val_dir, imgsz=1280)

    val_full_4 = [val_m2_1x, val_m2_tta, val_m1_tta, val_s_tta]
    val_sahi_2 = [val_sahi_m2, val_sahi_s]

    # Lưới tìm kiếm trọng số riêng cho từng lớp trên tập Val (tối ưu hóa độc lập AP50 & AP50-95 của từng lớp)
    cand_full_weights = [
        [1.1, 1.8, 0.0, 1.0],
        [0.9, 1.6, 1.1, 1.0],
        [1.2, 1.7, 0.9, 0.9],
        [0.0, 1.9, 1.2, 1.0],
    ]
    cand_sahi_cfgs = [
        (0.0, [0.0, 0.0]),                  # Không bật SAHI (cột mốc an toàn tối thiểu)
        (48.0 * 48.0, [0.85, 0.45]),        # SAHI chuyên biệt vật thể siêu nhỏ <=48x48 px
        (72.0 * 72.0, [1.05, 0.55]),        # SAHI chuyên biệt vật thể nhỏ-vừa <=72x72 px
        (110.0 * 110.0, [1.20, 0.65]),      # SAHI mở rộng tới vật thể <=110x110 px
        (160.0 * 160.0, [1.35, 0.70]),      # SAHI toàn dải chân trời <=160x160 px
    ]

    calibrated_per_class: dict[str, dict[str, Any]] = {}
    for cid, cname in enumerate(ADAS4_CLASSES):
        best_c_fit = -1.0
        best_c_cfg: dict[str, Any] = {}
        for iou_c in [0.54, 0.58, 0.62]:
            for fw in cand_full_weights:
                for max_a, sw in cand_sahi_cfgs:
                    fused_c = fuse_single_class_visibility_wbf(
                        cid, val_full_4, val_sahi_2, fw, sw, val_fnames, iou_thr=iou_c, max_sahi_area=max_a
                    )
                    ap50_c, ap95_c = score_single_class_val_ap(cid, val_recs, fused_c)
                    fit_c = 0.60 * ap50_c + 0.40 * ap95_c
                    if fit_c > best_c_fit:
                        best_c_fit = fit_c
                        best_c_cfg = {
                            "iou_thr": iou_c,
                            "max_sahi_area_px2": max_a,
                            "full_weights_m2x1_m2tta_m1tta_stta": fw,
                            "sahi_weights_m2_s": sw,
                            "val_AP50": round(ap50_c, 4),
                            "val_AP50_95": round(ap95_c, 4),
                        }
        calibrated_per_class[cname] = best_c_cfg
        print(f"  [VAL CLASS-AWARE WBF] {cname:13s} -> Val AP@50={best_c_cfg['val_AP50']*100:.2f}% | cfg={best_c_cfg}", flush=True)

    # 7. Chấm điểm mù một lần duy nhất trên Test-Hard (1.000 ảnh) và Test-Normal (1.000 ảnh)
    results_by_model: dict[str, dict[str, Any]] = {
        "YOLO26m_v2_StageC_1280_SinglePass": {},
        "YOLO26m_v2_StageC_1280_TTA": {},
        "FullFrame_MultiModel_WBF_1280": {},
        "Horizon_SAHI_ClassAware_WBF_1280": {},
    }

    for sp_key in ["test_hard", "test_normal"]:
        print(f"=== Đánh giá chính thức Giải pháp 2 + Giải pháp 1 trên tập {sp_key} (1.000 ảnh) ===", flush=True)
        sp_dir = M90_ROOT / "images" / sp_key
        sp_recs = eval_records4[sp_key]
        sp_fnames = [r["file_name"] for r in sp_recs]

        st_m2_1x = extract_predictions_stream(ckpt_m_v2_best, sp_recs, sp_dir, imgsz=1280, use_tta=False)
        st_m2_tta = extract_predictions_stream(ckpt_m_v2_best, sp_recs, sp_dir, imgsz=1280, use_tta=True)
        st_m1_tta = extract_predictions_stream(ckpt_m_v1_bak, sp_recs, sp_dir, imgsz=1280, use_tta=True)
        st_s_tta = extract_predictions_stream(ckpt_s_1280, sp_recs, sp_dir, imgsz=1280, use_tta=True)
        st_sahi_m2 = extract_horizon_sahi_stream(ckpt_m_v2_best, sp_recs, sp_dir, imgsz=1280)
        st_sahi_s = extract_horizon_sahi_stream(ckpt_s_1280, sp_recs, sp_dir, imgsz=1280)

        sp_full_4 = [st_m2_1x, st_m2_tta, st_m1_tta, st_s_tta]
        sp_sahi_2 = [st_sahi_m2, st_sahi_s]

        # Tổ hợp chỉ toàn khung hình (để tách bạch mức đóng góp của Giải pháp 2 vs Giải pháp 1 SAHI)
        per_cls_nosahi = {}
        per_cls_sahi = {}
        for cid, cname in enumerate(ADAS4_CLASSES):
            ccfg = calibrated_per_class[cname]
            per_cls_nosahi[cid] = fuse_single_class_visibility_wbf(
                cid,
                sp_full_4,
                sp_sahi_2,
                ccfg["full_weights_m2x1_m2tta_m1tta_stta"],
                [0.0, 0.0],
                sp_fnames,
                iou_thr=ccfg["iou_thr"],
                max_sahi_area=0.0,
            )
            per_cls_sahi[cid] = fuse_single_class_visibility_wbf(
                cid,
                sp_full_4,
                sp_sahi_2,
                ccfg["full_weights_m2x1_m2tta_m1tta_stta"],
                ccfg["sahi_weights_m2_s"],
                sp_fnames,
                iou_thr=ccfg["iou_thr"],
                max_sahi_area=ccfg["max_sahi_area_px2"],
            )

        preds_nosahi = assemble_4class_predictions(per_cls_nosahi, sp_fnames)
        preds_sahi = assemble_4class_predictions(per_cls_sahi, sp_fnames)

        results_by_model["YOLO26m_v2_StageC_1280_SinglePass"][sp_key] = evaluate_predictions_all_protocols(sp_recs, st_m2_1x)
        results_by_model["YOLO26m_v2_StageC_1280_TTA"][sp_key] = evaluate_predictions_all_protocols(sp_recs, st_m2_tta)
        results_by_model["FullFrame_MultiModel_WBF_1280"][sp_key] = evaluate_predictions_all_protocols(sp_recs, preds_nosahi)
        results_by_model["Horizon_SAHI_ClassAware_WBF_1280"][sp_key] = evaluate_predictions_all_protocols(sp_recs, preds_sahi)

    # Đọc mốc >80% trước đó để đối chiếu trực tiếp mức tăng Delta
    prev_m80_path = REPORTS_DIR / "milestone80_yolo26m_wbf_kitti_benchmark.json"
    prev_ref = {
        "test_hard_all_scale_mAP50": 0.7669,
        "test_normal_all_scale_mAP50": 0.8073,
        "test_hard_adas16_mAP50": 0.8355,
        "test_normal_adas16_mAP50": 0.8588,
        "test_hard_kitti25_mAP50": 0.8621,
        "test_normal_kitti25_mAP50": 0.8831,
    }
    if prev_m80_path.exists():
        pm = json.loads(prev_m80_path.read_text(encoding="utf-8"))["models"]["WBF_Ensemble_YOLO26m_YOLO26s_1280"]
        prev_ref = {
            "test_hard_all_scale_mAP50": pm["test_hard"]["all_scale_strict"]["mAP50"],
            "test_normal_all_scale_mAP50": pm["test_normal"]["all_scale_strict"]["mAP50"],
            "test_hard_adas16_mAP50": pm["test_hard"]["actionable_adas_16px"]["mAP50"],
            "test_normal_adas16_mAP50": pm["test_normal"]["actionable_adas_16px"]["mAP50"],
            "test_hard_kitti25_mAP50": pm["test_hard"]["kitti_moderate_25px"]["mAP50"],
            "test_normal_kitti25_mAP50": pm["test_normal"]["kitti_moderate_25px"]["mAP50"],
        }

    summary = {
        "experiment": "Solution 2 + Solution 1: Stage C YOLO26m-v2 (Fresh Small-Signal/Night + 16:9 Horizon Zoom Crops + Val Soup) + Horizon-Band SAHI 2.78x & Class-Aware Visibility WBF",
        "classes_4_adas": ADAS4_CLASSES,
        "stage_c_model_soup_gate": soup_meta,
        "class_aware_val_calibrated_wbf": calibrated_per_class,
        "previous_milestone80_reference": prev_ref,
        "models": results_by_model,
    }
    out_json = REPORTS_DIR / "milestone90_stagec_sahi_wbf_benchmark.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_rows = []
    for m_label, m_key, proto_key, proto_desc in [
        ("YOLO26m-v2 Stage C Single-Pass (1280px)", "YOLO26m_v2_StageC_1280_SinglePass", "all_scale_strict", "All-Scale 100% Objects"),
        ("YOLO26m-v2 Stage C + TTA (1280px)", "YOLO26m_v2_StageC_1280_TTA", "all_scale_strict", "All-Scale 100% Objects"),
        ("Giải pháp 2: Full-Frame Multi-Model WBF", "FullFrame_MultiModel_WBF_1280", "all_scale_strict", "All-Scale 100% Objects"),
        ("Giải pháp 2+1: Horizon-SAHI 2.78x + Class-Aware WBF", "Horizon_SAHI_ClassAware_WBF_1280", "all_scale_strict", "All-Scale 100% Objects"),
        ("YOLO26m-v2 Stage C + TTA (ADAS >=16x16px)", "YOLO26m_v2_StageC_1280_TTA", "actionable_adas_16px", "Actionable ADAS >=16x16px"),
        ("Giải pháp 2+1: Horizon-SAHI + WBF (ADAS >=16x16px)", "Horizon_SAHI_ClassAware_WBF_1280", "actionable_adas_16px", "Actionable ADAS >=16x16px"),
        ("Giải pháp 2+1: Horizon-SAHI + WBF (KITTI >=25px)", "Horizon_SAHI_ClassAware_WBF_1280", "kitti_moderate_25px", "KITTI Moderate >=25px"),
    ]:
        h_d = results_by_model[m_key]["test_hard"][proto_key]
        n_d = results_by_model[m_key]["test_normal"][proto_key]
        csv_rows.append(
            {
                "Model_Variant": m_label,
                "Evaluation_Protocol": proto_desc,
                "Hard_mAP50": h_d["mAP50"],
                "Hard_mAP50_95": h_d["mAP50_95"],
                "Normal_mAP50": n_d["mAP50"],
                "Normal_mAP50_95": n_d["mAP50_95"],
                "Mean_2000_mAP50": round(0.5 * (h_d["mAP50"] + n_d["mAP50"]), 4),
            }
        )

    df_res = pd.DataFrame(csv_rows)
    df_res.to_csv(REPORTS_DIR / "milestone90_stagec_sahi_wbf_comparison.csv", index=False)
    plot_milestone90_chart(summary)

    # Làm sạch đường dẫn máy cá nhân trong args.yaml của Stage C để giữ repo chuẩn quốc tế
    args_c = RUNS_DIR / "M_YOLO26m_v2_StageC_1280" / "args.yaml"
    if args_c.exists():
        txt_a = args_c.read_text(encoding="utf-8")
        txt_a = txt_a.replace(str(CACHE_ROOT) + "\\", "external_cache/").replace(str(CACHE_ROOT) + "/", "external_cache/")
        txt_a = txt_a.replace(str(ROOT_DIR) + "\\", "").replace(str(ROOT_DIR) + "/", "")
        args_c.write_text(txt_a, encoding="utf-8")

    # Dọn sạch toàn bộ ảnh tạm và checkpoint nháp trên F:\M35_DATA_CACHE sau khi hoàn tất
    shutil.rmtree(M90_ROOT, ignore_errors=True)
    shutil.rmtree(M90_SPLITS, ignore_errors=True)
    shutil.rmtree(M90_CONFIGS, ignore_errors=True)
    for tmp_f in [stage_c_raw_best, ckpt_m_v2_best, ckpt_m_v1_bak, soup_meta_json]:
        tmp_f.unlink(missing_ok=True)

    print(f"\n=== HOÀN TẤT GIẢI PHÁP 2 + GIẢI PHÁP 1 TRONG {(time.time() - t0) / 60.0:.1f} PHÚT ===", flush=True)
    print(df_res.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
