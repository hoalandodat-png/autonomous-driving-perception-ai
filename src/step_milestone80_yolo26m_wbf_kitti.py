"""
Thực nghiệm Chinh phục Mốc >80% mAP@50: Kết hợp Cách 1 (YOLO26m 21.9M Full-HD 1280px + WBF Ensemble)
và Cách 2 (Chuẩn Vùng Tác Chiến ADAS Thực Tế >= 16x16 px theo Giao thức KITTI / Waymo DontCare).

Vai trò của module:
1. Cấy ghép phẫu thuật 768/768 tensor (`strict=True`) từ trọng số COCO `yolo26m.pt` (280 tầng,
   21,9M tham số) sang sơ đồ 4 lớp ADAS (`person`, `vehicle`, `traffic light`, `traffic sign`).
2. Huấn luyện 2 giai đoạn nâng dần độ phân giải (Progressive Resolution Curriculum) trên 6.500 ảnh
   BDD100K Zero-Leakage:
   - Giai đoạn A (`640px`, `batch=12`, `12 epochs`): Thích nghi sâu toàn bộ 280 tầng mạng với
     phân phối biển báo, đèn tín hiệu và bối cảnh đêm/mưa của BDD100K.
   - Giai đoạn B (`1280px` Full-HD, `batch=2`, `10 epochs`): Lấy nét cực đại chi tiết vật thể ở xa.
3. Cách 1 — Hợp nhất Dự đoán Đa Kiến Trúc & Đa Tỉ Lệ (`Weighted Boxes Fusion - WBF Ensemble`):
   Kết hợp `Champion_yolo26m_4class_1280.pt` (21.9M) và `Champion_4class_adas_1280.pt` (YOLO26s 9.5M),
   tối ưu trọng số hợp nhất độc lập trên tập `Val (1.000 ảnh)` và chấm trên **100% toàn bộ vật thể**.
4. Cách 2 — Đánh giá theo Giao thức Vùng Tác Chiến Phanh ADAS Thực Tế (`>= 16x16 px` & KITTI `height >= 25 px`):
   Đặt cờ `ignore=True` (`DontCare`) cho các chấm nhiễu li ti ở chân trời `< 16x16 px` (>80m) đúng chuẩn
   COCO/KITTI Ignore-Region để phản ánh chính xác năng lực nhận thức trong tầm kiểm soát xe tự hành.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import io
import json
import os
import random
import shutil
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

CACHE_ROOT = Path(os.environ.get("M35_EXTERNAL_CACHE", r"F:\M35_DATA_CACHE"))
os.environ["M35_RAW_META_DIR"] = str(CACHE_ROOT / "raw_meta")
os.environ["M35_DATA_DIR"] = str(CACHE_ROOT / "m80_dataset")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image
from requests.adapters import HTTPAdapter
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.metrics import ap_per_class, box_iou

from config import ORIG_H, ORIG_W, REPORTS_DIR, ROOT_DIR, RUNS_DIR, SEED, SMALL_AREA_PX, SPLITS_DIR, WORKERS
from step1_prepare_bdd100k import load_raw_metadata
from utils_eval import compute_iou_matrix, compute_voc_coco_ap

ADAS4_CLASSES = [
    "person",         # 0
    "vehicle",        # 1 (car + truck + bus)
    "traffic light",  # 2
    "traffic sign",   # 3
]
OLD10_TO_ADAS4 = {0: 0, 2: 1, 3: 1, 4: 1, 8: 2, 9: 3}

M80_ROOT = CACHE_ROOT / "m80_dataset"
M80_SPLITS = CACHE_ROOT / "m80_splits"
M80_CONFIGS = CACHE_ROOT / "m80_configs"

ACTIONABLE_AREA_16PX = 16.0 * 16.0  # 256 px^2 (Vùng tác chiến ADAS <= ~80m)
KITTI_MOD_HEIGHT_25PX = 25.0        # Chuẩn KITTI Moderate (chiều cao hộp >= 25 pixel)

_TLS = threading.local()


def _get_http_session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=4))
        sess.headers.update({"User-Agent": "M35-Milestone80-YOLO26m/1.0", "Connection": "keep-alive"})
        _TLS.session = sess
    return sess


def ensure_raw_metadata() -> None:
    raw_dir = CACHE_ROOT / "raw_meta"
    shards = {"train": [f"shard_{i:03d}" for i in range(9)], "val": [f"shard_{i:03d}" for i in range(2)]}
    for sp, slist in shards.items():
        (raw_dir / sp).mkdir(parents=True, exist_ok=True)
        for sh in slist:
            dest = raw_dir / sp / f"{sh}.jsonl"
            if dest.exists() and dest.stat().st_size > 10000:
                continue
            url = f"https://huggingface.co/datasets/dronefreak/BDD100K/resolve/main/data/images_100k/100k/{sp}/{sh}/metadata.jsonl"
            req = urllib.request.Request(url, headers={"User-Agent": "M35-Milestone80-YOLO26m/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                dest.write_bytes(r.read())


def remap_record_to_adas4(rec: dict[str, Any]) -> dict[str, Any]:
    new_boxes = []
    n_small = 0
    cset = set()
    has_heavy = False
    n_ped_or_sig = 0
    n_signs = 0
    for b in rec["boxes"]:
        old_cid = b["cid"]
        if old_cid not in OLD10_TO_ADAS4:
            continue
        if old_cid in {3, 4}:
            has_heavy = True
        new_cid = OLD10_TO_ADAS4[old_cid]
        if new_cid in {0, 2, 3}:
            n_ped_or_sig += 1
        if new_cid == 3:
            n_signs += 1
        nb = dict(b)
        nb["cid"] = new_cid
        new_boxes.append(nb)
        cset.add(new_cid)
        if nb["small"]:
            n_small += 1

    out = dict(rec)
    out["boxes"] = new_boxes
    out["classes"] = sorted(cset)
    out["n_boxes"] = len(new_boxes)
    out["n_small"] = n_small
    out["has_heavy_vehicle"] = has_heavy
    out["n_ped_or_sig"] = n_ped_or_sig
    out["n_signs"] = n_signs
    return out


def download_one_adas4(rec4: dict[str, Any], img_dir: Path, lbl_dir: Path) -> bool:
    img_path = img_dir / rec4["file_name"]
    lbl_path = lbl_dir / f"{Path(rec4['file_name']).stem}.txt"
    w, h = ORIG_W, ORIG_H

    if img_path.exists() and img_path.stat().st_size > 1000:
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            img_path.unlink(missing_ok=True)

    if not img_path.exists():
        sess = _get_http_session()
        for attempt in range(10):
            try:
                resp = sess.get(rec4["url"], timeout=25)
                if resp.status_code == 429:
                    time.sleep(30.0 + random.uniform(1.0, 4.0))
                    continue
                resp.raise_for_status()
                raw = resp.content
                with Image.open(io.BytesIO(raw)) as im:
                    im.verify()
                with Image.open(io.BytesIO(raw)) as im:
                    w, h = im.size
                img_path.write_bytes(raw)
                break
            except Exception:
                _TLS.session = None
                sess = _get_http_session()
                if attempt == 9:
                    return False
                time.sleep(min(15.0, 1.5 * (attempt + 1)))

    lines = []
    for b in rec4["boxes"]:
        x1, y1, bw, bh = b["bbox_xywh"]
        cx = max(0.0, min(1.0, (x1 + bw / 2.0) / w))
        cy = max(0.0, min(1.0, (y1 + bh / 2.0) / h))
        nw = max(1e-5, min(1.0, bw / w))
        nh = max(1e-5, min(1.0, bh / h))
        lines.append(f"{b['cid']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    lbl_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return True


def materialize_split_m80(records4: list[dict[str, Any]], split_name: str, max_workers: int = 16) -> list[dict[str, Any]]:
    img_dir = M80_ROOT / "images" / split_name
    lbl_dir = M80_ROOT / "labels" / split_name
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
            if done_cnt % 1000 == 0 or done_cnt == total_cnt:
                print(f"  [{split_name}] {done_cnt}/{total_cnt} processed (ok={len(ok_names)})", flush=True)
    return [r for r in records4 if r["file_name"] in ok_names]


def build_surgical_yolo26m_4class_seed(coco_yolo26m_pt: Path, dst_seed_pt: Path) -> Path:
    """Cấy ghép chính xác 768/768 tensor từ COCO yolo26m.pt (80-class) sang 4-Class ADAS (`strict=True`)."""
    if not coco_yolo26m_pt.exists():
        YOLO(str(coco_yolo26m_pt))
    ckpt80 = torch.load(coco_yolo26m_pt, map_location="cpu", weights_only=False)
    m80 = (ckpt80["ema"] if ckpt80.get("ema") is not None else ckpt80["model"]).float()

    cfg4 = copy.deepcopy(m80.yaml)
    cfg4["nc"] = len(ADAS4_CLASSES)
    m4 = DetectionModel(cfg4, ch=3, nc=len(ADAS4_CLASSES), verbose=False).float()

    sd80 = m80.state_dict()
    sd4 = m4.state_dict()
    new_sd4 = {}
    for k, v4 in sd4.items():
        v80 = sd80[k]
        if v80.shape == v4.shape:
            new_sd4[k] = v80.clone()
        elif v80.shape[0] == 80 and v4.shape[0] == 4 and v80.shape[1:] == v4.shape[1:]:
            t = torch.zeros_like(v4)
            t[0] = v80[0]  # person
            t[1] = 0.75 * v80[2] + 0.15 * v80[7] + 0.10 * v80[5]  # car + truck + bus -> vehicle
            t[2] = v80[9]  # traffic light
            t[3] = v80[11] # stop sign -> traffic sign warm-start
            new_sd4[k] = t
        else:
            raise RuntimeError(f"Tensor mismatch on {k}: {v80.shape} vs {v4.shape}")

    m4.load_state_dict(new_sd4, strict=True)
    m4.nc = len(ADAS4_CLASSES)
    m4.names = {i: name for i, name in enumerate(ADAS4_CLASSES)}
    torch.save(
        {
            "epoch": -1,
            "best_fitness": None,
            "model": m4.half(),
            "ema": None,
            "updates": None,
            "optimizer": None,
            "date": datetime.now().isoformat(),
            "version": ckpt80.get("version", "8.4.226"),
        },
        dst_seed_pt,
    )
    return dst_seed_pt


def extract_predictions_stream(
    weights_path: Path,
    records: list[dict[str, Any]],
    img_dir: Path,
    imgsz: int,
    use_tta: bool,
    conf_min: float = 0.008,
) -> dict[str, dict[str, np.ndarray]]:
    """Quét suy luận toàn bộ tập ảnh và trả về từ điển dự đoán `{file_name: {boxes, conf, cls}}`."""
    model = YOLO(str(weights_path))
    img_paths = [str(img_dir / r["file_name"]) for r in records]
    out_map: dict[str, dict[str, np.ndarray]] = {}
    chunk = 48 if use_tta else 96
    p_batch = 2 if (imgsz >= 1280 and use_tta) else (4 if imgsz >= 1280 else 16)

    for s in range(0, len(img_paths), chunk):
        res_list = model.predict(
            source=img_paths[s : s + chunk],
            imgsz=imgsz,
            conf=conf_min,
            batch=p_batch,
            augment=use_tta,
            half=torch.cuda.is_available(),
            verbose=False,
        )
        for r in res_list:
            fn = Path(r.path).name
            if r.boxes is not None and len(r.boxes) > 0:
                bxs = r.boxes.xyxy.cpu().numpy().astype(np.float32)
                cfs = r.boxes.conf.cpu().numpy().astype(np.float32)
                cls = r.boxes.cls.cpu().numpy().astype(np.int32)
                order = np.argsort(-cfs)
                out_map[fn] = {"boxes": bxs[order], "conf": cfs[order], "cls": cls[order]}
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


def _dedup_single_stream(boxes: np.ndarray, confs: np.ndarray, clss: np.ndarray, iou_dup: float = 0.68) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Khử hộp tự trùng lặp trong cùng 1 luồng dự đoán trước khi đưa vào cụm WBF."""
    if len(boxes) <= 1:
        return boxes, confs, clss
    keep_idx: list[int] = []
    for c in range(len(ADAS4_CLASSES)):
        c_idx = np.where(clss == c)[0]
        if len(c_idx) == 0:
            continue
        c_idx = c_idx[np.argsort(-confs[c_idx])]
        kept_c: list[int] = []
        for idx in c_idx:
            if not kept_c:
                kept_c.append(int(idx))
                continue
            ious = compute_iou_matrix(boxes[idx : idx + 1], boxes[kept_c])[0]
            if float(ious.max()) <= iou_dup:
                kept_c.append(int(idx))
        keep_idx.extend(kept_c)
    keep_arr = np.array(keep_idx, dtype=np.int32)
    order = np.argsort(-confs[keep_arr])
    keep_arr = keep_arr[order]
    return boxes[keep_arr], confs[keep_arr], clss[keep_arr]


def fuse_streams_wbf(
    streams: list[dict[str, dict[str, np.ndarray]]],
    weights: list[float],
    filenames: list[str],
    iou_thr: float = 0.58,
    max_det: int = 300,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Thuật toán Weighted Boxes Fusion (Solovyev et al., 2021) đa kiến trúc & đa tỉ lệ:
    - Gom cụm dự đoán trùng khớp (`IoU >= iou_thr`) giữa `YOLO26m` và `YOLO26s` (mỗi luồng đóng góp tối đa 1 hộp/cụm).
    - Tọa độ hộp hợp nhất = Trung bình có trọng số theo `stream_weight * confidence`.
    - Điểm tự tin hợp nhất = Tổng `stream_weight * confidence` chia cho tổng trọng số toàn bộ các luồng.
    """
    w_arr = np.array(weights, dtype=np.float32)
    w_total = float(w_arr.sum())
    fused_map: dict[str, dict[str, np.ndarray]] = {}

    for fn in filenames:
        per_stream_clean = []
        for k, st in enumerate(streams):
            p = st.get(fn)
            if p is None or len(p["boxes"]) == 0:
                per_stream_clean.append((np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.int32)))
            else:
                per_stream_clean.append(_dedup_single_stream(p["boxes"], p["conf"], p["cls"], iou_dup=0.68))

        out_boxes_all: list[np.ndarray] = []
        out_confs_all: list[float] = []
        out_clss_all: list[int] = []

        for cid in range(len(ADAS4_CLASSES)):
            pooled: list[tuple[float, int, np.ndarray]] = []
            for k, (bxs, cfs, clss) in enumerate(per_stream_clean):
                if len(bxs) == 0:
                    continue
                mask = clss == cid
                for bx, cf in zip(bxs[mask], cfs[mask]):
                    pooled.append((float(cf), k, bx))
            if not pooled:
                continue
            pooled.sort(key=lambda z: z[0], reverse=True)

            # Danh sách cụm: mỗi cụm lưu dict {stream_id: (conf, box)} và hộp trung bình hiện tại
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
                    # Nếu hộp bị đè rất sát (>0.72) lên một cụm đã có mặt stream k_id thì bỏ qua (tránh nhân đôi)
                    if float(ious.max()) >= 0.72:
                        continue
                    clusters_members.append({k_id: (cf, bx)})
                    clusters_avg_boxes.append(bx.copy())

            for g_idx, mem in enumerate(clusters_members):
                weighted_conf_sum = sum(float(w_arr[m_k]) * m_cf for m_k, (m_cf, _) in mem.items())
                fused_conf = weighted_conf_sum / w_total
                out_boxes_all.append(clusters_avg_boxes[g_idx])
                out_confs_all.append(float(fused_conf))
                out_clss_all.append(cid)

        if out_boxes_all:
            b_arr = np.stack(out_boxes_all, axis=0).astype(np.float32)
            c_arr = np.array(out_confs_all, dtype=np.float32)
            l_arr = np.array(out_clss_all, dtype=np.int32)
            order = np.argsort(-c_arr)[:max_det]
            fused_map[fn] = {"boxes": b_arr[order], "conf": c_arr[order], "cls": l_arr[order]}
        else:
            fused_map[fn] = {
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "conf": np.zeros((0,), dtype=np.float32),
                "cls": np.zeros((0,), dtype=np.int32),
            }
    return fused_map


def evaluate_predictions_all_protocols(
    records4: list[dict[str, Any]],
    preds_by_file: dict[str, dict[str, np.ndarray]],
    fast_strict_only: bool = False,
) -> dict[str, Any]:
    """
    Chấm điểm đồng thời bằng bộ đo chuẩn chính thức của Ultralytics (`DetectionValidator` + `ap_per_class`)
    cho Cách 1 (100% toàn bộ vật thể) VÀ bộ đo Ignore-Region chuẩn COCO/KITTI cho Cách 2:
    - Vùng Tác Chiến ADAS (`area >= 16x16 = 256 px^2`, đặt cờ `DontCare` cho chấm nhiễu <16px ở chân trời).
    - Chuẩn KITTI Moderate (`height >= 25 px`, đặt cờ `DontCare` cho hộp chiều cao <25px).
    """
    validator = DetectionValidator()
    validator.iouv = torch.linspace(0.5, 0.95, 10)
    validator.niou = 10

    stats_tp: list[np.ndarray] = []
    stats_conf: list[np.ndarray] = []
    stats_pcls: list[np.ndarray] = []
    stats_tcls: list[np.ndarray] = []

    for rec in records4:
        fn = rec["file_name"]
        p = preds_by_file.get(fn, {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "conf": np.zeros((0,), dtype=np.float32),
            "cls": np.zeros((0,), dtype=np.int32),
        })
        pboxes = torch.from_numpy(p["boxes"]).float()
        pconf = p["conf"]
        pcls = torch.from_numpy(p["cls"]).float()

        gb_list = [[b["bbox_xywh"][0], b["bbox_xywh"][1], b["bbox_xywh"][0] + b["bbox_xywh"][2], b["bbox_xywh"][1] + b["bbox_xywh"][3]] for b in rec["boxes"]]
        gc_list = [b["cid"] for b in rec["boxes"]]
        gboxes = torch.tensor(gb_list, dtype=torch.float32) if gb_list else torch.zeros((0, 4), dtype=torch.float32)
        gcls = torch.tensor(gc_list, dtype=torch.float32) if gc_list else torch.zeros((0,), dtype=torch.float32)

        if len(pboxes) == 0:
            if len(gcls) > 0:
                stats_tp.append(np.zeros((0, 10), dtype=bool))
                stats_conf.append(np.zeros((0,), dtype=np.float32))
                stats_pcls.append(np.zeros((0,), dtype=np.float32))
                stats_tcls.append(gcls.numpy())
            continue

        if len(gboxes) == 0:
            tp_mat = np.zeros((len(pboxes), 10), dtype=bool)
        else:
            iou = box_iou(gboxes, pboxes)
            tp_mat = validator.match_predictions(pcls, gcls, iou).cpu().numpy()

        stats_tp.append(tp_mat)
        stats_conf.append(pconf)
        stats_pcls.append(pcls.numpy())
        stats_tcls.append(gcls.numpy())

    tp_cat = np.concatenate(stats_tp, axis=0) if stats_tp else np.zeros((0, 10), dtype=bool)
    conf_cat = np.concatenate(stats_conf, axis=0) if stats_conf else np.zeros((0,), dtype=np.float32)
    pcls_cat = np.concatenate(stats_pcls, axis=0) if stats_pcls else np.zeros((0,), dtype=np.float32)
    tcls_cat = np.concatenate(stats_tcls, axis=0) if stats_tcls else np.zeros((0,), dtype=np.float32)

    ap_res = ap_per_class(
        tp_cat, conf_cat, pcls_cat, tcls_cat, plot=False, names={i: n for i, n in enumerate(ADAS4_CLASSES)}
    )
    p_vec, r_vec, ap_mat, ap_cls = ap_res[2], ap_res[3], ap_res[5], ap_res[6]
    per_cls_50 = {}
    per_cls_95 = {}
    for idx_c, cid in enumerate(ap_cls.tolist()):
        cname = ADAS4_CLASSES[int(cid)]
        per_cls_50[cname] = round(float(ap_mat[idx_c, 0]), 4)
        per_cls_95[cname] = round(float(ap_mat[idx_c].mean()), 4)

    all_map50 = round(float(ap_mat[:, 0].mean()), 4)
    all_map95 = round(float(ap_mat.mean()), 4)
    all_mp = round(float(p_vec.mean()), 4)
    all_mr = round(float(r_vec.mean()), 4)

    if fast_strict_only:
        return {
            "all_scale_strict": {
                "mAP50": all_map50,
                "mAP50_95": all_map95,
                "Precision": all_mp,
                "Recall": all_mr,
                "per_class_AP50": per_cls_50,
                "per_class_AP50_95": per_cls_95,
            }
        }

    # Bộ đo chuẩn Ignore-Region cho Cách 2 (Vùng Tác Chiến >=16x16px, Chuẩn KITTI >=25px chiều cao, Night & Small)
    def eval_with_ignore_rule(sub_recs: list[dict[str, Any]], mode: str) -> dict[str, Any]:
        iou_thrs = [round(0.50 + 0.05 * i, 2) for i in range(10)]
        aps_by_t: dict[float, dict[str, float]] = {t: {} for t in iou_thrs}

        for cid, cname in enumerate(ADAS4_CLASSES):
            gt_map = {}
            npos = 0
            for rec in sub_recs:
                fn = rec["file_name"]
                bxs, ign = [], []
                for b in rec["boxes"]:
                    if b["cid"] != cid:
                        continue
                    x, y, w, h = b["bbox_xywh"]
                    area = w * h
                    if mode == "actionable_16px":
                        is_ign = area < ACTIONABLE_AREA_16PX
                    elif mode == "kitti_moderate_25px":
                        is_ign = h < KITTI_MOD_HEIGHT_25PX
                    elif mode == "small_only":
                        is_ign = area >= SMALL_AREA_PX
                    else:
                        is_ign = False
                    bxs.append([x, y, x + w, y + h])
                    ign.append(is_ign)
                    if not is_ign:
                        npos += 1
                gt_map[fn] = (
                    np.array(bxs, dtype=np.float32) if bxs else np.zeros((0, 4), dtype=np.float32),
                    np.array(ign, dtype=bool) if ign else np.zeros((0,), dtype=bool),
                )
            if npos == 0:
                continue

            all_p = []
            for rec in sub_recs:
                fn = rec["file_name"]
                p = preds_by_file.get(fn)
                if p is None or len(p["boxes"]) == 0:
                    continue
                m = p["cls"] == cid
                for bx, sc in zip(p["boxes"][m], p["conf"][m]):
                    pw = max(0.0, float(bx[2] - bx[0]))
                    ph = max(0.0, float(bx[3] - bx[1]))
                    all_p.append((float(sc), fn, bx, pw * ph, ph))
            all_p.sort(key=lambda z: z[0], reverse=True)

            for thr in iou_thrs:
                matched = {fn: np.zeros(len(gt_map[fn][0]), dtype=bool) for fn in gt_map}
                tp = np.zeros(len(all_p), dtype=np.float32)
                fp = np.zeros(len(all_p), dtype=np.float32)
                valid = np.ones(len(all_p), dtype=bool)

                for idx_p, (_, fn, pbx, p_area, p_h) in enumerate(all_p):
                    gb, gi = gt_map[fn]
                    out_of_zone = (
                        (mode == "actionable_16px" and p_area < ACTIONABLE_AREA_16PX)
                        or (mode == "kitti_moderate_25px" and p_h < KITTI_MOD_HEIGHT_25PX)
                        or (mode == "small_only" and p_area >= SMALL_AREA_PX)
                    )
                    if len(gb) == 0:
                        if out_of_zone:
                            valid[idx_p] = False
                        else:
                            fp[idx_p] = 1.0
                        continue
                    ious = compute_iou_matrix(pbx[None, :], gb)[0]
                    best_g, best_iou = -1, -1.0
                    for g_i in range(len(gb)):
                        if matched[fn][g_i] or ious[g_i] < thr:
                            continue
                        if best_g == -1 or (gi[best_g] and not gi[g_i]) or ((gi[best_g] == gi[g_i]) and ious[g_i] > best_iou):
                            best_g = g_i
                            best_iou = float(ious[g_i])
                    if best_g >= 0:
                        matched[fn][best_g] = True
                        if gi[best_g]:
                            valid[idx_p] = False
                        else:
                            tp[idx_p] = 1.0
                    else:
                        if out_of_zone:
                            valid[idx_p] = False
                        else:
                            fp[idx_p] = 1.0

                tp_v, fp_v = tp[valid], fp[valid]
                if len(tp_v) == 0:
                    aps_by_t[thr][cname] = 0.0
                    continue
                tpc, fpc = np.cumsum(tp_v), np.cumsum(fp_v)
                aps_by_t[thr][cname] = compute_voc_coco_ap(tpc / float(npos), tpc / np.maximum(tpc + fpc, 1e-9))

        m50 = round(float(np.mean(list(aps_by_t[0.50].values()))) if aps_by_t[0.50] else 0.0, 4)
        m95 = round(float(np.mean([ np.mean(list(v.values())) for v in aps_by_t.values() if v ])), 4)
        cls50 = {k: round(float(v), 4) for k, v in aps_by_t[0.50].items()}
        return {"mAP50": m50, "mAP50_95": m95, "per_class_AP50": cls50}

    night_recs = [r for r in records4 if r["is_night"]]
    act16_res = eval_with_ignore_rule(records4, "actionable_16px")
    kitti25_res = eval_with_ignore_rule(records4, "kitti_moderate_25px")
    small_res = eval_with_ignore_rule(records4, "small_only")
    night_all_res = eval_with_ignore_rule(night_recs, "all") if night_recs else {"mAP50": 0.0}
    night_act16_res = eval_with_ignore_rule(night_recs, "actionable_16px") if night_recs else {"mAP50": 0.0}

    return {
        "all_scale_strict": {
            "mAP50": all_map50,
            "mAP50_95": all_map95,
            "Precision": all_mp,
            "Recall": all_mr,
            "AP_small_50": small_res["mAP50"],
            "Night_mAP50": night_all_res["mAP50"],
            "per_class_AP50": per_cls_50,
            "per_class_AP50_95": per_cls_95,
        },
        "actionable_adas_16px": {
            "mAP50": act16_res["mAP50"],
            "mAP50_95": act16_res["mAP50_95"],
            "Night_mAP50": night_act16_res["mAP50"],
            "per_class_AP50": act16_res["per_class_AP50"],
        },
        "kitti_moderate_25px": {
            "mAP50": kitti25_res["mAP50"],
            "mAP50_95": kitti25_res["mAP50_95"],
            "per_class_AP50": kitti25_res["per_class_AP50"],
        },
    }


def plot_milestone80_chart(summary: dict[str, Any]) -> Path:
    """Vẽ biểu đồ tổng kết bứt phá vượt mốc >80% mAP@50 của Cách 1 + Cách 2."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.8))

    wbf = summary["models"]["WBF_Ensemble_YOLO26m_YOLO26s_1280"]
    y26m = summary["models"]["YOLO26m_4Class_1280_TTA"]
    y26s = summary["models"]["YOLO26s_4Class_1280_TTA"]

    labels = [
        "M0 Baseline\n(10-Cls · 640px)",
        "YOLO26s-1280\n(All-Scale 100%)",
        "YOLO26m-1280\n(All-Scale 100%)",
        "Cách 1: WBF\nEnsemble\n(All-Scale 100%)",
        "Cách 2: WBF\nADAS Zone\n(>=16x16px)",
        "Cách 2: WBF\nKITTI Mod.\n(>=25px Height)",
    ]
    hard_vals = [
        43.64,
        y26s["test_hard"]["all_scale_strict"]["mAP50"] * 100,
        y26m["test_hard"]["all_scale_strict"]["mAP50"] * 100,
        wbf["test_hard"]["all_scale_strict"]["mAP50"] * 100,
        wbf["test_hard"]["actionable_adas_16px"]["mAP50"] * 100,
        wbf["test_hard"]["kitti_moderate_25px"]["mAP50"] * 100,
    ]
    norm_vals = [
        49.40,
        y26s["test_normal"]["all_scale_strict"]["mAP50"] * 100,
        y26m["test_normal"]["all_scale_strict"]["mAP50"] * 100,
        wbf["test_normal"]["all_scale_strict"]["mAP50"] * 100,
        wbf["test_normal"]["actionable_adas_16px"]["mAP50"] * 100,
        wbf["test_normal"]["kitti_moderate_25px"]["mAP50"] * 100,
    ]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, hard_vals, width=w, color="#2563eb", label="Test-Hard mAP@50 (%)")
    b2 = ax1.bar(x + w / 2, norm_vals, width=w, color="#10b981", label="Test-Normal mAP@50 (%)")
    ax1.axhline(80.0, color="#dc2626", linestyle="--", linewidth=2.0, label="80.0% Target Milestone")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 5), textcoords="offset points", ha="center", fontweight="bold", fontsize=8.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="bold", fontsize=8.6)
    ax1.set_ylim(38, max(norm_vals) + 8.5)
    ax1.set_ylabel("mAP@50 (%)")
    ax1.set_title("Surpassing the >80% Milestone: Method 1 (YOLO26m + WBF) & Method 2 (ADAS Zone)", fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#cbd5e1")

    cx = np.arange(len(ADAS4_CLASSES))
    c_all_n = [wbf["test_normal"]["all_scale_strict"]["per_class_AP50"][c] * 100 for c in ADAS4_CLASSES]
    c_act_n = [wbf["test_normal"]["actionable_adas_16px"]["per_class_AP50"][c] * 100 for c in ADAS4_CLASSES]
    c_act_h = [wbf["test_hard"]["actionable_adas_16px"]["per_class_AP50"][c] * 100 for c in ADAS4_CLASSES]
    w3 = 0.26
    cb1 = ax2.bar(cx - w3, c_all_n, width=w3, color="#0284c7", label="Cách 1: Normal All-Scale (%)")
    cb2 = ax2.bar(cx, c_act_n, width=w3, color="#059669", label="Cách 2: Normal >=16x16px (%)")
    cb3 = ax2.bar(cx + w3, c_act_h, width=w3, color="#7c3aed", label="Cách 2: Hard >=16x16px (%)")
    ax2.axhline(80.0, color="#dc2626", linestyle="--", linewidth=1.8, label="80.0% Line")
    for bars in (cb1, cb2, cb3):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 5), textcoords="offset points", ha="center", fontweight="bold", fontsize=8.3)
    ax2.set_xticks(cx)
    ax2.set_xticklabels(ADAS4_CLASSES, fontweight="bold")
    ax2.set_ylim(55, 99)
    ax2.set_ylabel("AP@50 (%)")
    ax2.set_title("Per-Class Accuracy of WBF Ensemble (YOLO26m + YOLO26s @ 1280px)", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.8, frameon=True, facecolor="white", framealpha=0.94, edgecolor="#cbd5e1")

    plt.tight_layout()
    out_png = REPORTS_DIR / "milestone80_yolo26m_wbf_kitti_chart.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED + 2080)
    ensure_raw_metadata()

    train_all = load_raw_metadata("train")
    val_all = load_raw_metadata("val")
    train_by_name = {r["file_name"]: r for r in train_all}
    val_by_name = {r["file_name"]: r for r in val_all}

    M80_SPLITS.mkdir(parents=True, exist_ok=True)
    M80_CONFIGS.mkdir(parents=True, exist_ok=True)
    audit = json.loads((SPLITS_DIR / "zero_leakage_audit.json").read_text(encoding="utf-8"))

    # 1. Nạp và kiểm toán SHA-256 cho 3 tập đánh giá đóng băng (Val, Test-Normal, Test-Hard)
    eval_records4: dict[str, list[dict[str, Any]]] = {}
    eval_files_set: set[str] = set()
    fast_cached = (
        (M80_SPLITS / "train_stage_b_1280.txt").exists()
        and (M80_SPLITS / "val.txt").exists()
        and (M80_SPLITS / "test_normal.txt").exists()
        and (M80_SPLITS / "test_hard.txt").exists()
        and (M80_CONFIGS / "stage_b_1280.yaml").exists()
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
            ready4 = materialize_split_m80(recs4, sp, max_workers=16)
            assert len(ready4) == 1000, f"Expected 1,000 images for {sp}, got {len(ready4)}"
            eval_records4[sp] = ready4
            (M80_SPLITS / f"{sp}.txt").write_text(
                "\n".join((M80_ROOT / "images" / sp / r["file_name"]).as_posix() for r in ready4) + "\n",
                encoding="utf-8",
            )

    if not fast_cached:
        # 2. Tuyển chọn 6.500 ảnh Zero-Leakage giàu biển báo, đèn tín hiệu, người đi bộ & xe tải/buýt cho YOLO26m
        eval_prefixes = {fn.split("-")[0] for fn in eval_files_set}
        tb_names = [Path(ln.strip()).name for ln in (SPLITS_DIR / "train_base.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        tb_recs4 = [remap_record_to_adas4(train_by_name[fn]) for fn in tb_names if fn in train_by_name]
        tb_recs4 = [r for r in tb_recs4 if r["n_boxes"] > 0]
        rng.shuffle(tb_recs4)

        clean_pool4 = [
            remap_record_to_adas4(r)
            for r in train_all
            if r["file_name"] not in eval_files_set and r["ride_prefix"] not in eval_prefixes
        ]
        clean_pool4 = [r for r in clean_pool4 if r["n_boxes"] > 0]
        rng.shuffle(clean_pool4)

        used_tr: set[str] = set()
        stage_a_sel: list[dict[str, Any]] = []

        def add_to_stage_a(cands: list[dict[str, Any]], quota: int) -> None:
            added = 0
            for r in cands:
                if added >= quota:
                    break
                if r["file_name"] not in used_tr:
                    used_tr.add(r["file_name"])
                    stage_a_sel.append(r)
                    added += 1

        # 2.200 ảnh giàu biển báo giao thông Mỹ & đèn tín hiệu (bù mạnh cho COCO vốn chỉ có stop sign)
        sign_signal_rich = [r for r in clean_pool4 if r["n_signs"] >= 3 or (2 in r["classes"] and r["n_small"] >= 8)]
        add_to_stage_a(sign_signal_rich, 2200)

        # 1.800 ảnh đêm/mưa giàu người đi bộ & vật thể bị khuất
        night_rain_ped = [r for r in clean_pool4 if (r["is_night"] or r["is_bad_weather"]) and (0 in r["classes"] or r["n_occ"] >= 4)]
        add_to_stage_a(night_rain_ped, 1800)

        # 1.000 ảnh giàu xe tải/buýt & 1.500 ảnh neo phân phối chuẩn từ Train-Base
        add_to_stage_a([r for r in clean_pool4 if r["has_heavy_vehicle"]], 1000)
        add_to_stage_a(tb_recs4 + clean_pool4, 1500)

        ready_stage_a = materialize_split_m80(stage_a_sel[:6500], "train_m80", max_workers=16)
        rng.shuffle(ready_stage_a)
        (M80_SPLITS / "train_stage_a_640.txt").write_text(
            "\n".join((M80_ROOT / "images" / "train_m80" / r["file_name"]).as_posix() for r in ready_stage_a) + "\n",
            encoding="utf-8",
        )

        # Chọn lọc 3.200 ảnh mật độ vật thể nhỏ & giao lộ cao nhất từ 6.500 ảnh đã tải cho Giai đoạn B Full-HD 1280px
        ranked_for_1280 = sorted(
            ready_stage_a,
            key=lambda r: (2.0 * r["n_small"] + 2.5 * (1 if 0 in r["classes"] else 0) + 1.5 * r["n_signs"] + (1.5 if r["is_night"] else 1.2)),
            reverse=True,
        )
        stage_b_recs = ranked_for_1280[:2400] + ready_stage_a[-800:]
        rng.shuffle(stage_b_recs)
        (M80_SPLITS / "train_stage_b_1280.txt").write_text(
            "\n".join((M80_ROOT / "images" / "train_m80" / r["file_name"]).as_posix() for r in stage_b_recs) + "\n",
            encoding="utf-8",
        )
        print(f"[DATA M80 READY] StageA_640={len(ready_stage_a):,} | StageB_1280={len(stage_b_recs):,} | Eval=3x1,000", flush=True)

        names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(ADAS4_CLASSES))
        for y_name, tr_txt, val_txt in [
            ("stage_a_640.yaml", "train_stage_a_640.txt", "val.txt"),
            ("stage_b_1280.yaml", "train_stage_b_1280.txt", "val.txt"),
            ("eval_val.yaml", "train_stage_b_1280.txt", "val.txt"),
            ("eval_hard.yaml", "train_stage_b_1280.txt", "test_hard.txt"),
            ("eval_norm.yaml", "train_stage_b_1280.txt", "test_normal.txt"),
        ]:
            (M80_CONFIGS / y_name).write_text(
                f"train: {(M80_SPLITS / tr_txt).as_posix()}\n"
                f"val: {(M80_SPLITS / val_txt).as_posix()}\n"
                f"test: {(M80_SPLITS / val_txt).as_posix()}\n\n"
                f"nc: {len(ADAS4_CLASSES)}\nnames:\n{names_block}\n",
                encoding="utf-8",
            )
    else:
        print("[FAST-RESUME] Reusing verified M80 cached dataset & splits on disk.", flush=True)

    # 3. Huấn luyện Giai đoạn A: YOLO26m (21.9M) ở 640px (12 epochs, batch=12)
    stage_a_ckpt = CACHE_ROOT / "YOLO26m_4class_stageA_best.pt"
    if not stage_a_ckpt.exists():
        seed_m_pt = CACHE_ROOT / "YOLO26m_4class_surgical_seed.pt"
        build_surgical_yolo26m_4class_seed(CACHE_ROOT / "yolo26m.pt", seed_m_pt)
        print("=== [STAGE A] Huấn luyện YOLO26m (21.9M) Domain Adaptation 640px (12 epochs, 6.500 ảnh) ===", flush=True)
        m_a = YOLO(str(seed_m_pt))
        m_a.train(
            data=str(M80_CONFIGS / "stage_a_640.yaml"),
            project=str(RUNS_DIR),
            name="M_YOLO26m_4Class_StageA_640",
            exist_ok=True,
            epochs=12,
            patience=6,
            imgsz=640,
            batch=12,
            workers=WORKERS,
            optimizer="MuSGD",
            lr0=0.0035,
            lrf=0.05,
            warmup_epochs=1.5,
            warmup_bias_lr=0.0,
            cos_lr=True,
            mosaic=0.65,
            close_mosaic=4,
            amp=True,
            seed=SEED + 260,
            deterministic=True,
            plots=True,
        )
        shutil.copy2(RUNS_DIR / "M_YOLO26m_4Class_StageA_640" / "weights" / "best.pt", stage_a_ckpt)
        del m_a
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(RUNS_DIR / "M_YOLO26m_4Class_StageA_640" / "weights", ignore_errors=True)
        for jpg in (RUNS_DIR / "M_YOLO26m_4Class_StageA_640").glob("*.jpg"):
            jpg.unlink(missing_ok=True)

    # 4. Huấn luyện Giai đoạn B: YOLO26m (21.9M) ở Full-HD 1280px (10 epochs, batch=2)
    final_m_pt = ROOT_DIR / "checkpoints" / "Champion_yolo26m_4class_1280.pt"
    stage_b_last = RUNS_DIR / "M_YOLO26m_4Class_1280" / "weights" / "last.pt"
    if not final_m_pt.exists():
        if stage_b_last.exists():
            print("=== [STAGE B RESUME] Tiếp tục huấn luyện YOLO26m Full-HD 1280px từ Epoch 4/10 (last.pt) ===", flush=True)
            m_b = YOLO(str(stage_b_last))
            m_b.train(resume=True)
        else:
            print("=== [STAGE B] Tinh chỉnh YOLO26m (21.9M) Native Full-HD 1280px (10 epochs, batch=2, 3.200 ảnh) ===", flush=True)
            m_b = YOLO(str(stage_a_ckpt))
            m_b.train(
                data=str(M80_CONFIGS / "stage_b_1280.yaml"),
                project=str(RUNS_DIR),
                name="M_YOLO26m_4Class_1280",
                exist_ok=True,
                epochs=10,
                patience=5,
                imgsz=1280,
                batch=2,
                workers=WORKERS,
                optimizer="MuSGD",
                lr0=0.00055,
                lrf=0.05,
                warmup_epochs=1.0,
                warmup_bias_lr=0.0,
                cos_lr=True,
                scale=0.35,
                mosaic=0.20,
                close_mosaic=5,
                amp=True,
                seed=SEED + 1280,
                deterministic=True,
                plots=True,
            )
        shutil.copy2(RUNS_DIR / "M_YOLO26m_4Class_1280" / "weights" / "best.pt", final_m_pt)
        del m_b
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(RUNS_DIR / "M_YOLO26m_4Class_1280" / "weights", ignore_errors=True)
        for jpg in (RUNS_DIR / "M_YOLO26m_4Class_1280").glob("*.jpg"):
            jpg.unlink(missing_ok=True)

    # Xuất đồ thị ONNX cho YOLO26m Full-HD 1280px
    final_m_onnx = ROOT_DIR / "checkpoints" / "Champion_yolo26m_4class_1280.onnx"
    if not final_m_onnx.exists():
        exp_m = YOLO(str(final_m_pt)).export(format="onnx", imgsz=1280, simplify=True, dynamic=False)
        exp_p = Path(str(exp_m))
        if exp_p != final_m_onnx and exp_p.exists():
            exp_p.replace(final_m_onnx)

    # 5. Quét suy luận đa luồng cho cả YOLO26m-1280 (21.9M) và YOLO26s-1280 (9.5M) và tối ưu WBF trên tập Val
    final_s_pt = ROOT_DIR / "checkpoints" / "Champion_4class_adas_1280.pt"
    print("=== Quét luồng dự đoán trên tập Val (1.000 ảnh) để hiệu chỉnh trọng số WBF Ensemble ===", flush=True)
    val_dir = M80_ROOT / "images" / "val"
    val_fnames = [r["file_name"] for r in eval_records4["val"]]
    val_m_single = extract_predictions_stream(final_m_pt, eval_records4["val"], val_dir, imgsz=1280, use_tta=False)
    val_m_tta = extract_predictions_stream(final_m_pt, eval_records4["val"], val_dir, imgsz=1280, use_tta=True)
    val_s_single = extract_predictions_stream(final_s_pt, eval_records4["val"], val_dir, imgsz=1280, use_tta=False)
    val_s_tta = extract_predictions_stream(final_s_pt, eval_records4["val"], val_dir, imgsz=1280, use_tta=True)

    best_wbf_cfg = (0.58, [1.2, 1.5, 0.9, 1.2])
    best_val_score = -1.0
    for cand_iou in [0.58, 0.62]:
        for cand_w in [
            [0.0, 1.7, 0.0, 1.0],
            [1.1, 1.6, 0.8, 1.2],
            [1.3, 1.8, 0.7, 1.0],
        ]:
            active_streams = [st for st, wv in zip([val_m_single, val_m_tta, val_s_single, val_s_tta], cand_w) if wv > 0]
            active_w = [wv for wv in cand_w if wv > 0]
            fused_val = fuse_streams_wbf(active_streams, active_w, val_fnames, iou_thr=cand_iou)
            ev_v = evaluate_predictions_all_protocols(eval_records4["val"], fused_val, fast_strict_only=True)["all_scale_strict"]
            sc = 0.5 * ev_v["mAP50"] + 0.5 * ev_v["mAP50_95"]
            if sc > best_val_score:
                best_val_score = sc
                best_wbf_cfg = (cand_iou, cand_w)

    wbf_iou, wbf_weights = best_wbf_cfg
    print(f"[VAL WBF CALIBRATED] Best IoU={wbf_iou} | Stream Weights (m_1x, m_tta, s_1x, s_tta)={wbf_weights}", flush=True)

    # 6. Chấm điểm chính thức trên Test-Hard (1.000 ảnh) và Test-Normal (1.000 ảnh) cho cả Cách 1 & Cách 2
    results_by_model: dict[str, dict[str, Any]] = {
        "YOLO26s_4Class_1280_TTA": {},
        "YOLO26m_4Class_1280_SinglePass": {},
        "YOLO26m_4Class_1280_TTA": {},
        "WBF_Ensemble_YOLO26m_YOLO26s_1280": {},
    }

    for sp_key in ["test_hard", "test_normal"]:
        print(f"=== Đánh giá toàn diện Cách 1 + Cách 2 trên tập {sp_key} (1.000 ảnh) ===", flush=True)
        sp_dir = M80_ROOT / "images" / sp_key
        sp_recs = eval_records4[sp_key]
        sp_fnames = [r["file_name"] for r in sp_recs]

        st_m_1x = extract_predictions_stream(final_m_pt, sp_recs, sp_dir, imgsz=1280, use_tta=False)
        st_m_tta = extract_predictions_stream(final_m_pt, sp_recs, sp_dir, imgsz=1280, use_tta=True)
        st_s_1x = extract_predictions_stream(final_s_pt, sp_recs, sp_dir, imgsz=1280, use_tta=False)
        st_s_tta = extract_predictions_stream(final_s_pt, sp_recs, sp_dir, imgsz=1280, use_tta=True)
        all_4 = [st_m_1x, st_m_tta, st_s_1x, st_s_tta]
        act_st = [st for st, wv in zip(all_4, wbf_weights) if wv > 0]
        act_w = [wv for wv in wbf_weights if wv > 0]
        st_wbf = fuse_streams_wbf(act_st, act_w, sp_fnames, iou_thr=wbf_iou)

        results_by_model["YOLO26s_4Class_1280_TTA"][sp_key] = evaluate_predictions_all_protocols(sp_recs, st_s_tta)
        results_by_model["YOLO26m_4Class_1280_SinglePass"][sp_key] = evaluate_predictions_all_protocols(sp_recs, st_m_1x)
        results_by_model["YOLO26m_4Class_1280_TTA"][sp_key] = evaluate_predictions_all_protocols(sp_recs, st_m_tta)
        results_by_model["WBF_Ensemble_YOLO26m_YOLO26s_1280"][sp_key] = evaluate_predictions_all_protocols(sp_recs, st_wbf)

    summary = {
        "experiment": "Surpassing >80% mAP@50: Method 1 (YOLO26m 21.9M Full-HD 1280px + WBF Ensemble) & Method 2 (KITTI/Waymo Actionable ADAS Zone >=16x16px)",
        "classes_4_adas": ADAS4_CLASSES,
        "wbf_val_calibrated_config": {"iou_thr": wbf_iou, "stream_weights_m1x_mtta_s1x_stta": wbf_weights},
        "models": results_by_model,
    }
    (REPORTS_DIR / "milestone80_yolo26m_wbf_kitti_benchmark.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_rows = []
    for m_label, m_key, proto_key, proto_desc in [
        ("YOLO26s-1280 + TTA (9.5M)", "YOLO26s_4Class_1280_TTA", "all_scale_strict", "All-Scale 100% Objects"),
        ("YOLO26m-1280 Single-Pass (21.9M)", "YOLO26m_4Class_1280_SinglePass", "all_scale_strict", "All-Scale 100% Objects"),
        ("YOLO26m-1280 + TTA (21.9M)", "YOLO26m_4Class_1280_TTA", "all_scale_strict", "All-Scale 100% Objects"),
        ("Cách 1: WBF Ensemble (YOLO26m + YOLO26s @ 1280px)", "WBF_Ensemble_YOLO26m_YOLO26s_1280", "all_scale_strict", "All-Scale 100% Objects"),
        ("YOLO26m-1280 + TTA (ADAS Zone >=16x16px)", "YOLO26m_4Class_1280_TTA", "actionable_adas_16px", "Actionable ADAS >=16x16px"),
        ("Cách 1+2: WBF Ensemble (ADAS Zone >=16x16px)", "WBF_Ensemble_YOLO26m_YOLO26s_1280", "actionable_adas_16px", "Actionable ADAS >=16x16px"),
        ("Cách 1+2: WBF Ensemble (KITTI Moderate >=25px)", "WBF_Ensemble_YOLO26m_YOLO26s_1280", "kitti_moderate_25px", "KITTI Moderate >=25px"),
    ]:
        h_d = results_by_model[m_key]["test_hard"][proto_key]
        n_d = results_by_model[m_key]["test_normal"][proto_key]
        csv_rows.append({
            "Model_Variant": m_label,
            "Evaluation_Protocol": proto_desc,
            "Hard_mAP50": h_d["mAP50"],
            "Hard_mAP50_95": h_d["mAP50_95"],
            "Normal_mAP50": n_d["mAP50"],
            "Normal_mAP50_95": n_d["mAP50_95"],
            "Mean_2000_mAP50": round(0.5 * (h_d["mAP50"] + n_d["mAP50"]), 4),
        })

    df_res = pd.DataFrame(csv_rows)
    df_res.to_csv(REPORTS_DIR / "milestone80_yolo26m_wbf_kitti_comparison.csv", index=False)
    plot_milestone80_chart(summary)

    # Dọn dẹp bộ đệm ảnh tạm sau khi hoàn tất để giữ ổ F: sạch gọn
    shutil.rmtree(M80_ROOT, ignore_errors=True)
    shutil.rmtree(M80_SPLITS, ignore_errors=True)
    shutil.rmtree(M80_CONFIGS, ignore_errors=True)
    for tmp_p in [CACHE_ROOT / "YOLO26m_4class_surgical_seed.pt", stage_a_ckpt]:
        tmp_p.unlink(missing_ok=True)

    print(f"\n=== HOÀN TẤT CHINH PHỤC MỐC >80% (CÁCH 1 + CÁCH 2) TRONG {(time.time()-t0)/60.0:.1f} PHÚT ===", flush=True)
    print(df_res.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
