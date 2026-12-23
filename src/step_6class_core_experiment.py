"""
Thực nghiệm Phương án 1: Tinh gọn Dữ liệu về 6 Lớp Cốt lõi Chiếm 98,92% Giao thông (6-Class Core ADAS).

Vai trò của module:
1. Loại bỏ 4 lớp đuôi dài cực hiếm (< 0,5% dữ liệu mỗi lớp: `train` 0,02%, `motor` 0,22%,
   `rider` 0,34%, `bike` 0,50%) và ánh xạ chuẩn hóa bộ dữ liệu BDD100K về 6 lớp chủ lực:
   `0: person`, `1: car`, `2: truck`, `3: bus`, `4: traffic light`, `5: traffic sign`.
2. Cấy ghép phẫu thuật chính xác 708/708 tensor (`strict=True`) từ mô hình 10 lớp sang kiến trúc
   `DetectionModel(nc=6)` bằng phép trích xuất 6 hàng `[0, 2, 3, 4, 8, 9]` tại 12 tầng đầu ra
   `cv3` & `one2one_cv3`, giúp giữ nguyên 100% tri thức 11 vòng huấn luyện trước khi tinh chỉnh.
3. Huấn luyện chuyên sâu trên tập 2.400 ảnh 6-Class (ưu tiên bù mạnh `truck`, `bus`, `person` ban đêm
   và đèn/biển báo nhỏ ở độ phân giải `960x960`), kết hợp kiểm định Model Soup trên tập `Val (1.000 ảnh)`.
4. Đo đối chứng công bằng trên cùng 1.000 ảnh `Test-Hard` và 1.000 ảnh `Test-Normal`, xuất trọng số
   `checkpoints/Champion_6class_core.pt`, đồ thị `Champion_6class_core.onnx` và biểu đồ so sánh.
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
os.environ["M35_DATA_DIR"] = str(CACHE_ROOT / "core6_dataset")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image
from requests.adapters import HTTPAdapter
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

from config import ORIG_H, ORIG_W, REPORTS_DIR, ROOT_DIR, RUNS_DIR, SEED, SMALL_AREA_PX, SPLITS_DIR, WORKERS
from step1_prepare_bdd100k import load_raw_metadata
from utils_eval import compute_iou_matrix, compute_voc_coco_ap

CORE6_CLASSES = [
    "person",         # 0 (gốc: 0)
    "car",            # 1 (gốc: 2)
    "truck",          # 2 (gốc: 3)
    "bus",            # 3 (gốc: 4)
    "traffic light",  # 4 (gốc: 8)
    "traffic sign",   # 5 (gốc: 9)
]
KEEP_OLD_INDICES = [0, 2, 3, 4, 8, 9]
OLD_TO_CORE6 = {old_id: new_id for new_id, old_id in enumerate(KEEP_OLD_INDICES)}

CORE6_ROOT = CACHE_ROOT / "core6_dataset"
CORE6_SPLITS = CACHE_ROOT / "core6_splits"
CORE6_CONFIGS = CACHE_ROOT / "core6_configs"

_TLS = threading.local()


def _get_http_session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.mount("https://", HTTPAdapter(pool_connections=4, pool_maxsize=4))
        sess.headers.update({"User-Agent": "M35-6Class-Core/1.0", "Connection": "keep-alive"})
        _TLS.session = sess
    return sess


def ensure_raw_metadata() -> None:
    """Đảm bảo 11 tệp metadata JSONL gốc có sẵn trong bộ đệm ngoài."""
    raw_dir = CACHE_ROOT / "raw_meta"
    shards = {"train": [f"shard_{i:03d}" for i in range(9)], "val": [f"shard_{i:03d}" for i in range(2)]}
    for sp, slist in shards.items():
        (raw_dir / sp).mkdir(parents=True, exist_ok=True)
        for sh in slist:
            dest = raw_dir / sp / f"{sh}.jsonl"
            if dest.exists() and dest.stat().st_size > 10000:
                continue
            url = f"https://huggingface.co/datasets/dronefreak/BDD100K/resolve/main/data/images_100k/100k/{sp}/{sh}/metadata.jsonl"
            req = urllib.request.Request(url, headers={"User-Agent": "M35-6Class-Core/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                dest.write_bytes(r.read())


def remap_record_to_core6(rec: dict[str, Any]) -> dict[str, Any]:
    """Lọc bỏ hoàn toàn 4 lớp hiếm khỏi bản ghi ảnh và ánh xạ ID hộp nhãn về [0..5]."""
    new_boxes = []
    n_small = 0
    cset = set()
    for b in rec["boxes"]:
        if b["cid"] not in OLD_TO_CORE6:
            continue
        nb = dict(b)
        nb["cid"] = OLD_TO_CORE6[b["cid"]]
        new_boxes.append(nb)
        cset.add(nb["cid"])
        if nb["small"]:
            n_small += 1
    out = dict(rec)
    out["boxes"] = new_boxes
    out["classes"] = sorted(cset)
    out["n_boxes"] = len(new_boxes)
    out["n_small"] = n_small
    return out


def download_one_core6(rec6: dict[str, Any], img_dir: Path, lbl_dir: Path) -> bool:
    """Tải ảnh (nếu chưa có) và ghi tệp nhãn YOLO 6-class chuẩn xác."""
    img_path = img_dir / rec6["file_name"]
    lbl_path = lbl_dir / f"{Path(rec6['file_name']).stem}.txt"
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
                resp = sess.get(rec6["url"], timeout=25)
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
    for b in rec6["boxes"]:
        x1, y1, bw, bh = b["bbox_xywh"]
        cx = max(0.0, min(1.0, (x1 + bw / 2.0) / w))
        cy = max(0.0, min(1.0, (y1 + bh / 2.0) / h))
        nw = max(1e-5, min(1.0, bw / w))
        nh = max(1e-5, min(1.0, bh / h))
        lines.append(f"{b['cid']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    lbl_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    return True


def materialize_core6_split(records6: list[dict[str, Any]], split_name: str, max_workers: int = 14) -> list[dict[str, Any]]:
    img_dir = CORE6_ROOT / "images" / split_name
    lbl_dir = CORE6_ROOT / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    ok_names: set[str] = set()
    done_cnt = 0
    total_cnt = len(records6)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(download_one_core6, r, img_dir, lbl_dir): r for r in records6}
        for fut in as_completed(fut_map):
            r = fut_map[fut]
            done_cnt += 1
            if fut.result():
                ok_names.add(r["file_name"])
            if done_cnt % 500 == 0 or done_cnt == total_cnt:
                print(f"  [{split_name}] {done_cnt}/{total_cnt} processed (ok={len(ok_names)})", flush=True)
    return [r for r in records6 if r["file_name"] in ok_names]


def build_surgical_6class_checkpoint(src_10cls_pt: Path, dst_6cls_pt: Path) -> Path:
    """Cấy ghép chính xác 708/708 tensor từ mô hình 10 lớp sang mô hình 6 lớp (`strict=True`)."""
    ckpt10 = torch.load(src_10cls_pt, map_location="cpu", weights_only=False)
    m10 = (ckpt10["ema"] if ckpt10.get("ema") is not None else ckpt10["model"]).float()
    cfg_dict = copy.deepcopy(m10.yaml)
    cfg_dict["nc"] = len(CORE6_CLASSES)

    m6 = DetectionModel(cfg_dict, ch=3, nc=len(CORE6_CLASSES), verbose=False).float()
    sd10 = m10.state_dict()
    sd6 = m6.state_dict()
    idx = torch.tensor(KEEP_OLD_INDICES, dtype=torch.long)

    new_sd6 = {}
    for k, v6 in sd6.items():
        v10 = sd10[k]
        if v10.shape == v6.shape:
            new_sd6[k] = v10.clone()
        elif v10.shape[0] == 10 and v6.shape[0] == len(CORE6_CLASSES) and v10.shape[1:] == v6.shape[1:]:
            new_sd6[k] = v10.index_select(0, idx).clone()
        else:
            raise RuntimeError(f"Tensor shape mismatch on {k}: {v10.shape} vs {v6.shape}")

    m6.load_state_dict(new_sd6, strict=True)
    m6.nc = len(CORE6_CLASSES)
    m6.names = {i: name for i, name in enumerate(CORE6_CLASSES)}

    out_ckpt = {
        "epoch": -1,
        "best_fitness": None,
        "model": m6.half(),
        "ema": None,
        "updates": None,
        "optimizer": None,
        "train_args": ckpt10.get("train_args", {}),
        "date": datetime.now().isoformat(),
        "version": ckpt10.get("version", "8.4.226"),
    }
    dst_6cls_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, dst_6cls_pt)
    return dst_6cls_pt


def evaluate_core6_checkpoint(
    weights_path: Path,
    yaml_path: Path,
    records6: list[dict[str, Any]],
    img_dir: Path,
    imgsz: int,
) -> dict[str, Any]:
    """Đánh giá đầy đủ mAP@50, mAP@50-95, Precision, Recall, AP_small, Night mAP@50 và AP từng lớp cho 6-Class."""
    model = YOLO(str(weights_path))
    val_res = model.val(
        data=str(yaml_path),
        split="test",
        imgsz=imgsz,
        batch=8 if imgsz > 640 else 16,
        workers=WORKERS,
        conf=0.001,
        iou=0.60,
        verbose=False,
        plots=False,
    )
    per_cls_50 = {}
    per_cls_95 = {}
    for cid, cname in enumerate(CORE6_CLASSES):
        per_cls_50[cname] = round(float(val_res.box.ap50[cid]), 4)
        per_cls_95[cname] = round(float(val_res.box.ap[cid]), 4)

    # Quét dự đoán để đo riêng AP_small (<32x32) và Night mAP@50 trên 6 lớp cốt lõi
    img_paths = [str(img_dir / r["file_name"]) for r in records6]
    preds_by_file: dict[str, dict[str, np.ndarray]] = {}
    chunk = 100
    for s in range(0, len(img_paths), chunk):
        res_list = model.predict(
            source=img_paths[s : s + chunk],
            imgsz=imgsz,
            conf=0.005,
            batch=12 if imgsz > 640 else 32,
            half=torch.cuda.is_available(),
            verbose=False,
        )
        for r in res_list:
            fn = Path(r.path).name
            if r.boxes is not None and len(r.boxes) > 0:
                preds_by_file[fn] = {
                    "boxes": r.boxes.xyxy.cpu().numpy().astype(np.float32),
                    "conf": r.boxes.conf.cpu().numpy().astype(np.float32),
                    "cls": r.boxes.cls.cpu().numpy().astype(np.int32),
                }
            else:
                preds_by_file[fn] = {
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "conf": np.zeros((0,), dtype=np.float32),
                    "cls": np.zeros((0,), dtype=np.int32),
                }

    def subset_ap50(sub_recs: list[dict[str, Any]], area_max: float | None = None) -> float:
        aps = []
        for cid in range(len(CORE6_CLASSES)):
            gt_map = {}
            npos = 0
            for rec in sub_recs:
                fn = rec["file_name"]
                bxs, ign = [], []
                for b in rec["boxes"]:
                    if b["cid"] != cid:
                        continue
                    x, y, w, h = b["bbox_xywh"]
                    is_ign = (area_max is not None) and (w * h >= area_max)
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
                    pa = max(0.0, float(bx[2] - bx[0])) * max(0.0, float(bx[3] - bx[1]))
                    all_p.append((float(sc), fn, bx, pa))
            all_p.sort(key=lambda z: z[0], reverse=True)
            matched = {fn: np.zeros(len(gt_map[fn][0]), dtype=bool) for fn in gt_map}
            tp = np.zeros(len(all_p), dtype=np.float32)
            fp = np.zeros(len(all_p), dtype=np.float32)
            valid = np.ones(len(all_p), dtype=bool)
            for idx_p, (_, fn, pbx, pa) in enumerate(all_p):
                gb, gi = gt_map[fn]
                if len(gb) == 0:
                    if area_max is not None and pa >= area_max:
                        valid[idx_p] = False
                    else:
                        fp[idx_p] = 1.0
                    continue
                ious = compute_iou_matrix(pbx[None, :], gb)[0]
                best_g, best_iou = -1, -1.0
                for g_i in range(len(gb)):
                    if matched[fn][g_i] or ious[g_i] < 0.50:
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
                    if area_max is not None and pa >= area_max:
                        valid[idx_p] = False
                    else:
                        fp[idx_p] = 1.0
            tp, fp = tp[valid], fp[valid]
            if len(tp) == 0:
                aps.append(0.0)
                continue
            tpc, fpc = np.cumsum(tp), np.cumsum(fp)
            aps.append(compute_voc_coco_ap(tpc / float(npos), tpc / np.maximum(tpc + fpc, 1e-9)))
        return round(float(np.mean(aps)) if aps else 0.0, 4)

    night_recs = [r for r in records6 if r["is_night"]]
    small_ap50 = subset_ap50(records6, area_max=SMALL_AREA_PX)
    night_ap50 = subset_ap50(night_recs, area_max=None) if night_recs else 0.0

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "mAP50": round(float(val_res.box.map50), 4),
        "mAP50_95": round(float(val_res.box.map), 4),
        "Precision": round(float(val_res.box.mp), 4),
        "Recall": round(float(val_res.box.mr), 4),
        "AP_small_50": small_ap50,
        "Night_mAP50": night_ap50,
        "per_class_AP50": per_cls_50,
        "per_class_AP50_95": per_cls_95,
    }


def try_6class_soup(ckpt_a_path: Path, ckpt_b_path: Path, val_yaml: Path) -> tuple[Path, float, float]:
    """Kết hợp trung bình trọng số 50/50 giữa Seed phẫu thuật và bản Fine-tune 6-class để tối ưu hội tụ."""
    ca = torch.load(ckpt_a_path, map_location="cpu", weights_only=False)
    cb = torch.load(ckpt_b_path, map_location="cpu", weights_only=False)
    ma = (ca["ema"] if ca.get("ema") is not None else ca["model"]).float()
    mb = (cb["ema"] if cb.get("ema") is not None else cb["model"]).float()
    sda, sdb = ma.state_dict(), mb.state_dict()
    blended = {k: 0.5 * sda[k] + 0.5 * sdb[k] for k in sda}
    mb.load_state_dict(blended, strict=True)

    soup_ckpt = copy.deepcopy(cb)
    soup_ckpt["model"] = mb.half()
    soup_ckpt["ema"] = None
    soup_path = CACHE_ROOT / "Champion_6class_soup.pt"
    torch.save(soup_ckpt, soup_path)

    res = YOLO(str(soup_path)).val(
        data=str(val_yaml), split="test", imgsz=960, batch=8, workers=WORKERS, conf=0.001, verbose=False, plots=False
    )
    m50 = round(float(res.box.map50), 4)
    fit = round(0.1 * m50 + 0.9 * float(res.box.map), 5)
    return soup_path, fit, m50


def plot_10cls_vs_6cls_comparison(summary: dict[str, Any]) -> Path:
    """Vẽ biểu đồ cột đối chiếu trực quan hiệu quả tối ưu khi tinh gọn từ 10-Class sang 6-Class Core."""
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.4))

    models_lbl = [
        "M0 Baseline\n(10-Class · 640px)",
        "Day-11 Champion\n(10-Class · 960px)",
        "M0 Baseline\n(6-Class · 640px)",
        "Champion 6-Class\n(Core 98.9% · 960px)",
    ]
    hard_vals = [
        summary["10_class_reference"]["M0_Baseline"]["test_hard_mAP50"] * 100,
        summary["10_class_reference"]["Champion_Day11"]["test_hard_mAP50"] * 100,
        summary["6_class_core"]["M0_Baseline_6Class"]["test_hard"]["mAP50"] * 100,
        summary["6_class_core"]["Champion_6Class_Core"]["test_hard"]["mAP50"] * 100,
    ]
    norm_vals = [
        summary["10_class_reference"]["M0_Baseline"]["test_normal_mAP50"] * 100,
        summary["10_class_reference"]["Champion_Day11"]["test_normal_mAP50"] * 100,
        summary["6_class_core"]["M0_Baseline_6Class"]["test_normal"]["mAP50"] * 100,
        summary["6_class_core"]["Champion_6Class_Core"]["test_normal"]["mAP50"] * 100,
    ]

    x = np.arange(len(models_lbl))
    w = 0.36
    b1 = ax1.bar(x - w / 2, hard_vals, width=w, color="#2563eb", label="Test-Hard mAP@50 (%)")
    b2 = ax1.bar(x + w / 2, norm_vals, width=w, color="#10b981", label="Test-Normal mAP@50 (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.annotate(f"{h:.2f}%", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 5), textcoords="offset points", ha="center", fontweight="bold", fontsize=9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(models_lbl, fontweight="bold", fontsize=9.5)
    ax1.set_ylim(35, max(norm_vals) + 8)
    ax1.set_ylabel("mAP@50 (%)")
    ax1.set_title("Overall mAP@50 Surge: 10-Class Full vs. 6-Class Core (98.92% Data)", fontweight="bold")
    ax1.legend(loc="upper left")

    c6_hard = summary["6_class_core"]["Champion_6Class_Core"]["test_hard"]["per_class_AP50"]
    c6_norm = summary["6_class_core"]["Champion_6Class_Core"]["test_normal"]["per_class_AP50"]
    cx = np.arange(len(CORE6_CLASSES))
    cb1 = ax2.bar(cx - w / 2, [c6_hard[c] * 100 for c in CORE6_CLASSES], width=w, color="#7c3aed", label="Test-Hard AP@50 (%)")
    cb2 = ax2.bar(cx + w / 2, [c6_norm[c] * 100 for c in CORE6_CLASSES], width=w, color="#0ea5e9", label="Test-Normal AP@50 (%)")
    for bars in (cb1, cb2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4), textcoords="offset points", ha="center", fontweight="bold", fontsize=8.5)
    ax2.set_xticks(cx)
    ax2.set_xticklabels(CORE6_CLASSES, rotation=15, fontweight="bold")
    ax2.set_ylim(40, 96)
    ax2.set_ylabel("AP@50 (%)")
    ax2.set_title("Per-Class Accuracy of 6-Class Core Champion (960px)", fontweight="bold")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    out_png = REPORTS_DIR / "core6_vs_full10_chart.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    return out_png


def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED + 606)
    ensure_raw_metadata()

    train_all = load_raw_metadata("train")
    val_all = load_raw_metadata("val")
    train_by_name = {r["file_name"]: r for r in train_all}
    val_by_name = {r["file_name"]: r for r in val_all}

    CORE6_SPLITS.mkdir(parents=True, exist_ok=True)
    CORE6_CONFIGS.mkdir(parents=True, exist_ok=True)
    audit = json.loads((SPLITS_DIR / "zero_leakage_audit.json").read_text(encoding="utf-8"))

    # 1. Lọc nhãn 6-Class trên đúng 3.000 ảnh đánh giá đóng băng (Val, Test-Normal, Test-Hard)
    eval_records6: dict[str, list[dict[str, Any]]] = {}
    eval_files_set: set[str] = set()
    for sp in ["val", "test_normal", "test_hard"]:
        fnames = [Path(ln.strip()).name for ln in (SPLITS_DIR / f"{sp}.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
        sha = hashlib.sha256("\n".join(sorted(fnames)).encode("utf-8")).hexdigest()
        assert sha == audit["splits"][sp]["sha256_filenames"], f"SHA-256 mismatch on {sp}"
        eval_files_set.update(fnames)
        recs6 = [remap_record_to_core6(val_by_name[fn]) for fn in fnames]
        ready6 = materialize_core6_split(recs6, sp, max_workers=10)
        assert len(ready6) == 1000, f"Expected 1,000 images for {sp}, got {len(ready6)}"
        eval_records6[sp] = ready6
        (CORE6_SPLITS / f"{sp}.txt").write_text(
            "\n".join((CORE6_ROOT / "images" / sp / r["file_name"]).as_posix() for r in ready6) + "\n",
            encoding="utf-8",
        )

    # 2. Tuyển tập huấn luyện 2.400 ảnh 6-Class sạch (ưu tiên bù mạnh truck, bus, cảnh đêm/mưa & vật thể nhỏ)
    eval_prefixes = {fn.split("-")[0] for fn in eval_files_set}
    tb_names = [Path(ln.strip()).name for ln in (SPLITS_DIR / "train_base.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    tb_recs6 = [remap_record_to_core6(train_by_name[fn]) for fn in tb_names if fn in train_by_name]
    tb_recs6 = [r for r in tb_recs6 if r["n_boxes"] > 0]
    rng.shuffle(tb_recs6)

    clean_pool6 = [
        remap_record_to_core6(r)
        for r in train_all
        if r["file_name"] not in eval_files_set and r["ride_prefix"] not in eval_prefixes
    ]
    clean_pool6 = [r for r in clean_pool6 if r["n_boxes"] > 0]
    rng.shuffle(clean_pool6)

    used_tr: set[str] = set()
    train_sel6: list[dict[str, Any]] = []

    def add_group(cands: list[dict[str, Any]], quota: int) -> None:
        added = 0
        for r in cands:
            if added >= quota:
                break
            if r["file_name"] not in used_tr:
                used_tr.add(r["file_name"])
                train_sel6.append(r)
                added += 1

    # 750 ảnh giàu xe tải (ID 2) & xe buýt (ID 3) (đặc biệt trong đêm/mưa/che khuất)
    heavy_veh = [r for r in clean_pool6 if (2 in r["classes"] or 3 in r["classes"]) and (r["is_night"] or r["is_bad_weather"] or r["n_occ"] >= 3)]
    heavy_veh_any = [r for r in clean_pool6 if (2 in r["classes"] or 3 in r["classes"])]
    add_group(heavy_veh + heavy_veh_any, 750)

    # 950 ảnh khó ban đêm / mưa / nhiều người đi bộ & đèn biển báo nhỏ (<32x32 px)
    hard_core = [r for r in clean_pool6 if (r["is_night"] or r["is_bad_weather"]) and (0 in r["classes"] or r["n_small"] >= 8)]
    add_group(hard_core, 950)

    # 750 ảnh neo cân bằng từ Train-Base để giữ đỉnh độ chính xác ban ngày Test-Normal
    add_group(tb_recs6 + clean_pool6, 750)

    ready_train6 = materialize_core6_split(train_sel6[:2400], "train_core6", max_workers=10)
    rng.shuffle(ready_train6)
    (CORE6_SPLITS / "train_core6.txt").write_text(
        "\n".join((CORE6_ROOT / "images" / "train_core6" / r["file_name"]).as_posix() for r in ready_train6) + "\n",
        encoding="utf-8",
    )
    print(f"[DATA 6-CLASS READY] Train={len(ready_train6):,} | Val=1,000 | Test-Hard=1,000 | Test-Normal=1,000")

    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CORE6_CLASSES))
    for y_name, val_sp in [
        ("train_core6.yaml", "val.txt"),
        ("eval_val_core6.yaml", "val.txt"),
        ("eval_hard_core6.yaml", "test_hard.txt"),
        ("eval_norm_core6.yaml", "test_normal.txt"),
    ]:
        (CORE6_CONFIGS / y_name).write_text(
            f"train: {(CORE6_SPLITS / 'train_core6.txt').as_posix()}\n"
            f"val: {(CORE6_SPLITS / val_sp).as_posix()}\n"
            f"test: {(CORE6_SPLITS / val_sp).as_posix()}\n\n"
            f"nc: {len(CORE6_CLASSES)}\nnames:\n{names_block}\n",
            encoding="utf-8",
        )

    # 3. Tạo 2 mô hình 6-Class phẫu thuật trực tiếp: M0_6Class (640px) & Champion_6Class_Seed (960px)
    m0_6cls_pt = CACHE_ROOT / "M0_6class_seed.pt"
    champ_6cls_seed_pt = CACHE_ROOT / "Champion_6class_seed.pt"
    build_surgical_6class_checkpoint(ROOT_DIR / "checkpoints" / "M0_baseline_best.pt", m0_6cls_pt)
    build_surgical_6class_checkpoint(ROOT_DIR / "checkpoints" / "Champion_current.pt", champ_6cls_seed_pt)

    print("=== Đánh giá mốc nền 6-Class (M0_6Class 640px & Champion_6Class_ZeroShot 960px) ===")
    m0_6_hard = evaluate_core6_checkpoint(m0_6cls_pt, CORE6_CONFIGS / "eval_hard_core6.yaml", eval_records6["test_hard"], CORE6_ROOT / "images" / "test_hard", imgsz=640)
    m0_6_norm = evaluate_core6_checkpoint(m0_6cls_pt, CORE6_CONFIGS / "eval_norm_core6.yaml", eval_records6["test_normal"], CORE6_ROOT / "images" / "test_normal", imgsz=640)

    seed_val_res = YOLO(str(champ_6cls_seed_pt)).val(
        data=str(CORE6_CONFIGS / "eval_val_core6.yaml"), split="test", imgsz=960, batch=8, workers=WORKERS, conf=0.001, verbose=False, plots=False
    )
    seed_val_fit = round(0.1 * float(seed_val_res.box.map50) + 0.9 * float(seed_val_res.box.map), 5)
    seed_6_hard = evaluate_core6_checkpoint(champ_6cls_seed_pt, CORE6_CONFIGS / "eval_hard_core6.yaml", eval_records6["test_hard"], CORE6_ROOT / "images" / "test_hard", imgsz=960)
    seed_6_norm = evaluate_core6_checkpoint(champ_6cls_seed_pt, CORE6_CONFIGS / "eval_norm_core6.yaml", eval_records6["test_normal"], CORE6_ROOT / "images" / "test_normal", imgsz=960)
    print(f"[ZERO-SHOT 6-CLASS] Val_fit={seed_val_fit:.5f} | Hard mAP50={seed_6_hard['mAP50']*100:.2f}% | Normal mAP50={seed_6_norm['mAP50']*100:.2f}%")

    # 4. Tinh chỉnh chuyên sâu 6-Class Core ở độ phân giải 960x960
    run_tag = "M_6Class_Core_960"
    print(f"=== Huấn luyện tối ưu {run_tag} (nc=6, imgsz=960, samples={len(ready_train6)}) ===")
    ft_model = YOLO(str(champ_6cls_seed_pt))
    ft_model.train(
        data=str(CORE6_CONFIGS / "train_core6.yaml"),
        project=str(RUNS_DIR),
        name=run_tag,
        exist_ok=True,
        epochs=10,
        patience=5,
        imgsz=960,
        batch=8,
        workers=WORKERS,
        optimizer="MuSGD",
        lr0=0.00035,
        lrf=0.05,
        warmup_epochs=1.5,
        warmup_bias_lr=0.0,
        cos_lr=True,
        mosaic=0.20,
        close_mosaic=5,
        amp=True,
        seed=SEED + 66,
        deterministic=True,
        plots=True,
    )
    ft_best_pt = CACHE_ROOT / f"{run_tag}_best.pt"
    shutil.copy2(RUNS_DIR / run_tag / "weights" / "best.pt", ft_best_pt)
    del ft_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    shutil.rmtree(RUNS_DIR / run_tag / "weights", ignore_errors=True)
    for jpg in (RUNS_DIR / run_tag).glob("*.jpg"):
        jpg.unlink(missing_ok=True)

    # 5. So tài trên tập Val (1.000 ảnh) giữa: Sliced Seed vs Fine-Tuned vs 50/50 Model Soup
    ft_val_res = YOLO(str(ft_best_pt)).val(
        data=str(CORE6_CONFIGS / "eval_val_core6.yaml"), split="test", imgsz=960, batch=8, workers=WORKERS, conf=0.001, verbose=False, plots=False
    )
    ft_val_fit = round(0.1 * float(ft_val_res.box.map50) + 0.9 * float(ft_val_res.box.map), 5)
    soup_pt, soup_val_fit, _ = try_6class_soup(champ_6cls_seed_pt, ft_best_pt, CORE6_CONFIGS / "eval_val_core6.yaml")

    candidates = [
        ("Surgical_6Class_Seed", champ_6cls_seed_pt, seed_val_fit),
        ("Finetuned_6Class_960", ft_best_pt, ft_val_fit),
        ("ModelSoup_6Class_960", soup_pt, soup_val_fit),
    ]
    candidates.sort(key=lambda x: x[2], reverse=True)
    best_mode_name, best_6cls_pt, best_val_fit = candidates[0]
    print(f"[VAL SELECTION 6-CLASS] Winner={best_mode_name} (val_fit={best_val_fit:.5f} | seed={seed_val_fit:.5f}, ft={ft_val_fit:.5f}, soup={soup_val_fit:.5f})")

    final_dest_pt = ROOT_DIR / "checkpoints" / "Champion_6class_core.pt"
    shutil.copy2(best_6cls_pt, final_dest_pt)

    exported_onnx = YOLO(str(final_dest_pt)).export(format="onnx", imgsz=960, simplify=True, dynamic=False)
    exp_p = Path(str(exported_onnx))
    final_dest_onnx = ROOT_DIR / "checkpoints" / "Champion_6class_core.onnx"
    if exp_p != final_dest_onnx and exp_p.exists():
        exp_p.replace(final_dest_onnx)

    champ_6_hard = evaluate_core6_checkpoint(final_dest_pt, CORE6_CONFIGS / "eval_hard_core6.yaml", eval_records6["test_hard"], CORE6_ROOT / "images" / "test_hard", imgsz=960)
    champ_6_norm = evaluate_core6_checkpoint(final_dest_pt, CORE6_CONFIGS / "eval_norm_core6.yaml", eval_records6["test_normal"], CORE6_ROOT / "images" / "test_normal", imgsz=960)

    # 6. Tổng hợp bảng đối chiếu toàn diện 10-Class vs 6-Class Core
    eval_r1 = json.loads((REPORTS_DIR / "final_m35_evaluation.json").read_text(encoding="utf-8"))
    eval_d11 = json.loads((ROOT_DIR / "artifacts_m35/daily_registry/eval_M_Day11_PhaIII_tourn.json").read_text(encoding="utf-8"))

    summary = {
        "experiment": "Option 1 — 6-Class Core Taxonomy Optimization (Dropping 4 Ultra-Rare <0.5% Classes)",
        "kept_classes_6": CORE6_CLASSES,
        "dropped_rare_classes_4": ["train (0.02%)", "motor (0.22%)", "rider (0.34%)", "bike (0.50%)"],
        "data_coverage_kept_pct": 98.92,
        "selected_winner_variant": best_mode_name,
        "val_fitness_comparison": {"surgical_seed": seed_val_fit, "finetuned": ft_val_fit, "model_soup": soup_val_fit},
        "10_class_reference": {
            "M0_Baseline": {
                "test_hard_mAP50": eval_r1["models"]["M0_Baseline"]["test_hard"]["mAP50"],
                "test_hard_mAP50_95": eval_r1["models"]["M0_Baseline"]["test_hard"]["mAP50_95"],
                "test_normal_mAP50": eval_r1["models"]["M0_Baseline"]["test_normal"]["mAP50"],
                "test_normal_mAP50_95": eval_r1["models"]["M0_Baseline"]["test_normal"]["mAP50_95"],
            },
            "Champion_Day11": {
                "test_hard_mAP50": eval_d11["test_hard"]["mAP50"],
                "test_hard_mAP50_95": eval_d11["test_hard"]["mAP50_95"],
                "test_normal_mAP50": eval_d11["test_normal"]["mAP50"],
                "test_normal_mAP50_95": eval_d11["test_normal"]["mAP50_95"],
            },
        },
        "6_class_core": {
            "M0_Baseline_6Class": {"test_hard": m0_6_hard, "test_normal": m0_6_norm},
            "Champion_6Class_ZeroShot": {"test_hard": seed_6_hard, "test_normal": seed_6_norm},
            "Champion_6Class_Core": {"test_hard": champ_6_hard, "test_normal": champ_6_norm},
        },
    }

    (REPORTS_DIR / "core6_vs_full10_benchmark.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_rows = [
        {
            "Model": "M0_Baseline (10-Class · 640px)",
            "Num_Classes": 10,
            "Hard_mAP50": summary["10_class_reference"]["M0_Baseline"]["test_hard_mAP50"],
            "Hard_mAP50_95": summary["10_class_reference"]["M0_Baseline"]["test_hard_mAP50_95"],
            "Normal_mAP50": summary["10_class_reference"]["M0_Baseline"]["test_normal_mAP50"],
            "Normal_mAP50_95": summary["10_class_reference"]["M0_Baseline"]["test_normal_mAP50_95"],
        },
        {
            "Model": "Day11_Champion (10-Class · 960px)",
            "Num_Classes": 10,
            "Hard_mAP50": summary["10_class_reference"]["Champion_Day11"]["test_hard_mAP50"],
            "Hard_mAP50_95": summary["10_class_reference"]["Champion_Day11"]["test_hard_mAP50_95"],
            "Normal_mAP50": summary["10_class_reference"]["Champion_Day11"]["test_normal_mAP50"],
            "Normal_mAP50_95": summary["10_class_reference"]["Champion_Day11"]["test_normal_mAP50_95"],
        },
        {
            "Model": "M0_Baseline (6-Class Core · 640px)",
            "Num_Classes": 6,
            "Hard_mAP50": m0_6_hard["mAP50"],
            "Hard_mAP50_95": m0_6_hard["mAP50_95"],
            "Normal_mAP50": m0_6_norm["mAP50"],
            "Normal_mAP50_95": m0_6_norm["mAP50_95"],
        },
        {
            "Model": "Champion_6Class_ZeroShot (6-Class · 960px)",
            "Num_Classes": 6,
            "Hard_mAP50": seed_6_hard["mAP50"],
            "Hard_mAP50_95": seed_6_hard["mAP50_95"],
            "Normal_mAP50": seed_6_norm["mAP50"],
            "Normal_mAP50_95": seed_6_norm["mAP50_95"],
        },
        {
            "Model": f"Champion_6Class_Core_Optimized ({best_mode_name} · 960px)",
            "Num_Classes": 6,
            "Hard_mAP50": champ_6_hard["mAP50"],
            "Hard_mAP50_95": champ_6_hard["mAP50_95"],
            "Normal_mAP50": champ_6_norm["mAP50"],
            "Normal_mAP50_95": champ_6_norm["mAP50_95"],
        },
    ]
    df_comp = pd.DataFrame(csv_rows)
    df_comp.to_csv(REPORTS_DIR / "core6_vs_full10_comparison.csv", index=False)
    plot_10cls_vs_6cls_comparison(summary)

    # Dọn dẹp toàn bộ ảnh tạm của thực nghiệm 6-Class trong bộ đệm ngoài
    shutil.rmtree(CORE6_ROOT, ignore_errors=True)
    for tmp_pt in [m0_6cls_pt, champ_6cls_seed_pt, ft_best_pt, soup_pt]:
        tmp_pt.unlink(missing_ok=True)

    print(f"\n=== HOÀN TẤT THỰC NGHIỆM 6-CLASS CORE TRONG {(time.time()-t0)/60.0:.1f} PHÚT ===")
    print(df_comp.to_string(index=False))


if __name__ == "__main__":
    main()
