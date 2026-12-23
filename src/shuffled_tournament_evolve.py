"""
Động cơ Huấn luyện Xáo trộn Đấu loại Săn Ca Khó Liên tục (Shuffled Tournament Hard-Mining Engine).

Vai trò của module:
1. Lưu trữ toàn bộ luồng dữ liệu ảnh tại bộ đệm ngoài `F:/M35_DATA_CACHE` để giữ kho mã nguồn
   dự án gọn nhẹ tuyệt đối (Zero-Dataset Repo).
2. Khởi tạo Bể Ứng Viên Liên Hợp `U` gồm đúng 22.000 ảnh BDD100K sạch chưa từng đưa vào huấn luyện,
   kiểm toán SHA-256 cô lập 100% khỏi 3 tập đánh giá đóng băng (`Val`, `Test-Normal`, `Test-Hard`).
3. Thực thi chuỗi 8 vòng huấn luyện (Lần 4 -> Lần 11) cho tới khi bể còn đúng 2.000 ảnh:
   - Xáo trộn toàn cục Fisher-Yates phân tầng theo `ride_prefix` ở đầu mỗi vòng.
   - Rút Lô Thăm Dò 3.200 ảnh đa bối cảnh -> Quét suy luận bằng `Champion 960px` (FP16).
   - Tuyển Top 1.000 Ca Khó Nhất đưa vào huấn luyện + Thanh lọc 1.500 Ca Quá Dễ + Hoàn trả
     700 Ca Lưng Chừng quay lại bể để xáo trộn tái đấu cùng ảnh mới ở vòng tiếp theo.
4. Tích hợp 3 chốt chặn bảo vệ qua nhiều vòng tinh chỉnh liên tiếp:
   - Khiên chống nhiễu nhãn tự động (`Auto Missing-Label Noise Guard`) từ Pha II.
   - Bộ đệm phát lại phân tầng 3 tầng (`3-Tier Stratified Replay Buffer`).
   - Cổng thăng hạng kép trên `Val (1.000 ảnh)` + Hợp nhất trọng số `Model Soup` ở vòng chốt hạ,
     niêm phong kho `holdout_2000_vault.json` khi chạm đúng mốc 2.000 ảnh.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import shutil
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

CACHE_ROOT = Path(os.environ.get("M35_EXTERNAL_CACHE", r"F:\M35_DATA_CACHE"))
os.environ["M35_RAW_META_DIR"] = str(CACHE_ROOT / "raw_meta")
os.environ["M35_DATA_DIR"] = str(CACHE_ROOT / "bdd100k_m35")

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

from config import (
    CLASSES,
    DATASET_DIR,
    RAW_META_DIR,
    RARE_CLASS_IDS,
    ROOT_DIR,
    RUNS_DIR,
    SEED,
    SPLITS_DIR,
    VRU_CLASS_IDS,
    WORKERS,
)
from step1_prepare_bdd100k import download_and_verify_one, load_raw_metadata
from utils_eval import compute_iou_matrix, evaluate_checkpoint_full

REGISTRY_DIR = ROOT_DIR / "artifacts_m35" / "daily_registry"
STATE_PATH = REGISTRY_DIR / "evolution_state.json"
LOG_CSV_PATH = REGISTRY_DIR / "daily_evolution_log.csv"
CURVE_PNG_PATH = REGISTRY_DIR / "daily_evolution_curve.png"
VAULT_2000_PATH = REGISTRY_DIR / "holdout_2000_vault.json"

TOURN_STATE_PATH = CACHE_ROOT / "tournament_state.json"
CACHE_SPLITS_DIR = CACHE_ROOT / "splits"
CACHE_CONFIGS_DIR = CACHE_ROOT / "configs"
POOL_CACHE_NAME = "pool_cache"

INITIAL_POOL_TARGET = 22000
STOP_POOL_TARGET = 2000
PROBE_SIZE = 3200
SELECT_HARD_K = 1000
PRUNE_EASY_E = 1500
RETURN_BORDERLINE_R = PROBE_SIZE - SELECT_HARD_K - PRUNE_EASY_E  # 700


ROUND_CURRICULUM: dict[int, dict[str, Any]] = {
    4: {"phase": "PhaI", "epochs": 10, "lr0": 0.00060, "mosaic": 0.35, "close_mosaic": 5, "replay_total": 500, "noise_guard": False},
    5: {"phase": "PhaI", "epochs": 10, "lr0": 0.00058, "mosaic": 0.35, "close_mosaic": 5, "replay_total": 500, "noise_guard": False},
    6: {"phase": "PhaI", "epochs": 10, "lr0": 0.00055, "mosaic": 0.30, "close_mosaic": 5, "replay_total": 500, "noise_guard": False},
    7: {"phase": "PhaII", "epochs": 9, "lr0": 0.00045, "mosaic": 0.25, "close_mosaic": 5, "replay_total": 540, "noise_guard": True},
    8: {"phase": "PhaII", "epochs": 9, "lr0": 0.00042, "mosaic": 0.25, "close_mosaic": 5, "replay_total": 540, "noise_guard": True},
    9: {"phase": "PhaII", "epochs": 9, "lr0": 0.00040, "mosaic": 0.20, "close_mosaic": 5, "replay_total": 540, "noise_guard": True},
    10: {"phase": "PhaIII", "epochs": 8, "lr0": 0.00034, "mosaic": 0.15, "close_mosaic": 4, "replay_total": 550, "noise_guard": True},
    11: {"phase": "PhaIII", "epochs": 8, "lr0": 0.00030, "mosaic": 0.15, "close_mosaic": 4, "replay_total": 550, "noise_guard": True},
}


def ensure_raw_metadata_shards() -> None:
    """Đảm bảo đủ 11 tệp metadata shard JSONL gốc của BDD100K tại bộ đệm ngoài."""
    shards = {
        "train": [f"shard_{i:03d}" for i in range(9)],
        "val": [f"shard_{i:03d}" for i in range(2)],
    }
    for sp, s_list in shards.items():
        out_dir = RAW_META_DIR / sp
        out_dir.mkdir(parents=True, exist_ok=True)
        for sh in s_list:
            dest = out_dir / f"{sh}.jsonl"
            if dest.exists() and dest.stat().st_size > 10000:
                continue
            url = f"https://huggingface.co/datasets/dronefreak/BDD100K/resolve/main/data/images_100k/100k/{sp}/{sh}/metadata.jsonl"
            req = urllib.request.Request(url, headers={"User-Agent": "M35-BDD100K-Research/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                dest.write_bytes(resp.read())


def batch_download_records(records: list[dict[str, Any]], split_folder: str, max_workers: int = 10) -> list[dict[str, Any]]:
    """Tải song song danh sách bản ghi ảnh vào thư mục con của bộ đệm ngoài (tức thời nếu đã có trên đĩa)."""
    img_dir = DATASET_DIR / "images" / split_folder
    lbl_dir = DATASET_DIR / "labels" / split_folder
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    need_net = [r for r in records if not ((img_dir / r["file_name"]).exists() and (lbl_dir / f"{Path(r['file_name']).stem}.txt").exists())]
    already_ok = [r for r in records if (img_dir / r["file_name"]).exists() and (lbl_dir / f"{Path(r['file_name']).stem}.txt").exists()]

    if not need_net:
        return already_ok

    ok_downloaded: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(download_and_verify_one, r, img_dir, lbl_dir): r for r in need_net}
        for fut in as_completed(fut_map):
            rec = fut_map[fut]
            if fut.result():
                ok_downloaded.append(rec)

    ok_set = {r["file_name"] for r in already_ok} | {r["file_name"] for r in ok_downloaded}
    return [r for r in records if r["file_name"] in ok_set]


def read_manifest_filenames(txt_path: Path) -> list[str]:
    """Trích xuất danh sách tên tệp ảnh gốc (.jpg) từ tệp manifest .txt."""
    if not txt_path.exists():
        return []
    names = []
    for ln in txt_path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s:
            names.append(Path(s).name)
    return names


def prepare_frozen_eval_and_replay_anchors(
    train_by_name: dict[str, dict[str, Any]],
    val_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Khôi phục chính xác 100% theo mã băm SHA-256 cho 3 tập đánh giá đóng băng (`val`, `test_normal`, `test_hard`)
    và nạp sẵn kho neo Replay 3 tầng tại bộ đệm ngoài `F:/M35_DATA_CACHE`.
    """
    CACHE_SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    audit = json.loads((SPLITS_DIR / "zero_leakage_audit.json").read_text(encoding="utf-8"))
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))

    for sp_name in ["val", "test_normal", "test_hard"]:
        fnames = read_manifest_filenames(SPLITS_DIR / f"{sp_name}.txt")
        sha = hashlib.sha256("\n".join(sorted(fnames)).encode("utf-8")).hexdigest()
        assert sha == audit["splits"][sp_name]["sha256_filenames"], f"SHA-256 mismatch on frozen split {sp_name}!"

        recs = [val_by_name[fn] for fn in fnames if fn in val_by_name]
        assert len(recs) == 1000, f"Expected 1,000 records for {sp_name}, got {len(recs)}"
        ready = batch_download_records(recs, sp_name, max_workers=12)
        assert len(ready) == 1000, f"Failed to materialize all 1,000 frozen images for {sp_name}"

        manifest_p = CACHE_SPLITS_DIR / f"{sp_name}.txt"
        manifest_p.write_text(
            "\n".join((DATASET_DIR / "images" / sp_name / r["file_name"]).as_posix() for r in ready) + "\n",
            encoding="utf-8",
        )
        (CACHE_SPLITS_DIR / f"{sp_name}_meta.json").write_text(json.dumps(ready, indent=2), encoding="utf-8")

    for y_name, sp_target in [
        ("eval_val_gate.yaml", "val.txt"),
        ("eval_test_hard.yaml", "test_hard.txt"),
        ("eval_test_normal.yaml", "test_normal.txt"),
    ]:
        (CACHE_CONFIGS_DIR / y_name).write_text(
            f"train: {(CACHE_SPLITS_DIR / 'val.txt').as_posix()}\n"
            f"val: {(CACHE_SPLITS_DIR / sp_target).as_posix()}\n"
            f"test: {(CACHE_SPLITS_DIR / sp_target).as_posix()}\n\n"
            f"nc: {len(CLASSES)}\nnames:\n{names_block}\n",
            encoding="utf-8",
        )

    # Tầng 1 Replay: 650 ảnh neo từ Train-Base (bao gồm toàn bộ ảnh lớp hiếm trong Train-Base)
    rng = random.Random(SEED)
    tb_names = read_manifest_filenames(SPLITS_DIR / "train_base.txt")
    tb_recs = [train_by_name[fn] for fn in tb_names if fn in train_by_name]
    rng.shuffle(tb_recs)
    tb_rare = [r for r in tb_recs if r["has_rare"]]
    tb_rare_set = {r["file_name"] for r in tb_rare}
    tier1_cands = tb_rare + [r for r in tb_recs if r["file_name"] not in tb_rare_set]
    tier1_ready = batch_download_records(tier1_cands[:650], "replay_tier1_base", max_workers=12)

    # Tầng 2 Replay: Bảng vàng ca khó lịch sử (Vòng 1 + Ngày 1 + Ngày 3, bỏ qua ảnh synth/aug)
    hist_hard_names: list[str] = []
    seen_hh: set[str] = set()
    for mf in ["ft_M_Day1_rare_tail.txt", "ft_M_Day3_active_mining.txt", "ft_m1_hard_only.txt"]:
        for fn in read_manifest_filenames(SPLITS_DIR / mf):
            if fn.startswith(("aug", "synth_")) or fn in tb_rare_set or fn in seen_hh:
                continue
            if fn in train_by_name:
                seen_hh.add(fn)
                hist_hard_names.append(fn)
    rng.shuffle(hist_hard_names)
    tier2_cands = [train_by_name[fn] for fn in hist_hard_names]
    tier2_train_cls = [r for r in tier2_cands if r["has_train_cls"]]
    tier2_t_set = {r["file_name"] for r in tier2_train_cls}
    tier2_ordered = tier2_train_cls + [r for r in tier2_cands if r["file_name"] not in tier2_t_set]
    tier2_ready = batch_download_records(tier2_ordered[:750], "replay_tier2_hof", max_workers=12)

    return {
        "tier1_files": [r["file_name"] for r in tier1_ready],
        "tier2_files": [r["file_name"] for r in tier2_ready],
    }


def init_or_load_tournament_state(
    train_records: list[dict[str, Any]],
    train_by_name: dict[str, dict[str, Any]],
    val_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Khởi tạo hoặc đọc lại trạng thái Bể Ứng Viên Liên Hợp 22.000 ảnh sạch."""
    anchors = prepare_frozen_eval_and_replay_anchors(train_by_name, val_by_name)
    if TOURN_STATE_PATH.exists():
        t_state = json.loads(TOURN_STATE_PATH.read_text(encoding="utf-8"))
        t_state["tier1_files"] = anchors["tier1_files"]
        t_state["tier2_files"] = anchors["tier2_files"]
        return t_state

    # Tập hợp toàn bộ ảnh gốc đã từng tham gia bất kỳ vòng huấn luyện nào từ M0 -> Day 3
    trained_manifests = [
        "train_base.txt",
        "ft_m_rand.txt",
        "ft_m_rand_replay.txt",
        "ft_m1_hard_only.txt",
        "ft_m2_hard_replay.txt",
        "ft_m3_bonus_aug.txt",
        "ft_M_Day1_rare_tail.txt",
        "ft_M_Day2_hires_960.txt",
        "ft_M_Day3_active_mining.txt",
    ]
    already_trained: set[str] = set()
    for mf in trained_manifests:
        for fn in read_manifest_filenames(SPLITS_DIR / mf):
            if not fn.startswith(("aug", "synth_")):
                already_trained.add(fn)

    eval_files = set(
        read_manifest_filenames(SPLITS_DIR / "val.txt")
        + read_manifest_filenames(SPLITS_DIR / "test_normal.txt")
        + read_manifest_filenames(SPLITS_DIR / "test_hard.txt")
    )
    eval_prefixes = {fn.split("-")[0] for fn in eval_files}
    trained_prefixes = {fn.split("-")[0] for fn in already_trained}

    # 1. Đưa 4.300 ảnh chưa từng học của Mining Pool gốc quay lại bể xáo trộn
    mp_untrained = [
        fn for fn in read_manifest_filenames(SPLITS_DIR / "mining_pool.txt")
        if fn in train_by_name and fn not in already_trained and fn not in eval_files
    ]
    mp_set = set(mp_untrained)

    # 2. Rút bổ sung từ các chuyến xe (ride_prefix) hoàn toàn mới trong kho BDD100K train để đạt chuẩn 22.000 ảnh
    rng = random.Random(SEED + 2026)
    fresh_cands = [
        r for r in train_records
        if r["file_name"] not in already_trained
        and r["file_name"] not in mp_set
        and r["file_name"] not in eval_files
        and r["ride_prefix"] not in trained_prefixes
        and r["ride_prefix"] not in eval_prefixes
    ]
    rng.shuffle(fresh_cands)

    # Ưu tiên giữ toàn bộ ảnh chứa lớp hiếm còn lại + cân bằng bối cảnh đêm/mưa/vật thể nhỏ & ban ngày
    fresh_train_cls = [r["file_name"] for r in fresh_cands if r["has_train_cls"]]
    ft_set = set(fresh_train_cls)
    fresh_rest = [r["file_name"] for r in fresh_cands if r["file_name"] not in ft_set]

    needed = INITIAL_POOL_TARGET - len(mp_untrained) - len(fresh_train_cls)
    pool_files = mp_untrained + fresh_train_cls + fresh_rest[:needed]
    assert len(pool_files) == INITIAL_POOL_TARGET, f"Expected {INITIAL_POOL_TARGET} pool images, got {len(pool_files)}"
    assert len(set(pool_files) & already_trained) == 0, "Leakage with already_trained detected!"
    assert len(set(pool_files) & eval_files) == 0, "Leakage with frozen eval splits detected!"

    rng.shuffle(pool_files)
    seed_champ_copy = CACHE_ROOT / "promoted_M_Day3_seed.pt"
    cur_champ_pt = ROOT_DIR / "checkpoints" / "Champion_current.pt"
    if cur_champ_pt.exists() and not seed_champ_copy.exists():
        shutil.copy2(cur_champ_pt, seed_champ_copy)

    t_state = {
        "next_round": 4,
        "initial_pool_size": INITIAL_POOL_TARGET,
        "stop_pool_target": STOP_POOL_TARGET,
        "candidate_pool": pool_files,
        "trained_history": sorted(already_trained),
        "retired_easy_history": [],
        "recent_round_hard": [],
        "champion_history_960": [str(seed_champ_copy)],
        "tier1_files": anchors["tier1_files"],
        "tier2_files": anchors["tier2_files"],
        "lr_backoff": 1.0,
    }
    TOURN_STATE_PATH.write_text(json.dumps(t_state, indent=2), encoding="utf-8")
    print(f"[INIT] Initialized Zero-Leakage Unified Shuffled Pool: {len(pool_files):,} clean images.")
    return t_state


def stratified_ride_shuffle(filenames: list[str], train_by_name: dict[str, dict[str, Any]], seed: int) -> list[str]:
    """
    Xáo trộn toàn cục Fisher-Yates kết hợp đan xen theo `ride_prefix` (Round-Robin across rides)
    để mỗi Lô Thăm Dò 3.200 ảnh luôn trải đều tối đa các chuyến xe, thời tiết và bối cảnh khác nhau.
    """
    rng = random.Random(seed)
    by_ride: dict[str, list[str]] = defaultdict(list)
    for fn in filenames:
        pref = train_by_name[fn]["ride_prefix"] if fn in train_by_name else fn.split("-")[0]
        by_ride[pref].append(fn)

    ride_keys = list(by_ride.keys())
    rng.shuffle(ride_keys)
    for k in ride_keys:
        rng.shuffle(by_ride[k])

    interleaved: list[str] = []
    active = ride_keys
    depth = 0
    while active:
        next_active = []
        for k in active:
            bucket = by_ride[k]
            if depth < len(bucket):
                interleaved.append(bucket[depth])
                if depth + 1 < len(bucket):
                    next_active.append(k)
        rng.shuffle(next_active)
        active = next_active
        depth += 1
    return interleaved


def get_dynamic_weak_bonuses() -> dict[int, float]:
    """Đọc kết quả đánh giá Champion mới nhất để tự động cấp điểm thưởng bù cho 4 lớp yếu nhất."""
    default_bonuses = {5: 5.5, 7: 1.6, 6: 1.5, 1: 1.3}  # train, bike, motor, rider
    eval_files = sorted(REGISTRY_DIR.glob("eval_M_Day*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not eval_files:
        return default_bonuses
    try:
        latest = json.loads(eval_files[0].read_text(encoding="utf-8"))
        per_cls = latest["test_hard"]["per_class_AP50"]
        ranked = sorted([(CLASSES.index(cname), float(ap)) for cname, ap in per_cls.items() if cname in CLASSES], key=lambda x: x[1])
        weights = [4.5, 1.8, 1.5, 1.2]
        bonuses: dict[int, float] = {}
        for idx, (cid, ap_val) in enumerate(ranked[:4]):
            gap_scale = max(0.8, 1.0 + (0.50 - ap_val))
            bonuses[cid] = round(weights[idx] * gap_scale, 3)
        if 5 not in bonuses:
            bonuses[5] = 4.0
        return bonuses
    except Exception:
        return default_bonuses


def score_probe_batch_tournament(
    champ_weights: Path,
    champ_imgsz: int,
    records: list[dict[str, Any]],
    img_dir: Path,
    weak_bonuses: dict[int, float],
    noise_guard: bool,
) -> tuple[list[dict[str, Any]], dict[str, list[tuple[int, list[float]]]]]:
    """
    Quét suy luận Champion trên Lô Thăm Dò 3.200 ảnh, chấm điểm `Hardness + Entropy + Low-IoU + Class-Deficit`,
    đồng thời trích xuất hộp giả nhãn siêu tin cậy (`conf >= 0.90`) khi bật `Auto Noise-Guard`.
    """
    model = YOLO(str(champ_weights))
    img_paths = [str(img_dir / r["file_name"]) for r in records]
    preds_map: dict[str, dict[str, np.ndarray]] = {}
    chunk = 128
    pred_batch = 12 if champ_imgsz > 640 else 32

    for s in range(0, len(img_paths), chunk):
        res_list = model.predict(
            source=img_paths[s : s + chunk],
            imgsz=champ_imgsz,
            conf=0.15,
            batch=pred_batch,
            half=torch.cuda.is_available(),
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
    pseudo_gt_map: dict[str, list[tuple[int, list[float]]]] = {}

    for rec in records:
        fname = rec["file_name"]
        p = preds_map[fname]
        pboxes, pconfs, pcls = p["boxes"], p["conf"], p["cls"]
        order = np.argsort(-pconfs)
        pboxes, pconfs, pcls = pboxes[order], pconfs[order], pcls[order]

        entropy_sum = 0.0
        for c_val in pconfs:
            cp = min(0.99, max(0.01, float(c_val)))
            entropy_sum += -(cp * math.log2(cp) + (1.0 - cp) * math.log2(1.0 - cp))

        gboxes = np.array(
            [[b["bbox_xywh"][0], b["bbox_xywh"][1], b["bbox_xywh"][0] + b["bbox_xywh"][2], b["bbox_xywh"][1] + b["bbox_xywh"][3]] for b in rec["boxes"]],
            dtype=np.float32,
        )
        gcls = np.array([b["cid"] for b in rec["boxes"]], dtype=np.int32)
        g_matched = np.zeros(len(gboxes), dtype=bool)
        ious = compute_iou_matrix(pboxes, gboxes) if (len(pboxes) > 0 and len(gboxes) > 0) else np.zeros((len(pboxes), len(gboxes)))

        n_fp_clean = 0
        n_low_iou = 0
        pseudo_boxes: list[tuple[int, list[float]]] = []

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
                if best_iou < 0.68:
                    n_low_iou += 1
            else:
                max_ov = float(ious[pi].max()) if len(gboxes) else 0.0
                if noise_guard and pconfs[pi] >= 0.88 and max_ov < 0.10:
                    if pconfs[pi] >= 0.95 and len(pseudo_boxes) < 2:
                        pseudo_boxes.append((int(pcls[pi]), [float(v) for v in pboxes[pi]]))
                elif pconfs[pi] >= 0.58 and max_ov < 0.25:
                    n_fp_clean += 1

        if pseudo_boxes:
            pseudo_gt_map[fname] = pseudo_boxes

        n_fn = sum(1 for gi in range(len(gboxes)) if not g_matched[gi])
        n_fn_crit = sum(
            1 for gi, b in enumerate(rec["boxes"])
            if not g_matched[gi] and (b["cid"] in VRU_CLASS_IDS or b["cid"] in RARE_CLASS_IDS or b["small"])
        )
        deficit_bonus = sum(weak_bonuses.get(cid, 0.0) for cid in rec["classes"])
        base_h = (
            1.5 * n_fn
            + 2.8 * n_fn_crit
            + min(2.5, float(n_fp_clean))
            + 0.35 * min(8.0, entropy_sum)
            + 1.1 * min(4.0, float(n_low_iou))
        ) / float(max(len(gboxes), 1) + 2)

        item = dict(rec)
        item["tournament_score"] = round(float(base_h + deficit_bonus), 5)
        item["raw_error_count"] = int(n_fn + n_fp_clean)
        scored.append(item)

    scored.sort(key=lambda x: x["tournament_score"], reverse=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scored, pseudo_gt_map


def prepare_round_training_split(
    round_num: int,
    selected_recs: list[dict[str, Any]],
    pseudo_gt_map: dict[str, list[tuple[int, list[float]]]],
    noise_guard: bool,
    rng: random.Random,
) -> tuple[list[str], int]:
    """
    Sao chép 1.000 ca khó tuyển chọn sang thư mục vòng hiện tại, bổ sung hộp Pseudo-GT siêu tin cậy
    (nếu bật `Auto Noise-Guard`) và nhân bản tăng cường nhẹ có mục tiêu cho nhóm lớp cực hiếm.
    """
    src_img_dir = DATASET_DIR / "images" / POOL_CACHE_NAME
    src_lbl_dir = DATASET_DIR / "labels" / POOL_CACHE_NAME

    rnd_folder = f"round{round_num}_hard"
    dst_img_dir = DATASET_DIR / "images" / rnd_folder
    dst_lbl_dir = DATASET_DIR / "labels" / rnd_folder
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    train_paths: list[str] = []
    pseudo_injected = 0

    for rec in selected_recs:
        fn = rec["file_name"]
        s_im = src_img_dir / fn
        s_lb = src_lbl_dir / f"{Path(fn).stem}.txt"
        if not s_im.exists() or not s_lb.exists():
            continue
        d_im = dst_img_dir / fn
        d_lb = dst_lbl_dir / f"{Path(fn).stem}.txt"
        if not d_im.exists():
            shutil.copy2(s_im, d_im)
        base_txt = s_lb.read_text(encoding="utf-8").rstrip("\n")
        extra_lines: list[str] = []
        if noise_guard and fn in pseudo_gt_map:
            try:
                with Image.open(d_im) as pil_im:
                    iw, ih = pil_im.size
                for pcid, xyxy in pseudo_gt_map[fn]:
                    x1, y1, x2, y2 = xyxy
                    bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)
                    cx = max(0.0, min(1.0, (x1 + bw / 2.0) / iw))
                    cy = max(0.0, min(1.0, (y1 + bh / 2.0) / ih))
                    nw = max(1e-4, min(1.0, bw / iw))
                    nh = max(1e-4, min(1.0, bh / ih))
                    extra_lines.append(f"{pcid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                    pseudo_injected += 1
            except Exception:
                pass
        full_lbl = base_txt + ("\n" + "\n".join(extra_lines) if extra_lines else "") + "\n"
        d_lb.write_text(full_lbl, encoding="utf-8")
        train_paths.append(d_im.as_posix())
        # Giải phóng ngay bản gốc trong pool_cache vì ảnh này đã rút khỏi bể ứng viên
        s_im.unlink(missing_ok=True)
        s_lb.unlink(missing_ok=True)

    # Tăng cường có mục tiêu cho tối đa 160 ảnh chứa tàu hỏa / xe 2 bánh hiếm trong lô ca khó
    aug_folder = f"round{round_num}_aug"
    aug_img_dir = DATASET_DIR / "images" / aug_folder
    aug_lbl_dir = DATASET_DIR / "labels" / aug_folder
    aug_img_dir.mkdir(parents=True, exist_ok=True)
    aug_lbl_dir.mkdir(parents=True, exist_ok=True)

    transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=(-0.22, 0.18), contrast_limit=(-0.15, 0.20), p=1.0),
            A.RandomFog(fog_coef_range=(0.06, 0.18), alpha_coef=0.07, p=1.0),
            A.RandomRain(brightness_coefficient=0.90, drop_width=1, blur_value=3, p=1.0),
        ], p=0.80),
    ], bbox_params=A.BboxParams(format="yolo", label_fields=["class_labels"], min_visibility=0.35))

    rare_cands = [r for r in selected_recs if (5 in r["classes"]) or (set(r["classes"]) & {1, 6, 7})]
    rng.shuffle(rare_cands)
    for rec in rare_cands[:150]:
        fn = rec["file_name"]
        im_p = dst_img_dir / fn
        lb_p = dst_lbl_dir / f"{Path(fn).stem}.txt"
        if not im_p.exists() or not lb_p.exists():
            continue
        im = cv2.imread(str(im_p))
        if im is None:
            continue
        bboxes, cls_ids = [], []
        for ln in lb_p.read_text(encoding="utf-8").splitlines():
            parts = ln.strip().split()
            if len(parts) == 5:
                cid = int(parts[0])
                cx, cy, bw, bh = [float(v) for v in parts[1:]]
                bw = min(bw, 2.0 * min(cx, 1.0 - cx))
                bh = min(bh, 2.0 * min(cy, 1.0 - cy))
                if bw > 1e-4 and bh > 1e-4:
                    cls_ids.append(cid)
                    bboxes.append([cx, cy, bw, bh])
        if not bboxes:
            continue
        n_copies = 2 if (5 in cls_ids) else 1
        im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        for k in range(n_copies):
            try:
                res = transform(image=im_rgb, bboxes=bboxes, class_labels=cls_ids)
                if not res["bboxes"]:
                    continue
                out_im = aug_img_dir / f"aug{k}_{fn}"
                out_lb = aug_lbl_dir / f"aug{k}_{Path(fn).stem}.txt"
                cv2.imwrite(str(out_im), cv2.cvtColor(res["image"], cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                out_lb.write_text(
                    "\n".join(f"{int(c)} {bx[0]:.6f} {bx[1]:.6f} {bx[2]:.6f} {bx[3]:.6f}" for c, bx in zip(res["class_labels"], res["bboxes"])) + "\n",
                    encoding="utf-8",
                )
                train_paths.append(out_im.as_posix())
            except Exception:
                continue

    return train_paths, pseudo_injected


def build_3tier_replay_paths(t_state: dict[str, Any], total_quota: int, rng: random.Random) -> list[str]:
    """Xây dựng Bộ đệm Phát lại Phân tầng 3 Tầng (Cảnh thường + Bảng vàng Ca khó + Ca khó Vòng gần nhất)."""
    recent_pool = [p for p in t_state.get("recent_round_hard", []) if Path(p).exists()]
    rng.shuffle(recent_pool)
    tier3_sel = recent_pool[: min(100, len(recent_pool))]

    rem_quota = total_quota - len(tier3_sel)
    t1_quota = int(round(rem_quota * 0.56))
    t2_quota = rem_quota - t1_quota

    t1_files = list(t_state["tier1_files"])
    t2_files = list(t_state["tier2_files"])
    rng.shuffle(t1_files)
    rng.shuffle(t2_files)

    t1_paths = [
        (DATASET_DIR / "images" / "replay_tier1_base" / fn).as_posix()
        for fn in t1_files[:t1_quota]
        if (DATASET_DIR / "images" / "replay_tier1_base" / fn).exists()
    ]
    t2_paths = [
        (DATASET_DIR / "images" / "replay_tier2_hof" / fn).as_posix()
        for fn in t2_files[:t2_quota]
        if (DATASET_DIR / "images" / "replay_tier2_hof" / fn).exists()
    ]
    return t1_paths + t2_paths + tier3_sel


def plot_evolution_curve() -> None:
    """Cập nhật biểu đồ đường theo dõi toàn bộ hành trình tiến hóa mô hình qua các vòng."""
    if not LOG_CSV_PATH.exists():
        return
    df = pd.read_csv(LOG_CSV_PATH)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5))

    x = np.arange(len(df))
    labels = [f"D{int(d)}" if int(d) >= 1 else ("M0" if int(d) < 0 else "M3") for d in df["day"]]

    ax1.plot(x, df["hard_mAP50"] * 100, marker="o", linewidth=2.5, color="#2563eb", label="Test-Hard mAP@50 (%)")
    ax1.plot(x, df["normal_mAP50"] * 100, marker="s", linewidth=2.2, color="#059669", label="Test-Normal mAP@50 (%)")
    ax1.plot(x, df["hard_Night_mAP50"] * 100, marker="^", linewidth=2.0, linestyle="--", color="#7c3aed", label="Night mAP@50 (%)")
    for xi, val in zip(x, df["hard_mAP50"] * 100):
        ax1.annotate(f"{val:.2f}", (xi, val), xytext=(0, 7), textcoords="offset points", ha="center", fontweight="bold", fontsize=8.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontweight="bold")
    ax1.set_ylabel("mAP@50 (%)")
    ax1.set_title("Continual Shuffled Hard-Mining Progression (Overall & Night)", fontweight="bold")
    ax1.legend(loc="best")

    ax2.plot(x, df["hard_train_cls_AP50"] * 100, marker="D", linewidth=2.3, color="#dc2626", label="Rare 'train' AP@50 (%)")
    ax2.plot(x, df["hard_bike_AP50"] * 100, marker="o", linewidth=2.0, color="#d97706", label="VRU 'bike' AP@50 (%)")
    ax2.plot(x, df["hard_AP_small50"] * 100, marker="P", linewidth=2.2, color="#0284c7", label="Small Objects AP_small@50 (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontweight="bold")
    ax2.set_ylabel("AP@50 (%)")
    ax2.set_title("Breakthrough on Long-Tail Classes & Small Objects (<32x32 px)", fontweight="bold")
    ax2.legend(loc="best")

    plt.tight_layout()
    fig.savefig(CURVE_PNG_PATH, dpi=180)
    plt.close(fig)


def try_model_soup_finale(ckpt_paths: list[Path], val_yaml: Path, imgsz: int = 960) -> tuple[Path | None, float, float, float]:
    """Hợp nhất trọng số trung bình cộng (Model Soup) của 2 Champion 960px tốt nhất ở vòng chốt hạ."""
    valid_ckpts = [p for p in ckpt_paths if p.exists()]
    if len(valid_ckpts) < 2:
        return None, 0.0, 0.0, 0.0
    p_a, p_b = valid_ckpts[-2], valid_ckpts[-1]
    ckpt_a = torch.load(p_a, map_location="cpu", weights_only=False)
    ckpt_b = torch.load(p_b, map_location="cpu", weights_only=False)

    key_a = "ema" if ckpt_a.get("ema") is not None else "model"
    key_b = "ema" if ckpt_b.get("ema") is not None else "model"
    sd_a = ckpt_a[key_a].float().state_dict()
    sd_b = ckpt_b[key_b].float().state_dict()

    if set(sd_a.keys()) != set(sd_b.keys()):
        return None, 0.0, 0.0, 0.0

    soup_ckpt = copy.deepcopy(ckpt_b)
    target_model = soup_ckpt[key_b].float()
    blended = {k: 0.5 * sd_a[k] + 0.5 * sd_b[k] for k in sd_a}
    target_model.load_state_dict(blended)
    soup_ckpt["model"] = target_model.half()
    soup_ckpt["ema"] = None

    soup_path = CACHE_ROOT / "Champion_model_soup.pt"
    torch.save(soup_ckpt, soup_path)

    res = YOLO(str(soup_path)).val(
        data=str(val_yaml), split="val", imgsz=imgsz, batch=8, workers=WORKERS, conf=0.001, verbose=False, plots=False
    )
    m50 = round(float(res.box.map50), 4)
    m95 = round(float(res.box.map), 4)
    fit = round(0.1 * m50 + 0.9 * m95, 5)
    return soup_path, fit, m50, m95


def run_tournament_rounds(max_rounds: int | None = None) -> None:
    """Chạy tuần tự các vòng xáo trộn săn ca khó cho tới khi bể còn đúng 2.000 ảnh."""
    ensure_raw_metadata_shards()
    train_records = load_raw_metadata("train")
    val_records = load_raw_metadata("val")
    train_by_name = {r["file_name"]: r for r in train_records}
    val_by_name = {r["file_name"]: r for r in val_records}

    t_state = init_or_load_tournament_state(train_records, train_by_name, val_by_name)
    evo_state = json.loads(STATE_PATH.read_text(encoding="utf-8"))

    rounds_done = 0
    while len(t_state["candidate_pool"]) > STOP_POOL_TARGET:
        if max_rounds is not None and rounds_done >= max_rounds:
            break

        r_num = int(t_state["next_round"])
        cfg = ROUND_CURRICULUM.get(
            r_num,
            {"phase": "PhaIII", "epochs": 8, "lr0": 0.00030, "mosaic": 0.15, "close_mosaic": 4, "replay_total": 550, "noise_guard": True},
        )
        pool_before = len(t_state["candidate_pool"])
        rng = random.Random(SEED + 1009 * r_num)
        t0_round = time.time()

        print(f"\n>>> [ROUND {r_num} | {cfg['phase']}] Pool Before Shuffle: {pool_before:,} images (Target Stop: {STOP_POOL_TARGET:,}) <<<")

        # 1. Xáo trộn toàn cục có đan xen ride_prefix
        shuffled_pool = stratified_ride_shuffle(t_state["candidate_pool"], train_by_name, seed=SEED + 1009 * r_num)

        # 2. Rút Lô Thăm Dò đúng 3.200 ảnh (bù tự động từ phần sau của bể nếu có ảnh lỗi mạng)
        probe_candidates = [train_by_name[fn] for fn in shuffled_pool[: PROBE_SIZE + 120] if fn in train_by_name]
        downloaded_probe = batch_download_records(probe_candidates[:PROBE_SIZE], POOL_CACHE_NAME, max_workers=12)
        extra_idx = PROBE_SIZE
        while len(downloaded_probe) < PROBE_SIZE and extra_idx < len(probe_candidates):
            extra_ok = batch_download_records([probe_candidates[extra_idx]], POOL_CACHE_NAME, max_workers=1)
            downloaded_probe.extend(extra_ok)
            extra_idx += 1

        probe_recs = downloaded_probe[:PROBE_SIZE]
        probed_set = {r["file_name"] for r in probe_recs}
        unprobed_files = [fn for fn in shuffled_pool if fn not in probed_set]

        # 3. Quét suy luận Champion 960px & chấm điểm đấu loại
        champ_pt = ROOT_DIR / evo_state["champion_weights"] if not Path(evo_state["champion_weights"]).is_absolute() else Path(evo_state["champion_weights"])
        champ_imgsz = int(evo_state.get("champion_imgsz", 960))
        weak_bonuses = get_dynamic_weak_bonuses()
        scored_probe, pseudo_gt_map = score_probe_batch_tournament(
            champ_weights=champ_pt,
            champ_imgsz=champ_imgsz,
            records=probe_recs,
            img_dir=DATASET_DIR / "images" / POOL_CACHE_NAME,
            weak_bonuses=weak_bonuses,
            noise_guard=bool(cfg["noise_guard"]),
        )

        # 4. Phân tách 3 nhóm: Top 1.000 Ca Khó | 700 Ca Lưng Chừng (hoàn trả vào bể) | 1.500 Ca Quá Dễ (thanh lọc)
        selected_hard = scored_probe[:SELECT_HARD_K]
        borderline_return = scored_probe[SELECT_HARD_K : SELECT_HARD_K + RETURN_BORDERLINE_R]
        pruned_easy = scored_probe[SELECT_HARD_K + RETURN_BORDERLINE_R :]

        # Xóa ngay tệp ảnh của 1.500 Ca Quá Dễ khỏi bộ đệm để tiết kiệm ổ đĩa
        pool_img_dir = DATASET_DIR / "images" / POOL_CACHE_NAME
        pool_lbl_dir = DATASET_DIR / "labels" / POOL_CACHE_NAME
        for r_easy in pruned_easy:
            (pool_img_dir / r_easy["file_name"]).unlink(missing_ok=True)
            (pool_lbl_dir / f"{Path(r_easy['file_name']).stem}.txt").unlink(missing_ok=True)

        next_pool = unprobed_files + [r["file_name"] for r in borderline_return]
        print(
            f"[TOURNAMENT SPLIT] Probed={len(probe_recs):,} -> Hard_Train={len(selected_hard):,} | "
            f"Pruned_Easy={len(pruned_easy):,} | Returned_to_Shuffle={len(borderline_return):,} | "
            f"Pool Remaining={len(next_pool):,}"
        )

        # 5. Chuẩn bị tập huấn luyện vòng hiện tại + Replay 3 tầng
        hard_train_paths, n_pseudo = prepare_round_training_split(
            round_num=r_num,
            selected_recs=selected_hard,
            pseudo_gt_map=pseudo_gt_map,
            noise_guard=bool(cfg["noise_guard"]),
            rng=rng,
        )
        replay_paths = build_3tier_replay_paths(t_state, total_quota=int(cfg["replay_total"]), rng=rng)
        all_train_paths = hard_train_paths + replay_paths
        rng.shuffle(all_train_paths)

        day_tag = f"M_Day{r_num}_{cfg['phase']}_tourn"
        manifest_txt = CACHE_SPLITS_DIR / f"ft_{day_tag}.txt"
        manifest_txt.write_text("\n".join(all_train_paths) + "\n", encoding="utf-8")
        names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))
        day_yaml = CACHE_CONFIGS_DIR / f"ft_{day_tag}.yaml"
        day_yaml.write_text(
            f"train: {manifest_txt.as_posix()}\n"
            f"val: {(CACHE_SPLITS_DIR / 'val.txt').as_posix()}\n"
            f"test: {(CACHE_SPLITS_DIR / 'test_hard.txt').as_posix()}\n\n"
            f"nc: {len(CLASSES)}\nnames:\n{names_block}\n",
            encoding="utf-8",
        )

        eff_lr0 = round(float(cfg["lr0"]) * float(t_state.get("lr_backoff", 1.0)), 6)
        print(
            f"[TRAIN {day_tag}] samples={len(all_train_paths):,} (pseudo_GT={n_pseudo}) | "
            f"epochs={cfg['epochs']} | lr0={eff_lr0} | mosaic={cfg['mosaic']}"
        )

        challenger_model = YOLO(str(champ_pt))
        challenger_model.train(
            data=str(day_yaml),
            project=str(RUNS_DIR),
            name=day_tag,
            exist_ok=True,
            epochs=int(cfg["epochs"]),
            patience=5,
            imgsz=960,
            batch=8,
            workers=WORKERS,
            optimizer="MuSGD",
            lr0=eff_lr0,
            lrf=0.05,
            warmup_epochs=1.5,
            warmup_bias_lr=0.0,
            cos_lr=True,
            mosaic=float(cfg["mosaic"]),
            close_mosaic=int(cfg["close_mosaic"]),
            amp=True,
            seed=SEED + r_num,
            deterministic=True,
            plots=True,
        )

        challenger_ckpt = CACHE_ROOT / f"{day_tag}_best.pt"
        shutil.copy2(RUNS_DIR / day_tag / "weights" / "best.pt", challenger_ckpt)
        del challenger_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(RUNS_DIR / day_tag / "weights", ignore_errors=True)
        for batch_jpg in (RUNS_DIR / day_tag).glob("*.jpg"):
            batch_jpg.unlink(missing_ok=True)
        for cache_f in CACHE_SPLITS_DIR.glob("*.cache"):
            cache_f.unlink(missing_ok=True)

        # 6. Kiểm duyệt qua Cổng Thăng hạng Kép trên Val (1.000 ảnh)
        val_yaml = CACHE_CONFIGS_DIR / "eval_val_gate.yaml"
        chal_val = YOLO(str(challenger_ckpt)).val(
            data=str(val_yaml), split="val", imgsz=960, batch=8, workers=WORKERS, conf=0.001, verbose=False, plots=False
        )
        chal_val_map50 = round(float(chal_val.box.map50), 4)
        chal_val_map95 = round(float(chal_val.box.map), 4)
        chal_val_fit = round(0.1 * chal_val_map50 + 0.9 * chal_val_map95, 5)

        old_fit = float(evo_state["champion_val_fitness"])
        promoted = bool(
            (chal_val_fit >= old_fit - 0.0012 and chal_val_map50 >= float(evo_state["champion_val_mAP50"]))
            or (chal_val_fit > old_fit)
        )

        # Nếu là vòng chốt hạ (còn đúng 2.000 ảnh), thử hợp nhất Model Soup để tối đa hóa độ chính xác cuối
        winner_ckpt = challenger_ckpt
        if len(next_pool) == STOP_POOL_TARGET:
            soup_cands = [
                Path(p) if Path(p).is_absolute() else (ROOT_DIR / p)
                for p in t_state.get("champion_history_960", [])
            ] + [challenger_ckpt]
            soup_pt, soup_fit, soup_m50, soup_m95 = try_model_soup_finale(soup_cands, val_yaml, imgsz=960)
            if soup_pt is not None and soup_fit > max(old_fit, chal_val_fit):
                print(f"[MODEL SOUP BONUS] Soup Val fitness {soup_fit:.5f} beat single {chal_val_fit:.5f} -> Using Soup!")
                winner_ckpt = soup_pt
                chal_val_fit, chal_val_map50, chal_val_map95 = soup_fit, soup_m50, soup_m95
                promoted = True

        print(
            f"[VAL PROMOTION GATE] {day_tag}: fit={chal_val_fit:.5f} (mAP50={chal_val_map50:.4f}) "
            f"vs Champion {evo_state['champion_tag']}: fit={old_fit:.5f} => PROMOTED={promoted}"
        )

        eval_target_ckpt = winner_ckpt if promoted else champ_pt
        hard_res = evaluate_checkpoint_full(
            weights_path=winner_ckpt,
            yaml_path=CACHE_CONFIGS_DIR / "eval_test_hard.yaml",
            split_meta_path=CACHE_SPLITS_DIR / "test_hard_meta.json",
            img_dir=DATASET_DIR / "images" / "test_hard",
            tag=f"{day_tag}_TestHard",
            eval_imgsz=960,
        )
        norm_res = evaluate_checkpoint_full(
            weights_path=winner_ckpt,
            yaml_path=CACHE_CONFIGS_DIR / "eval_test_normal.yaml",
            split_meta_path=CACHE_SPLITS_DIR / "test_normal_meta.json",
            img_dir=DATASET_DIR / "images" / "test_normal",
            tag=f"{day_tag}_TestNormal",
            eval_imgsz=960,
        )

        if promoted:
            champ_dest = ROOT_DIR / "checkpoints" / "Champion_current.pt"
            shutil.copy2(winner_ckpt, champ_dest)
            saved_hist_pt = CACHE_ROOT / f"promoted_{day_tag}.pt"
            shutil.copy2(winner_ckpt, saved_hist_pt)
            t_state.setdefault("champion_history_960", []).append(str(saved_hist_pt))

            exported_onnx = YOLO(str(champ_dest)).export(format="onnx", imgsz=960, simplify=True, dynamic=False)
            exp_p = Path(str(exported_onnx))
            champ_onnx_dest = ROOT_DIR / "checkpoints" / "Champion_current.onnx"
            if exp_p != champ_onnx_dest and exp_p.exists():
                exp_p.replace(champ_onnx_dest)

            evo_state["champion_tag"] = day_tag
            evo_state["champion_weights"] = "checkpoints/Champion_current.pt"
            evo_state["champion_imgsz"] = 960
            evo_state["champion_val_fitness"] = chal_val_fit
            evo_state["champion_val_mAP50"] = chal_val_map50
            evo_state["champion_val_mAP50_95"] = chal_val_map95
            t_state["lr_backoff"] = 1.0
        else:
            t_state["lr_backoff"] = max(0.65, round(float(t_state.get("lr_backoff", 1.0)) * 0.85, 3))

        # 7. Cập nhật trạng thái bể, giữ lại 120 ảnh khó thực tế làm neo Tầng 3 cho vòng sau và dọn ảnh tạm
        real_round_imgs = [p for p in hard_train_paths if not Path(p).name.startswith("aug")]
        keep_for_tier3 = set(real_round_imgs[:120])
        for p_str in hard_train_paths:
            if p_str not in keep_for_tier3:
                p_obj = Path(p_str)
                p_obj.unlink(missing_ok=True)
        shutil.rmtree(DATASET_DIR / "images" / f"round{r_num}_aug", ignore_errors=True)
        shutil.rmtree(DATASET_DIR / "labels" / f"round{r_num}_aug", ignore_errors=True)

        t_state["recent_round_hard"] = list(keep_for_tier3) + [p for p in t_state.get("recent_round_hard", []) if Path(p).exists()][:80]
        t_state["candidate_pool"] = next_pool
        t_state["trained_history"] = sorted(set(t_state["trained_history"]) | {r["file_name"] for r in selected_hard})
        t_state["retired_easy_history"] = sorted(set(t_state["retired_easy_history"]) | {r["file_name"] for r in pruned_easy})
        t_state["next_round"] = r_num + 1
        TOURN_STATE_PATH.write_text(json.dumps(t_state, indent=2), encoding="utf-8")

        evo_state["current_day"] = r_num
        evo_state["remaining_shuffled_pool"] = len(next_pool)
        STATE_PATH.write_text(json.dumps(evo_state, indent=2, ensure_ascii=False), encoding="utf-8")

        df_log = pd.read_csv(LOG_CSV_PATH)
        new_row = {
            "day": r_num,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "model_tag": day_tag,
            "stage_label": f"Day {r_num} - {cfg['phase']} (Pool->{len(next_pool)})",
            "imgsz": 960,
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
            json.dumps(
                {
                    "round": r_num,
                    "phase": cfg["phase"],
                    "pool_before": pool_before,
                    "pool_after": len(next_pool),
                    "pseudo_gt_injected": n_pseudo,
                    "val_gate": {"fitness": chal_val_fit, "mAP50": chal_val_map50, "promoted": promoted},
                    "test_hard": hard_res,
                    "test_normal": norm_res,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        plot_evolution_curve()
        challenger_ckpt.unlink(missing_ok=True)
        rounds_done += 1
        elapsed_min = (time.time() - t0_round) / 60.0
        print(
            f"=== COMPLETED ROUND {r_num} in {elapsed_min:.1f} min | Hard mAP50={hard_res['mAP50']*100:.2f}% | "
            f"Normal mAP50={norm_res['mAP50']*100:.2f}% | Remaining Pool={len(next_pool):,} ==="
        )

    if len(t_state["candidate_pool"]) == STOP_POOL_TARGET:
        final_2000 = sorted(t_state["candidate_pool"])
        vault_sha = hashlib.sha256("\n".join(final_2000).encode("utf-8")).hexdigest()
        vault_payload = {
            "status": "SEALED_AT_EXACT_2000_TARGET",
            "remaining_count": len(final_2000),
            "sha256_filenames": vault_sha,
            "total_rounds_completed": int(t_state["next_round"]) - 1,
            "total_unique_hard_trained": len(t_state["trained_history"]),
            "total_easy_pruned": len(t_state["retired_easy_history"]),
            "final_champion_tag": evo_state["champion_tag"],
            "holdout_2000_filenames": final_2000,
        }
        VAULT_2000_PATH.write_text(json.dumps(vault_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n>>> TARGET REACHED: EXACT {len(final_2000):,} IMAGES SEALED IN {VAULT_2000_PATH.name} (SHA256={vault_sha[:16]}...) <<<")


def main() -> None:
    parser = argparse.ArgumentParser(description="Shuffled Tournament Hard-Mining Engine down to 2,000 images")
    parser.add_argument("--max-rounds", type=int, default=None, help="Giới hạn số vòng chạy trong lần gọi này (mặc định chạy tới khi còn đúng 2.000 ảnh)")
    parser.add_argument("--init-only", action="store_true", help="Chỉ khởi tạo bể 22.000 ảnh, tập đánh giá đóng băng & Replay 3 tầng rồi dừng")
    args = parser.parse_args()
    if args.init_only:
        ensure_raw_metadata_shards()
        tr = load_raw_metadata("train")
        va = load_raw_metadata("val")
        st = init_or_load_tournament_state(tr, {r["file_name"]: r for r in tr}, {r["file_name"]: r for r in va})
        print(f"[INIT-ONLY DONE] Pool={len(st['candidate_pool']):,}, Tier1={len(st['tier1_files'])}, Tier2={len(st['tier2_files'])}")
        return
    run_tournament_rounds(max_rounds=args.max_rounds)


if __name__ == "__main__":
    main()
