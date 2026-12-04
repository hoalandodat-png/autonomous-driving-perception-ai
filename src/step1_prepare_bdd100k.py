"""
Stage 1: BDD100K (12,000 images) Preprocessing, 5-Way Zero-Leakage Split & Parallel Fetcher.
- Reads official 70k train + 10k val metadata from HuggingFace BDD100K mirror (dronefreak/BDD100K).
- Enforces zero leakage across all 5 splits (and ride_prefix separation between Train-Base & Mining Pool).
- Downloads only the exact 12,000 selected images with JPEG integrity verification & reserve fallback.
- Converts annotations to YOLO 10-class format and writes Ultralytics dataset YAML files.
"""
from __future__ import annotations

import hashlib
import io
import json
import random
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from tqdm import tqdm

from config import (
    CLASSES,
    CLASS_TO_ID,
    CONFIGS_DIR,
    DATASET_DIR,
    ORIG_H,
    ORIG_W,
    QUOTAS,
    RARE_CLASS_IDS,
    RAW_META_DIR,
    SEED,
    SMALL_AREA_PX,
    SPLITS_DIR,
    VRU_CLASS_IDS,
)

HF_BASE_URL = "https://huggingface.co/datasets/dronefreak/BDD100K/resolve/main/data/images_100k/100k"


def load_raw_metadata(split_folder: str) -> list[dict[str, Any]]:
    """Load all shard_*.jsonl files for 'train' or 'val' and deduplicate by file_name."""
    meta_dir = RAW_META_DIR / split_folder
    records: list[dict[str, Any]] = []
    seen_files: set[str] = set()

    # Đọc metadata có sẵn theo từng shard và giữ một bản ghi cho mỗi tên ảnh.
    for jsonl_path in sorted(meta_dir.glob("shard_*.jsonl")):
        shard_name = jsonl_path.stem  # e.g. shard_000
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                fname = item["file_name"]
                if fname in seen_files:
                    continue
                seen_files.add(fname)

                objs = item.get("objects", {})
                bboxes = objs.get("bbox", [])
                cats = objs.get("category", [])
                occluded = objs.get("occluded", [False] * len(bboxes))
                truncated = objs.get("truncated", [False] * len(bboxes))

                valid_boxes = []
                n_small = 0
                n_occ = 0
                n_vru = 0
                class_set = set()

                # Lọc lớp hợp lệ, cắt box theo biên ảnh và đếm vật thể nhỏ, bị che
                # khuất, thuộc nhóm VRU.
                for box, cat, occ, trunc in zip(bboxes, cats, occluded, truncated):
                    if cat not in CLASS_TO_ID:
                        continue
                    x, y, w, h = [float(v) for v in box]
                    # Clip to 1280x720 bounds
                    x1 = max(0.0, min(float(ORIG_W), x))
                    y1 = max(0.0, min(float(ORIG_H), y))
                    x2 = max(0.0, min(float(ORIG_W), x + w))
                    y2 = max(0.0, min(float(ORIG_H), y + h))
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 2.0 or bh < 2.0:
                        continue  # Filter degenerate corrupted ground-truth boxes

                    cid = CLASS_TO_ID[cat]
                    area = bw * bh
                    is_sm = area < SMALL_AREA_PX
                    if is_sm:
                        n_small += 1
                    if occ:
                        n_occ += 1
                    if cid in VRU_CLASS_IDS:
                        n_vru += 1
                    class_set.add(cid)
                    valid_boxes.append({
                        "cid": cid,
                        "bbox_xywh": [x1, y1, bw, bh],
                        "occluded": bool(occ),
                        "truncated": bool(trunc),
                        "small": is_sm,
                    })

                if not valid_boxes:
                    continue  # Keep images with valid ground truth objects

                weather = item.get("weather", "undefined")
                timeofday = item.get("timeofday", "undefined")
                scene = item.get("scene", "undefined")

                is_night = timeofday == "night"
                is_bad_weather = weather in {"rainy", "snowy", "foggy"}
                is_dusk = timeofday == "dawn/dusk"
                has_rare = bool(class_set & RARE_CLASS_IDS)
                has_train_cls = 5 in class_set

                # Difficulty index used to partition Test-Hard vs Test-Normal cleanly
                # Gắn cờ cảnh khó dựa vào ánh sáng, thời tiết và mật độ vật thể nhỏ hoặc
                # bị che.
                env_hard = (
                    is_night
                    or is_bad_weather
                    or (n_small >= 6 and n_occ >= 4)
                    or (is_dusk and (n_small >= 4 or n_occ >= 3))
                )
                is_clean_normal = (
                    not env_hard
                    and timeofday in {"daytime", "undefined"}
                    and weather not in {"rainy", "snowy", "foggy"}
                )

                records.append({
                    "file_name": fname,
                    "ride_prefix": fname.split("-")[0],
                    "orig_split": split_folder,
                    "shard": shard_name,
                    "url": f"{HF_BASE_URL}/{split_folder}/{shard_name}/{fname}",
                    "weather": weather,
                    "timeofday": timeofday,
                    "scene": scene,
                    "boxes": valid_boxes,
                    "classes": sorted(class_set),
                    "n_boxes": len(valid_boxes),
                    "n_small": n_small,
                    "n_occ": n_occ,
                    "n_vru": n_vru,
                    "is_night": is_night,
                    "is_bad_weather": is_bad_weather,
                    "has_rare": has_rare,
                    "has_train_cls": has_train_cls,
                    "env_hard": env_hard,
                    "is_clean_normal": is_clean_normal,
                })
    return records


def select_5_splits(
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    rng: random.Random,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """
    Construct the 5 strict Zero-Leakage splits + small reserve pools in case of download errors.
    - From 10k val: Val (1,000), Test-Normal (1,000), Test-Hard (1,000)
    - From 70k train (grouped by ride_prefix!): Train-Base (3,500), Mining Pool (5,500)
    """
    # Tách Val, Test-Hard và Test-Normal từ tập val BDD100K gốc theo điều kiện cảnh.
    val_pool = list(val_records)
    rng.shuffle(val_pool)

    hard_candidates = [r for r in val_pool if r["env_hard"]]
    normal_candidates = [r for r in val_pool if r["is_clean_normal"] and not r["env_hard"]]
    used_val_names: set[str] = set()

    def take_with_rare_boost(
        cands: list[dict[str, Any]], count: int, max_train_cls: int = 5
    ) -> list[dict[str, Any]]:
        chosen = []
        # Seed a few ultra-rare class 5 ('train') images first if available so every eval split covers 10 classes
        train_cands = [r for r in cands if r["has_train_cls"] and r["file_name"] not in used_val_names]
        for r in train_cands[:max_train_cls]:
            chosen.append(r)
            used_val_names.add(r["file_name"])
        for r in cands:
            if len(chosen) >= count:
                break
            if r["file_name"] not in used_val_names:
                chosen.append(r)
                used_val_names.add(r["file_name"])
        return chosen

    # 1. Test-Hard (1,000) + 50 reserve
    test_hard = take_with_rare_boost(hard_candidates, QUOTAS["test_hard"], max_train_cls=4)
    # 2. Test-Normal (1,000) + 50 reserve
    test_normal = take_with_rare_boost(normal_candidates, QUOTAS["test_normal"], max_train_cls=4)
    # 3. Val (1,000): Stratified Hard + Normal (with remaining val_pool fallback to hit exact 1,000)
    val_hard_half = take_with_rare_boost(hard_candidates, QUOTAS["val"] // 2, max_train_cls=3)
    val_rem_pool = normal_candidates + [r for r in val_pool if r["file_name"] not in used_val_names]
    val_norm_half = take_with_rare_boost(val_rem_pool, QUOTAS["val"] - len(val_hard_half), max_train_cls=3)
    val_split = val_hard_half + val_norm_half
    rng.shuffle(val_split)

    # Reserves from remaining val_pool
    rem_hard_val = [r for r in hard_candidates if r["file_name"] not in used_val_names][:300]
    for r in rem_hard_val:
        used_val_names.add(r["file_name"])
    rem_norm_val = [r for r in normal_candidates if r["file_name"] not in used_val_names][:300]
    for r in rem_norm_val:
        used_val_names.add(r["file_name"])
    rem_any_val = [r for r in val_pool if r["file_name"] not in used_val_names][:300]

    # Now partition 70k train by ride_prefix to guarantee ZERO ride leakage between Train-Base and Mining Pool!
    # Chia Train-Base và Mining Pool theo tiền tố tên ảnh để hai tập dùng nhóm khác
    # nhau.
    prefix_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_records:
        prefix_groups[r["ride_prefix"]].append(r)

    prefixes = list(prefix_groups.keys())
    rng.shuffle(prefixes)

    # Allocate ~40% of prefixes to Train-Base candidate pool, ~60% to Mining Pool candidate pool
    cut = int(len(prefixes) * 0.40)
    base_prefixes = set(prefixes[:cut])
    pool_prefixes = set(prefixes[cut:])

    base_cands = [r for p in base_prefixes for r in prefix_groups[p]]
    pool_cands = [r for p in pool_prefixes for r in prefix_groups[p]]
    rng.shuffle(base_cands)
    rng.shuffle(pool_cands)

    # Train-Base (3,500): Natural distribution (ensure ultra-rare class 'train' has ~10 instances so M0 learns all 10 classes)
    used_train_names: set[str] = set()
    train_base: list[dict[str, Any]] = []
    for r in [x for x in base_cands if x["has_train_cls"]][:12]:
        train_base.append(r)
        used_train_names.add(r["file_name"])
    for r in base_cands:
        if len(train_base) >= QUOTAS["train_base"]:
            break
        if r["file_name"] not in used_train_names:
            train_base.append(r)
            used_train_names.add(r["file_name"])
    base_reserve = [r for r in base_cands if r["file_name"] not in used_train_names][:400]

    # Mining Pool (5,500): Rich pool unseen by M0 (natural + enriched hard cases from pool_cands)
    mining_pool: list[dict[str, Any]] = []
    # Enrich hard scenes (night, bad weather, VRU, small/occluded) to ~55% of Mining Pool as specified in diagram ("giàu ca khó")
    # Dành chỉ tiêu ưu tiên cho ảnh cảnh khó hoặc có lớp hiếm trong Mining Pool.
    pool_hard = [r for r in pool_cands if r["env_hard"] or r["has_rare"]]
    pool_rest = [r for r in pool_cands if not (r["env_hard"] or r["has_rare"])]
    target_pool_hard = int(QUOTAS["mining_pool"] * 0.55)

    for r in pool_hard[:target_pool_hard]:
        mining_pool.append(r)
        used_train_names.add(r["file_name"])
    for r in pool_rest + pool_hard[target_pool_hard:]:
        if len(mining_pool) >= QUOTAS["mining_pool"]:
            break
        if r["file_name"] not in used_train_names:
            mining_pool.append(r)
            used_train_names.add(r["file_name"])
    rng.shuffle(mining_pool)
    pool_reserve = [r for r in pool_cands if r["file_name"] not in used_train_names][:500]

    splits = {
        "train_base": train_base,
        "mining_pool": mining_pool,
        "val": val_split,
        "test_normal": test_normal,
        "test_hard": test_hard,
    }
    reserves = {
        "train_base": base_reserve,
        "mining_pool": pool_reserve,
        "val": rem_any_val,
        "test_normal": rem_norm_val,
        "test_hard": rem_hard_val,
    }
    return splits, reserves


_TLS_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_TLS_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
        sess.mount("https://", adapter)
        sess.headers.update({"User-Agent": "M35-BDD100K-Research/1.0", "Connection": "keep-alive"})
        _TLS_LOCAL.session = sess
    return sess


def download_and_verify_one(rec: dict[str, Any], img_dir: Path, lbl_dir: Path) -> bool:
    """Download single JPG over persistent HTTP Keep-Alive session, verify dimensions, and write YOLO txt."""
    img_path = img_dir / rec["file_name"]
    lbl_path = lbl_dir / (Path(rec["file_name"]).stem + ".txt")

    w, h = ORIG_W, ORIG_H
    if img_path.exists() and img_path.stat().st_size > 1000:
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            img_path.unlink(missing_ok=True)

    # Tải ảnh chưa có, kiểm tra dữ liệu ảnh và thử lại khi kết nối thất bại.
    if not img_path.exists():
        sess = _get_session()
        for attempt in range(12):
            try:
                resp = sess.get(rec["url"], timeout=25)
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", 35))
                    time.sleep(min(65.0, max(25.0, retry_after)) + random.uniform(0.5, 3.0))
                    continue
                resp.raise_for_status()
                raw_bytes = resp.content
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.verify()
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    w, h = im.size
                img_path.write_bytes(raw_bytes)
                break
            except Exception:
                _TLS_LOCAL.session = None
                sess = _get_session()
                if attempt == 11:
                    return False
                time.sleep(min(20.0, 1.5 * (attempt + 1)) + random.uniform(0.2, 1.0))

    # Write YOLO label file: <cid> <cx> <cy> <bw> <bh> normalized to [0, 1]
    lines = []
    for b in rec["boxes"]:
        x1, y1, bw, bh = b["bbox_xywh"]
        cx = max(0.0, min(1.0, (x1 + bw / 2.0) / w))
        cy = max(0.0, min(1.0, (y1 + bh / 2.0) / h))
        nw = max(1e-5, min(1.0, bw / w))
        nh = max(1e-5, min(1.0, bh / h))
        lines.append(f"{b['cid']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    # Lưu mã lớp, tâm, chiều rộng và chiều cao của box ở tọa độ chuẩn hóa cho YOLO.
    lbl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def materialize_split(
    split_name: str,
    records: list[dict[str, Any]],
    reserve: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Download & verify all images in split, substituting from reserve if any network error occurs."""
    img_dir = DATASET_DIR / "images" / split_name
    lbl_dir = DATASET_DIR / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    final_records: list[dict[str, Any]] = []
    failed_count = 0

    with ThreadPoolExecutor(max_workers=10) as ex:
        fut_to_rec = {ex.submit(download_and_verify_one, r, img_dir, lbl_dir): r for r in records}
        for fut in tqdm(as_completed(fut_to_rec), total=len(records), desc=f"Downloading {split_name}"):
            rec = fut_to_rec[fut]
            if fut.result():
                final_records.append(rec)
            else:
                failed_count += 1

    # Top up from reserve if needed so exact quota is met
    # Dùng ảnh dự phòng để bù những ảnh tải thất bại khi còn ứng viên.
    res_idx = 0
    while len(final_records) < len(records) and res_idx < len(reserve):
        cand = reserve[res_idx]
        res_idx += 1
        if download_and_verify_one(cand, img_dir, lbl_dir):
            final_records.append(cand)

    final_records.sort(key=lambda r: r["file_name"])
    print(f"[{split_name}] Ready: {len(final_records)} images (network fallbacks used: {failed_count})")
    return final_records


def run_zero_leakage_audit(splits: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Mathematically verify Zero Data Leakage across all 5 splits and generate SHA256 manifest hashes."""
    # So tên ảnh giữa 5 tập. So tiền tố riêng giữa Train-Base và Mining Pool.
    names_map = {k: {r["file_name"] for r in v} for k, v in splits.items()}
    keys = list(names_map.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            inter = names_map[keys[i]] & names_map[keys[j]]
            assert len(inter) == 0, f"DATA LEAKAGE DETECTED between {keys[i]} and {keys[j]}: {len(inter)} files!"

    # Also verify ride_prefix disjointness between train_base and mining_pool
    base_prefixes = {r["ride_prefix"] for r in splits["train_base"]}
    pool_prefixes = {r["ride_prefix"] for r in splits["mining_pool"]}
    assert len(base_prefixes & pool_prefixes) == 0, "Ride prefix leakage between train_base and mining_pool!"

    audit_summary: dict[str, Any] = {"zero_leakage_verified": True, "total_images": 0, "splits": {}}
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    for k, recs in splits.items():
        manifest_lines = [str((DATASET_DIR / "images" / k / r["file_name"]).as_posix()) for r in recs]
        txt_path = SPLITS_DIR / f"{k}.txt"
        txt_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

        meta_path = SPLITS_DIR / f"{k}_meta.json"
        meta_path.write_text(json.dumps(recs, indent=2), encoding="utf-8")

        sha256_hash = hashlib.sha256("\n".join(sorted(r["file_name"] for r in recs)).encode("utf-8")).hexdigest()
        cls_counts = Counter(b["cid"] for r in recs for b in r["boxes"])

        audit_summary["total_images"] += len(recs)
        audit_summary["splits"][k] = {
            "count": len(recs),
            "sha256_filenames": sha256_hash,
            "night_pct": round(100.0 * sum(r["is_night"] for r in recs) / len(recs), 2),
            "bad_weather_pct": round(100.0 * sum(r["is_bad_weather"] for r in recs) / len(recs), 2),
            "avg_small_boxes": round(sum(r["n_small"] for r in recs) / len(recs), 2),
            "class_box_counts": {CLASSES[cid]: cls_counts.get(cid, 0) for cid in range(len(CLASSES))},
        }

    audit_path = SPLITS_DIR / "zero_leakage_audit.json"
    audit_path.write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit_summary


def write_base_yaml_configs() -> None:
    """Create Ultralytics dataset YAML files for Baseline M0 and Test evaluations."""
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    names_block = "\n".join(f"  {i}: {name}" for i, name in enumerate(CLASSES))

    # Nối manifest với Ultralytics. M0 chọn checkpoint theo Val, còn đánh giá dùng
    # Test-Hard và Test-Normal.
    yaml_templates = {
        "m0_baseline.yaml": ("train_base.txt", "val.txt", "test_hard.txt"),
        "eval_test_hard.yaml": ("train_base.txt", "test_hard.txt", "test_hard.txt"),
        "eval_test_normal.yaml": ("train_base.txt", "test_normal.txt", "test_normal.txt"),
    }
    for fname, (tr_txt, val_txt, te_txt) in yaml_templates.items():
        content = (
            f"# Auto-generated M35 Dataset Config ({fname})\n"
            f"train: {(SPLITS_DIR / tr_txt).as_posix()}\n"
            f"val: {(SPLITS_DIR / val_txt).as_posix()}\n"
            f"test: {(SPLITS_DIR / te_txt).as_posix()}\n\n"
            f"nc: {len(CLASSES)}\n"
            f"names:\n{names_block}\n"
        )
        (CONFIGS_DIR / fname).write_text(content, encoding="utf-8")


def main() -> None:
    rng = random.Random(SEED)
    print("=== Stage 1: Loading BDD100K 70k Train + 10k Val Metadata ===")
    train_records = load_raw_metadata("train")
    val_records = load_raw_metadata("val")
    print(f"Loaded valid annotated images -> Train: {len(train_records):,} | Val: {len(val_records):,}")

    splits, reserves = select_5_splits(train_records, val_records, rng)
    final_splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in ["train_base", "mining_pool", "val", "test_normal", "test_hard"]:
        final_splits[split_name] = materialize_split(split_name, splits[split_name], reserves[split_name])

    audit = run_zero_leakage_audit(final_splits)
    write_base_yaml_configs()
    print("=== ZERO LEAKAGE AUDIT PASSED ===")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
