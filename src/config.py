"""Central configuration for Pipeline M35: Hard Example Fine-Tuning (BDD100K + YOLO26s)."""
from pathlib import Path

# Đường dẫn dùng chung cho dữ liệu, lượt huấn luyện và kết quả của cả 5 giai đoạn.
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_META_DIR = DATA_DIR / "raw_meta"
DATASET_DIR = DATA_DIR / "bdd100k_m35"
SPLITS_DIR = DATA_DIR / "splits"
CONFIGS_DIR = DATA_DIR / "configs"
RUNS_DIR = ROOT_DIR / "runs_m35"
QC_DIR = ROOT_DIR / "artifacts_m35" / "cvat_qc"
REPORTS_DIR = ROOT_DIR / "artifacts_m35" / "reports"

SEED = 42
ORIG_W, ORIG_H = 1280, 720

# Official 10 BDD100K Object Detection classes
# Vị trí trong danh sách là mã lớp dùng trong nhãn YOLO, metadata và báo cáo.
CLASSES = [
    "person",         # 0 - VRU
    "rider",          # 1 - VRU / Rare
    "car",            # 2
    "truck",          # 3
    "bus",            # 4 - Rare
    "train",          # 5 - Ultra-rare
    "motor",          # 6 - VRU / Rare
    "bike",           # 7 - VRU / Rare
    "traffic light",  # 8 - Small
    "traffic sign",   # 9 - Small
]
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}
# VRU là nhóm người tham gia giao thông dễ bị tổn thương, được ưu tiên khi săn ca khó.
VRU_CLASS_IDS = {0, 1, 6, 7}
RARE_CLASS_IDS = {1, 4, 5, 6, 7}
SMALL_AREA_PX = 32.0 * 32.0  # COCO small object threshold (< 32^2 pixels on 1280x720)

# M35 Dataset Split Quotas (Total = 12,000 images, Zero Data Leakage)
# Hạn ngạch của 5 tập gốc. Các tập fine-tune được tạo tiếp ở giai đoạn 3.
QUOTAS = {
    "train_base": 3500,
    "mining_pool": 5500,
    "val": 1000,
    "test_normal": 1000,
    "test_hard": 1000,
}
HARD_TRAIN_QUOTA = 1200
REPLAY_QUOTA = 350       # ~30% of 1,200 Hard-Train
CVAT_QC_TOP_K = 200      # Top 200 highest suspected noise / error cases audited

# Fixed Architecture & Training Hyperparameters (RTX 2070 8GB VRAM optimized)
PRETRAINED_WEIGHTS = "yolo26s.pt"
IMGSZ = 640
BATCH_SIZE = 16
WORKERS = 2

# Stage 2: Baseline M0
M0_EPOCHS = 25
M0_LR0 = 0.01

# Stage 4: Controlled Fine-Tuning & Ablation
# Fine-tuning bắt đầu từ M0 với tốc độ học ban đầu thấp hơn lượt huấn luyện M0.
FT_EPOCHS = 15
FT_LR0 = 0.001
FT_LRF = 0.05
FT_CLOSE_MOSAIC = 8
