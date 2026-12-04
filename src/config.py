"""
================================================================================
MODULE CẤU HÌNH TRUNG TÂM (CENTRAL CONFIGURATION) — ĐỀ TÀI M35
================================================================================
Vai trò:
- Tập trung toàn bộ đường dẫn thư mục, hằng số hạt giống ngẫu nhiên (SEED = 42),
  danh sách 10 lớp đối tượng giao thông chuẩn BDD100K, hạn ngạch chia 5 tập dữ liệu
  và bộ siêu tham số huấn luyện cho kiến trúc YOLO26s vào một nơi duy nhất.
- Giúp đảm bảo tính nhất quán tuyệt đối xuyên suốt từ Giai đoạn 1 đến Giai đoạn 5
  (tránh sai lệch đường dẫn hoặc lệch siêu tham số giữa các bước thực nghiệm).
================================================================================
"""
from pathlib import Path

# Thư mục gốc của dự án (tự động suy ra từ vị trí của file src/config.py)
ROOT_DIR = Path(__file__).resolve().parent.parent

# Hệ thống đường dẫn lưu trữ dữ liệu, cấu hình YAML, nhật ký huấn luyện và báo cáo
DATA_DIR = ROOT_DIR / "data"
RAW_META_DIR = DATA_DIR / "raw_meta"               # Chứa các file metadata.jsonl gốc của BDD100K
DATASET_DIR = DATA_DIR / "bdd100k_m35"             # Chứa 12.000 ảnh (.jpg) và nhãn chuẩn YOLO (.txt)
SPLITS_DIR = DATA_DIR / "splits"                   # Chứa các file manifest (.txt) và kiểm toán Zero-Leakage
CONFIGS_DIR = DATA_DIR / "configs"                 # Chứa các file cấu hình .yaml truyền cho Ultralytics YOLO
RUNS_DIR = ROOT_DIR / "runs_m35"                   # Lưu log, biểu đồ quá trình train của từng mô hình
QC_DIR = ROOT_DIR / "artifacts_m35" / "cvat_qc"    # Chứa gói kiểm định nhiễu nhãn chuẩn CVAT 1.1 XML
REPORTS_DIR = ROOT_DIR / "artifacts_m35" / "reports"  # Chứa bảng CSV, JSON kết quả và ảnh biểu đồ tổng kết

# Hạt giống ngẫu nhiên cố định để đảm bảo tính tái lập kết quả 100% (Reproducibility)
SEED = 42

# Kích thước khung hình gốc chuẩn HD của bộ dữ liệu hành trình BDD100K (tỉ lệ 16:9)
ORIG_W, ORIG_H = 1280, 720

# Danh sách 10 lớp đối tượng nhận diện chính thức của BDD100K Object Detection
CLASSES = [
    "person",         # ID 0 - Người đi bộ (Nhóm dễ tổn thương VRU)
    "rider",          # ID 1 - Người điều khiển xe 2 bánh (Nhóm VRU / Lớp hiếm)
    "car",            # ID 2 - Xe ô tô con (Lớp phổ biến nhất)
    "truck",          # ID 3 - Xe tải
    "bus",            # ID 4 - Xe buýt (Lớp ít xuất hiện)
    "train",          # ID 5 - Tàu hỏa / Tàu điện (Lớp cực hiếm trong BDD100K)
    "motor",          # ID 6 - Xe mô tô / Xe máy (Nhóm VRU / Lớp hiếm)
    "bike",           # ID 7 - Xe đạp (Nhóm VRU / Lớp hiếm)
    "traffic light",  # ID 8 - Đèn tín hiệu giao thông (Đa số kích thước rất nhỏ)
    "traffic sign",   # ID 9 - Biển báo giao thông (Đa số kích thước nhỏ)
]

# Bảng ánh xạ nhanh từ tên lớp sang chỉ số ID số nguyên (0..9)
CLASS_TO_ID = {name: idx for idx, name in enumerate(CLASSES)}

# Tập ID thuộc nhóm người tham gia giao thông dễ tổn thương (Vulnerable Road Users - VRU)
VRU_CLASS_IDS = {0, 1, 6, 7}

# Tập ID thuộc nhóm lớp đuôi dài ít xuất hiện (Long-tail Rare Classes)
RARE_CLASS_IDS = {1, 4, 5, 6, 7}

# Ngưỡng diện tích vật thể nhỏ theo chuẩn COCO Benchmark (< 32x32 = 1.024 pixel vuông trên ảnh gốc)
SMALL_AREA_PX = 32.0 * 32.0

# Hạn ngạch phân bổ 5 tập dữ liệu tách biệt hoàn toàn (Tổng cộng = 12.000 ảnh, Zero Data Leakage)
QUOTAS = {
    "train_base": 3500,   # Tập huấn luyện mô hình gốc M0 và trích xuất Replay Buffer
    "mining_pool": 5500,  # Tập dữ liệu chưa từng lộ diện với M0 dùng để dò tìm ca khó
    "val": 1000,          # Tập kiểm định trung gian chọn trọng số best.pt và dừng sớm
    "test_normal": 1000,  # Tập kiểm thử cảnh ban ngày/thời tiết tốt (kiểm tra quên bài cũ)
    "test_hard": 1000,    # Tập kiểm thử cảnh khắc nghiệt (đêm, mưa, vật thể nhỏ, bị che khuất)
}

HARD_TRAIN_QUOTA = 1200   # Số lượng ảnh ca khó sạch tuyển chọn ở Giai đoạn 3
REPLAY_QUOTA = 350        # Số lượng ảnh phát lại từ Train-Base (~30% của 1.200) chống quên bài cũ
CVAT_QC_TOP_K = 200       # Số lượng ảnh nghi vấn lỗi nhãn cao nhất đưa vào gói rà soát CVAT QC

# Cấu hình kiến trúc cố định & thông số phần cứng (Tối ưu cho GPU NVIDIA RTX 2070 8GB VRAM)
PRETRAINED_WEIGHTS = "yolo26s.pt"  # Kiến trúc YOLO26s (Native End-to-End NMS-free, STAL + ProgLoss)
IMGSZ = 640                        # Kích thước ảnh đầu vào chuẩn hóa khi huấn luyện & suy luận
BATCH_SIZE = 16                    # Kích thước lô vừa khít ~4.8GB VRAM với chế độ FP16 AMP
WORKERS = 2                        # Số luồng đọc dữ liệu an toàn trên Windows (tránh tràn Pagefile)

# Siêu tham số Giai đoạn 2: Huấn luyện mô hình gốc Baseline M0
M0_EPOCHS = 25
M0_LR0 = 0.01

# Siêu tham số Giai đoạn 4: Tinh chỉnh có kiểm soát (Fine-Tuning) & Nghiên cứu đối chứng (Ablation)
FT_EPOCHS = 15            # Số vòng lặp tinh chỉnh trên tập ca khó
FT_LR0 = 0.001            # Tốc độ học khởi đầu nhỏ (bằng 1/10 M0) để bảo tồn tri thức nền
FT_LRF = 0.05             # Hệ số giảm tốc độ học cuối chu kỳ theo hàm Cosine
FT_CLOSE_MOSAIC = 8       # Tắt ghép ảnh Mosaic ở 8 epoch cuối để giữ nguyên chi tiết vật thể nhỏ
