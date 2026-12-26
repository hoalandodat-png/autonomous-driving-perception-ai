"""
Ứng dụng Trình diễn & Thực nghiệm 5 Bước — Hệ thống Nhận thức Thị giác Giao thông cho Xe Tự Hành
(YOLO26m-v2 + Horizon-Band SAHI & Class-Aware WBF · Full-HD 1280px · 81.50% All-Scale / 86.30% ADAS / 88.68% KITTI · Python & Java ONNX).
Tuân thủ kiến trúc Streamlit 1.68+ (native containers, segmented navigation, accessible alt descriptions).
"""
from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = Path(os.environ.get("M35_DATA_DIR", str(ROOT_DIR / "data" / "bdd100k_m35")))
SPLITS_DIR = ROOT_DIR / "data" / "splits"
REPORTS_DIR = ROOT_DIR / "artifacts_m35" / "reports"
QC_DIR = ROOT_DIR / "artifacts_m35" / "cvat_qc"
CKPT_DIR = ROOT_DIR / "checkpoints"

CLASSES = [
    "person", "rider", "car", "truck", "bus",
    "train", "motor", "bike", "traffic light", "traffic sign",
]

st.set_page_config(
    page_title="Hệ thống Nhận thức Thị giác Giao thông cho Xe Tự Hành",
    page_icon=":material/directions_car:",
    layout="wide",
)


@st.cache_resource(max_entries=4)
def load_yolo_model(ckpt_path: str) -> YOLO:
    """Nạp trọng số mô hình YOLO vào bộ nhớ đệm tài nguyên (chỉ nạp 1 lần, không nạp lại khi đổi ảnh)."""
    return YOLO(ckpt_path)


@st.cache_data
def load_json_cached(path_str: str) -> dict[str, Any] | list[Any]:
    """Đọc và lưu đệm nội dung tệp JSON kết quả đánh giá để tăng tốc độ chuyển đổi giao diện."""
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


@st.cache_data
def load_ablation_csv(path_str: str) -> pd.DataFrame:
    """Đọc bảng kết quả thực nghiệm đối chứng CSV vào DataFrame có lưu đệm."""
    return pd.read_csv(path_str)


@st.cache_data
def analyze_image_folder_sample(folder_str: str, limit: int = 80) -> pd.DataFrame:
    """
    Quét mẫu các tệp ảnh trong thư mục được chọn, tính toán độ sáng trung bình (Grayscale Mean)
    và độ sắc nét bằng phương sai toán tử đạo hàm bậc hai Laplacian để phân loại ảnh sạch / mờ / tối.
    """
    folder = Path(folder_str)
    rows = []
    for p in sorted(folder.glob("*.jpg"))[:limit]:
        try:
            raw = np.fromfile(str(p), dtype=np.uint8)
            im = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if im is None:
                rows.append({"Tên tệp": p.name, "Kích thước": "Lỗi đọc", "Độ sáng TB": 0.0, "Độ nét (Laplacian)": 0.0, "Phân loại lọc": "Ảnh hỏng (Loại bỏ)"})
                continue
            h, w = im.shape[:2]
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            brightness = float(gray.mean())
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            if w < 200 or h < 200 or sharpness < 15.0:
                status = "Mờ / Độ phân giải thấp (Cảnh báo)"
            elif brightness < 55.0:
                status = "Hợp lệ — Ca khó (Ban đêm / Thiếu sáng)"
            else:
                status = "Hợp lệ — Ảnh chuẩn"
            rows.append({
                "Tên tệp": p.name,
                "Kích thước": f"{w}x{h}",
                "Độ sáng TB": round(brightness, 1),
                "Độ nét (Laplacian)": round(sharpness, 1),
                "Phân loại lọc": status,
            })
        except Exception:
            rows.append({"Tên tệp": p.name, "Kích thước": "Lỗi", "Độ sáng TB": 0.0, "Độ nét (Laplacian)": 0.0, "Phân loại lọc": "Ảnh hỏng (Loại bỏ)"})
    return pd.DataFrame(rows)


def analyze_uploaded_bytes(name: str, data: bytes) -> tuple[dict[str, Any], np.ndarray | None]:
    """
    Kiểm tra trực tiếp luồng byte của tệp ảnh do người dùng kéo-thả lên trình duyệt:
    - Giải mã ảnh qua bộ đệm bộ nhớ (không cần ghi tạm ra ổ cứng).
    - Đánh giá kích thước, dung lượng, độ sáng và độ nét để kết luận tệp Đạt hay Cảnh báo/Loại bỏ.
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if im is None:
        return {
            "Tên tệp": name,
            "Kích thước": "Không hợp lệ",
            "Dung lượng (KB)": round(len(data) / 1024, 1),
            "Độ sáng TB": 0.0,
            "Độ nét": 0.0,
            "Kết quả lọc": "Loại bỏ (File ảnh lỗi)",
        }, None
    h, w = im.shape[:2]
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if sharpness < 18.0:
        verdict = "Cảnh báo (Ảnh bị nhòe/mờ)"
    elif brightness < 55.0:
        verdict = "Đạt — Nhóm ca khó (Thiếu sáng/Ban đêm)"
    else:
        verdict = "Đạt — Ảnh rõ nét tiêu chuẩn"
    return {
        "Tên tệp": name,
        "Kích thước": f"{w}x{h}",
        "Dung lượng (KB)": round(len(data) / 1024, 1),
        "Độ sáng TB": round(brightness, 1),
        "Độ nét": round(sharpness, 1),
        "Kết quả lọc": verdict,
    }, im


st.title("Nghiên cứu Hệ thống Nhận thức Thị giác Giao thông cho Xe Tự Hành", anchor=False)
st.caption("Visual Traffic Perception System for Autonomous Driving · Đỉnh hiệu năng 81.50% All-Scale (77.73% Hard) · 86.30% / 84.10% Vùng ADAS · 88.68% KITTI (YOLO26m-v2 + Horizon-SAHI & WBF 1280px · Python & Java ONNX)")

STEPS = [
    "Bước 1: Lọc ảnh từ tệp",
    "Bước 2: Đánh giá & Tìm điểm yếu",
    "Bước 3: Tối ưu & Giải pháp",
    "Bước 4: Demo Trước vs Sau",
    "Bước 5: Mở rộng (ONNX, Video & .pt)",
]

active_step = st.segmented_control(
    "Chọn giai đoạn trình diễn",
    STEPS,
    default=STEPS[0],
    selection_mode="single",
    key="nav_step",
)
if active_step is None:
    active_step = STEPS[0]

st.divider()

# ==============================================================================
# BƯỚC 1: LỌC ẢNH TỪ TỆP DỮ LIỆU
# ==============================================================================
if active_step == STEPS[0]:
    st.header("Bước 1: Lọc ảnh sạch từ tệp & thiết lập 5 tập không rò rỉ", anchor=False)

    audit_file = SPLITS_DIR / "zero_leakage_audit.json"
    if audit_file.exists():
        audit = load_json_cached(str(audit_file))
        with st.container(horizontal=True):
            st.metric("Tổng nhãn gốc quét lọc", "80.000 ảnh", "70k train + 10k val", border=True)
            st.metric("Bộ dữ liệu sạch tuyển chọn", f"{audit['total_images']:,} ảnh", "Đạt 100% kiểm tra JPEG", border=True)
            st.metric("Rò rỉ dữ liệu giữa 5 tập", "0 ảnh trùng", "Khử trùng theo ride_prefix", border=True)
            st.metric("Số lớp vật thể chuẩn hóa", "10 class", "Loại bỏ toàn bộ box < 2px", border=True)

        split_rows = []
        role_map = {
            "train_base": "Huấn luyện mô hình gốc M0 & trích xuất Replay",
            "mining_pool": "Kho ảnh chưa lộ diện để săn ca khó (Hard Mining)",
            "val": "Kiểm định trung gian chọn best.pt (50% Thường + 50% Khó)",
            "test_normal": "Đo lường chống quên bài cũ trên cảnh ban ngày",
            "test_hard": "Đo lường năng lực thực chiến: Đêm, Mưa, Nhỏ, Bị khuất",
        }
        for s_name, s_info in audit["splits"].items():
            split_rows.append({
                "Tập dữ liệu": s_name,
                "Số lượng ảnh": s_info["count"],
                "Tỉ lệ ban đêm (%)": s_info["night_pct"],
                "Thời tiết xấu (%)": s_info["bad_weather_pct"],
                "Số vật thể nhỏ TB / ảnh": s_info["avg_small_boxes"],
                "Vai trò trong đề tài": role_map.get(s_name, ""),
                "Mã kiểm toán SHA256 (rút gọn)": s_info["sha256_filenames"][:16] + "...",
            })
        with st.container(border=True):
            st.subheader("Bảng phân bổ 5 tập dữ liệu sau khi lọc chuẩn hóa", anchor=False)
            st.dataframe(
                pd.DataFrame(split_rows),
                hide_index=True,
                alt="Bảng thống kê 5 tập dữ liệu tổng cộng 12.000 ảnh BDD100K không trùng lặp",
            )

    col_f1, col_f2 = st.columns([1.1, 1.0])
    with col_f1:
        with st.container(border=True):
            st.subheader("Công cụ lọc trực tiếp tệp ảnh tải lên từ máy", anchor=False)
            uploaded_imgs = st.file_uploader(
                "Chọn một hoặc nhiều tệp ảnh (.jpg, .png) để kiểm tra chất lượng tự động",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                key="step1_uploader",
            )
            if uploaded_imgs:
                up_records = []
                valid_previews = []
                for uf in uploaded_imgs:
                    rec, im_bgr = analyze_uploaded_bytes(uf.name, uf.getvalue())
                    up_records.append(rec)
                    if im_bgr is not None:
                        valid_previews.append((uf.name, rec["Kết quả lọc"], cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)))
                st.dataframe(
                    pd.DataFrame(up_records),
                    hide_index=True,
                    alt="Kết quả kiểm tra độ sáng, độ nét và tính toàn vẹn của các tệp ảnh vừa tải lên",
                )
                if valid_previews:
                    p_cols = st.columns(min(3, len(valid_previews)))
                    for idx, (fname, verd, rgb) in enumerate(valid_previews[:3]):
                        p_cols[idx].image(rgb, caption=f"{fname} ({verd})", alt=f"Ảnh kiểm tra đầu vào {fname}", width="stretch")
            else:
                st.info(
                    "Kéo thả các tệp ảnh giao thông bất kỳ vào khung trên để hệ thống tự động đo độ sáng, độ mờ (Laplacian) và phân loại ảnh hợp lệ / ca khó / ảnh hỏng.",
                    title="Hướng dẫn thử nghiệm lọc tệp trực tiếp",
                    icon=":material/upload_file:",
                )

    with col_f2:
        with st.container(border=True):
            st.subheader("Quét kiểm tra mẫu từ thư mục dữ liệu trên ổ đĩa", anchor=False)
            folder_choice = st.selectbox(
                "Chọn phân vùng tệp dữ liệu trong dự án để quét nhanh",
                ["test_hard", "test_normal", "mining_pool", "train_base"],
                key="step1_folder_scan",
            )
            target_dir = DATASET_DIR / "images" / folder_choice
            if target_dir.exists() and any(target_dir.glob("*.jpg")):
                sample_df = analyze_image_folder_sample(str(target_dir), limit=60)
                st.dataframe(
                    sample_df,
                    height=290,
                    hide_index=True,
                    alt=f"Bảng quét chất lượng 60 tệp ảnh đầu tiên trong thư mục {folder_choice}",
                )
            else:
                st.info(
                    "Kho ảnh dữ liệu thô đang được tách biệt lưu trữ bên ngoài dự án để giữ kho mã nguồn gọn nhẹ. "
                    "Bạn có thể kéo-thả tệp ảnh bất kỳ vào khung bên trái để kiểm tra trực tiếp, hoặc trỏ biến môi trường `M35_DATA_DIR` tới thư mục chứa ảnh khi cần quét hàng loạt.",
                    title="Chế độ dự án tinh gọn (Không lưu ảnh dữ liệu trong dự án)",
                    icon=":material/cloud_done:",
                )

# ==============================================================================
# BƯỚC 2: HUẤN LUYỆN MÔ HÌNH GỐC M0, ĐÁNH GIÁ & TÌM ĐIỂM YẾU
# ==============================================================================
elif active_step == STEPS[1]:
    st.header("Bước 2: Đánh giá mô hình gốc M0 & chẩn đoán điểm yếu, ca khó ít xuất hiện", anchor=False)

    eval_file = REPORTS_DIR / "final_m35_evaluation.json"
    mining_file = REPORTS_DIR / "stage3_mining_summary.json"
    if eval_file.exists():
        payload = load_json_cached(str(eval_file))
        m0_h = payload["models"]["M0_Baseline"]["test_hard"]
        m0_n = payload["models"]["M0_Baseline"]["test_normal"]

        with st.container(horizontal=True):
            st.metric("M0 trên ảnh thường (Test-Normal mAP@50)", f"{m0_n['mAP50']*100:.2f}%", "Mốc tham chiếu ban ngày", border=True)
            st.metric("M0 trên cảnh khó (Test-Hard mAP@50)", f"{m0_h['mAP50']*100:.2f}%", f"{(m0_h['mAP50']-m0_n['mAP50'])*100:.2f}% tụt hiệu năng", border=True)
            st.metric("Điểm vật thể nhỏ (<32x32 px AP@50-95)", f"{m0_h['AP_small_50_95']*100:.2f}%", "Điểm nghẽn nghiêm trọng nhất", border=True)
            st.metric("Số vật thể bị M0 bỏ sót trên Test-Hard", f"{m0_h['operational_conf025']['FN']:,} ca", "Tại ngưỡng vận hành conf=0.25", border=True)

        st.warning(
            "Từ kết quả đo lường M0 trên 2.000 ảnh kiểm thử độc lập, hệ thống xác định rõ 3 nhóm điểm yếu cốt lõi cần khắc phục: "
            "(1) Sụt giảm mạnh -5.76% mAP@50 khi gặp trời tối, mưa sương và che khuất; "
            "(2) Các class ít xuất hiện trong tập train (train, motor, bike, rider, bus) có AP thấp hơn hẳn xe hơi (car đạt 70.9% nhưng motor chỉ đạt 29.5%, train = 0%); "
            "(3) Vật thể kích thước nhỏ (<32x32 px) chỉ đạt 9.30% mAP@50-95 so với 47.0% ở vật thể lớn.",
            title="Kết luận chẩn đoán 3 điểm yếu lớn nhất của mô hình gốc M0",
            icon=":material/warning:",
        )

        diag_chart = REPORTS_DIR / "m0_weakness_diagnosis.png"
        if diag_chart.exists():
            with st.container(border=True):
                st.subheader("Biểu đồ chẩn đoán điểm yếu theo từng lớp vật thể & kích thước của M0", anchor=False)
                st.image(
                    str(diag_chart),
                    alt="Biểu đồ cho thấy các lớp hiếm như train, motor, bike và nhóm vật thể nhỏ dưới 32x32 pixel có độ chính xác thấp nhất trên mô hình gốc M0",
                    width="stretch",
                )

        c_w1, c_w2 = st.columns([1.05, 1.0])
        with c_w1:
            with st.container(border=True):
                st.subheader("Bảng xếp hạng các lớp từ yếu nhất đến mạnh nhất trên M0", anchor=False)
                audit = load_json_cached(str(SPLITS_DIR / "zero_leakage_audit.json"))
                tr_cnt = audit["splits"]["train_base"]["class_box_counts"]
                cls_rows = []
                for cname, ap50 in sorted(m0_h["per_class_AP50"].items(), key=lambda x: x[1]):
                    ap95 = m0_h["per_class_AP50_95"].get(cname, 0.0)
                    cnt = tr_cnt.get(cname, 0)
                    cls_rows.append({
                        "Lớp vật thể (Class)": cname,
                        "Số mẫu trong Train-Base": cnt,
                        "Test-Hard AP@50 (%)": round(ap50 * 100, 2),
                        "Test-Hard AP@50-95 (%)": round(ap95 * 100, 2),
                        "Mức độ ưu tiên cứu": "Rất cao (Class hiếm / VRU)" if ap50 < 0.42 else ("Trung bình (Vật thể nhỏ)" if ap50 < 0.55 else "Ổn định"),
                    })
                st.dataframe(
                    pd.DataFrame(cls_rows),
                    hide_index=True,
                    alt="Bảng xếp hạng độ chính xác 10 lớp trên Test-Hard của M0, thấp nhất là train, motor, bike và rider",
                )

        with c_w2:
            with st.container(border=True):
                st.subheader("Săn ca khó tự động trên 5.500 ảnh & lọc nhiễu nhãn gốc", anchor=False)
                if mining_file.exists():
                    ms = load_json_cached(str(mining_file))
                    st.markdown(
                        f"- **Điểm độ khó trung bình toàn Pool (5.500 ảnh)**: `{ms['avg_hardness_pool']:.4f}`\n"
                        f"- **Điểm độ khó trung bình 1.200 ca khó tuyển chọn**: `{ms['avg_hardness_selected_1200']:.4f}` *(tăng +80% mật độ lỗi)*\n"
                        f"- **Cơ cấu phân tầng 1.200 ca khó**: `360 Đêm (30%)` · `240 Thời tiết xấu (20%)` · `360 VRU/Hiếm (30%)` · `240 Nhỏ & Khuất (20%)`\n"
                        f"- **Kiểm định nhiễu nhãn (CVAT Top 200)**: Phát hiện & khôi phục `{ms['qc_report']['repaired_missing_gt_boxes']}` vật thể thật bị bộ dữ liệu gốc bỏ quên gán nhãn."
                    )
                qc_grid = QC_DIR / "qc_top_suspected_noise_grid.jpg"
                if qc_grid.exists():
                    st.image(
                        str(qc_grid),
                        caption="Hộp xanh: Nhãn gốc BDD100K | Hộp đỏ: Vật thể thật bị thiếu nhãn gốc được M0 phát hiện với độ tự tin >80%",
                        alt="Lưới 9 ảnh minh họa các vật thể giao thông bị thiếu nhãn trong BDD100K gốc được khâu QC phát hiện",
                        width="stretch",
                    )

# ==============================================================================
# BƯỚC 3: TỐI ƯU MÔ HÌNH TỪ ĐIỂM YẾU & HỆ THỐNG GIẢI PHÁP KHẮC PHỤC
# ==============================================================================
elif active_step == STEPS[2]:
    st.header("Bước 3: Hệ thống giải pháp tối ưu đánh trúng điểm yếu & kết quả thực nghiệm", anchor=False)

    col_s1, col_s2, col_s3 = st.columns(3, border=True)
    with col_s1:
        st.markdown("**Giải pháp 1: Hard Mining phân tầng + QC nhãn (`M1`)**")
        st.caption("Khắc phục thiếu hụt ca khó & lỗi nhãn gốc")
        st.markdown(
            "Dùng công thức `Hardness Score` ưu tiên trọng số cao (`2.5x`) cho ca bỏ sót VRU/vật thể nhỏ, chặn trần điểm FP để tránh bẫy nhiễu nhãn, lọc ra đúng 1.200 ca khó nhất đưa vào huấn luyện tinh chỉnh."
        )
    with col_s2:
        st.markdown("**Giải pháp 2: Experience Replay 30% + Warmup êm (`M2`)**")
        st.caption("Khắc phục hiện tượng quên bài cũ (Catastrophic Forgetting)")
        st.markdown(
            "Trộn thêm 350 ảnh đại diện từ `Train-Base` (~30%), khóa `optimizer='MuSGD'`, `lr0=0.001`, đặt `warmup_bias_lr=0.0` và tắt Mosaic ở 8 epoch cuối để bảo vệ chi tiết vật thể nhỏ và giữ vững điểm ảnh thường."
        )
    with col_s3:
        st.markdown("**Giải pháp 3: Tăng cường tổng hợp cho class hiếm (`M3`)**")
        st.caption("Khắc phục điểm thấp ở VRU hiếm trong mưa/đêm")
        st.markdown(
            "Áp dụng biến đổi Albumentations có mục tiêu (mưa, sương mù, giảm sáng nhẹ) riêng trên 240 ảnh chứa `bike`, `motor`, `rider`, `person` để bù đắp triệt để vùng đuôi dài ít xuất hiện."
        )

    csv_file = REPORTS_DIR / "final_ablation_metrics.csv"
    if csv_file.exists():
        df = load_ablation_csv(str(csv_file))
        with st.container(border=True):
            st.subheader("Bảng đối chiếu kết quả 6 mô hình thực nghiệm (Ablation Study)", anchor=False)
            disp_df = pd.DataFrame({
                "Mô hình": df["Model"],
                "Test-Hard mAP@50 (%)": (df["Hard_mAP50"] * 100).round(2),
                "Test-Hard mAP@50-95 (%)": (df["Hard_mAP50_95"] * 100).round(2),
                "Test-Hard Recall (%)": (df["Hard_Recall"] * 100).round(2),
                "Test-Hard Precision (%)": (df["Hard_Precision"] * 100).round(2),
                "Night mAP@50 (%)": (df["Hard_Night_mAP50"] * 100).round(2),
                "VRU Recall conf=0.25 (%)": (df["Hard_VRU_Recall_op"] * 100).round(2),
                "Test-Normal mAP@50 (%)": (df["Normal_mAP50"] * 100).round(2),
                "Độ lệch Normal mAP@50-95 (%)": (df["Forgetting_Delta_Normal_mAP50_95"] * 100).round(2),
            })
            st.dataframe(
                disp_df,
                hide_index=True,
                alt="Bảng so sánh 6 mô hình cho thấy M3_Bonus_Aug đạt 45.12% Test-Hard mAP@50 và tăng 1.16% trên Test-Normal không hề quên bài cũ",
            )

        ch1, ch2 = st.columns(2)
        with ch1:
            if (REPORTS_DIR / "ablation_bar_chart.png").exists():
                with st.container(border=True):
                    st.subheader("So sánh hiệu năng trên miền khó và miền thường", anchor=False)
                    st.image(
                        str(REPORTS_DIR / "ablation_bar_chart.png"),
                        alt="Biểu đồ cột so sánh 6 mô hình chứng minh M1, M2, M3 đều vượt mô hình gốc M0 và đối chứng ngẫu nhiên M_rand",
                        width="stretch",
                    )
        with ch2:
            if (REPORTS_DIR / "stability_vs_plasticity.png").exists():
                with st.container(border=True):
                    st.subheader("Kiểm chứng cân bằng Độ dẻo (Plasticity) & Độ bền (Stability)", anchor=False)
                    st.image(
                        str(REPORTS_DIR / "stability_vs_plasticity.png"),
                        alt="Biểu đồ phân tán cho thấy M3 và M2 nằm ở góc trên bên phải: vừa tăng độ chính xác cảnh khó vừa tăng độ ổn định cảnh thường",
                        width="stretch",
                    )

        if (REPORTS_DIR / "per_class_ap50_delta.png").exists():
            with st.container(border=True):
                st.subheader("Mức tăng AP@50 theo từng lớp sau khi tối ưu (M2 so với M0)", anchor=False)
                st.image(
                    str(REPORTS_DIR / "per_class_ap50_delta.png"),
                    alt="Biểu đồ độ chênh lệch AP@50 từng lớp trên Test-Hard sau khi áp dụng Hard Example Fine-Tuning",
                    width="stretch",
                )

# ==============================================================================
# BƯỚC 4: DEMO SO SÁNH TRƯỚC & SAU (BEFORE VS AFTER)
# ==============================================================================
elif active_step == STEPS[3]:
    st.header("Bước 4: Demo trực quan so sánh Trước (`M0`) & Sau tối ưu (`YOLO26m-v2 1280px: 81.50%–88.68%` / `4-Class` / `6-Class` / `10-Class`)", anchor=False)

    eval_file = REPORTS_DIR / "final_m35_evaluation.json"
    if eval_file.exists():
        with st.container(horizontal=True):
            st.metric("SAHI + Class-Aware WBF (100% Vật thể)", "81.50% Normal / 77.73% Hard", "Tăng vọt vật thể nhỏ AP_small 69.48%", border=True)
            st.metric("Vùng Phản Ứng ADAS (>=16x16 px)", "86.30% Normal / 84.10% Hard", "Cả 4 lớp đều đạt >81.6% – 94.0%", border=True)
            st.metric("Chuẩn Quốc Tế KITTI Moderate (>=25px)", "88.68% Normal / 86.51% Hard", "TB 2.000 ảnh đạt 87.60% (Vehicle 96.07%)", border=True)
            st.metric("Đỉnh 6-Class (960px) & 10-Class (11 Vòng)", "72.63% (6-Cls) / 60.13% (10-Cls)", "Zero Catastrophic Forgetting", border=True)

    has_local_test_imgs = (DATASET_DIR / "images" / "test_hard").exists() and any((DATASET_DIR / "images" / "test_hard").glob("*.jpg"))
    source_options = ["Kho ảnh kiểm thử thực tế (BDD100K)", "Tải ảnh mới từ máy tính lên thử nghiệm"]
    demo_source = st.segmented_control(
        "Chọn nguồn ảnh trình diễn Trước - Sau",
        source_options,
        default=source_options[0] if has_local_test_imgs else source_options[1],
        key="step4_source_mode",
    )

    after_models = {
        "Champion_YOLO26m_4Class_1280 (YOLO26m-v2 21.9M Stage C Soup — 81.50% SAHI+WBF / 86.30% ADAS / 88.68% KITTI)": CKPT_DIR / "Champion_yolo26m_4class_1280.pt",
        "Champion_4Class_ADAS_1280 (YOLO26s 9.5M Full-HD 1280px — 77.29% Normal / 73.36% Hard)": CKPT_DIR / "Champion_4class_adas_1280.pt",
        "Champion_6Class_Core (Tinh gọn 6 lớp 98,92% data 960px — 67.28% Hard / 72.63% Normal)": CKPT_DIR / "Champion_6class_core.pt",
        "Champion_Current (10 lớp đầy đủ 960px — 55.60% Hard / 60.13% Normal)": CKPT_DIR / "Champion_current.pt",
        "M3_Bonus_Aug (Tối ưu Vòng 1 — Hard + Replay + Synth VRU)": CKPT_DIR / "M3_bonus_aug_best.pt",
        "M2_Hard_Replay (Chuẩn mực — 1.200 Hard + 350 Replay)": CKPT_DIR / "M2_hard_replay_best.pt",
        "M1_Hard_Only (Chỉ dùng 1.200 ca khó)": CKPT_DIR / "M1_hard_only_best.pt",
    }
    avail_models = {k: v for k, v in after_models.items() if v.exists()}
    m0_path = CKPT_DIR / "M0_baseline_best.pt"

    ctrl1, ctrl2 = st.columns([2.2, 1.0])
    chosen_after_name = ctrl1.selectbox("Chọn mô hình SAU tối ưu để đối chiếu với M0", list(avail_models.keys()), key="step4_model_sel")
    conf_thr = ctrl2.slider("Ngưỡng độ tự tin nhận diện (Confidence)", 0.15, 0.75, 0.25, 0.05, key="step4_conf")

    if demo_source == "Kho ảnh kiểm thử thực tế (BDD100K)" and not has_local_test_imgs:
        st.info(
            "Tệp ảnh dữ liệu gốc hiện được lưu trữ tách biệt bên ngoài dự án. "
            "Hãy chuyển sang tab **Tải ảnh mới từ máy tính lên thử nghiệm** ở ngay phía trên để chạy suy luận trực tiếp với bất kỳ bức ảnh nào, hoặc xem bảng minh họa ca cứu thành công tiêu biểu bên dưới.",
            title="Kho ảnh dữ liệu đã tách khỏi dự án",
            icon=":material/folder_off:",
        )
        rescued_grid = REPORTS_DIR / "before_vs_after_rescued_cases.jpg"
        if rescued_grid.exists():
            st.image(
                str(rescued_grid),
                caption="Đối chiếu trực quan các ca khó ban đêm và mưa sương được mô hình sau tối ưu cứu sống thành công",
                alt="Ảnh đối chiếu trước và sau tối ưu trên các ca khó tiêu biểu của BDD100K",
                width="stretch",
            )
    elif demo_source == "Kho ảnh kiểm thử thực tế (BDD100K)":
        f_col1, f_col2 = st.columns([1.2, 2.0])
        split_pick = f_col1.segmented_control(
            "Tập kiểm thử",
            ["test_hard", "test_normal"],
            default="test_hard",
            key="step4_split_pick",
        ) or "test_hard"

        meta_path = SPLITS_DIR / f"{split_pick}_meta.json"
        img_dir = DATASET_DIR / "images" / split_pick
        meta_list = load_json_cached(str(meta_path)) if meta_path.exists() else []
        meta_by_name = {r["file_name"]: r for r in meta_list}

        weakness_filter = f_col2.segmented_control(
            "Lọc theo nhóm điểm yếu",
            ["Ca cứu thành công tiêu biểu", "Ban đêm", "Thời tiết xấu", "Có VRU / Class hiếm", "Nhiều vật thể nhỏ"],
            default="Ca cứu thành công tiêu biểu",
            key="step4_weakness_filter",
        ) or "Ca cứu thành công tiêu biểu"

        if weakness_filter == "Ban đêm":
            filtered_names = [r["file_name"] for r in meta_list if r.get("is_night")]
        elif weakness_filter == "Thời tiết xấu":
            filtered_names = [r["file_name"] for r in meta_list if r.get("is_bad_weather")]
        elif weakness_filter == "Có VRU / Class hiếm":
            filtered_names = [r["file_name"] for r in meta_list if r.get("has_rare") or r.get("n_vru", 0) >= 2]
        elif weakness_filter == "Nhiều vật thể nhỏ":
            filtered_names = [r["file_name"] for r in meta_list if r.get("n_small", 0) >= 10]
        else:
            rescued_top = load_json_cached(str(eval_file)).get("error_analysis_M0_vs_M2", {}).get("top_rescued_filenames", []) if eval_file.exists() else []
            rescued_set = set(rescued_top)
            all_names = [r["file_name"] for r in meta_list]
            filtered_names = [x for x in rescued_top if (img_dir / x).exists()] + [x for x in all_names if x not in rescued_set]

        if filtered_names:
            chosen_img = st.selectbox(f"Chọn ảnh ({len(filtered_names)} ảnh khớp bộ lọc)", filtered_names, key="step4_img_pick")
            full_img_path = str(img_dir / chosen_img)
            rec_info = meta_by_name.get(chosen_img, {})
            if rec_info:
                st.caption(
                    f"Ngữ cảnh ảnh `{chosen_img}`: Thời điểm = **{rec_info.get('timeofday')}** · "
                    f"Thời tiết = **{rec_info.get('weather')}** · Bối cảnh = **{rec_info.get('scene')}** · "
                    f"Tổng nhãn thật (Ground Truth) = **{rec_info.get('n_boxes')} vật thể** (trong đó `{rec_info.get('n_small')}` vật thể nhỏ)."
                )

            m0_model = load_yolo_model(str(m0_path))
            ma_model = load_yolo_model(str(avail_models[chosen_after_name]))
            evo_st_path = ROOT_DIR / "artifacts_m35" / "daily_registry" / "evolution_state.json"
            after_imgsz = 640
            if "1280" in chosen_after_name:
                after_imgsz = 1280
            elif "Champion_6Class_Core" in chosen_after_name:
                after_imgsz = 960
            elif "Champion_Current" in chosen_after_name and evo_st_path.exists():
                after_imgsz = int(load_json_cached(str(evo_st_path)).get("champion_imgsz", 640))
            r0 = m0_model.predict(full_img_path, imgsz=640, conf=conf_thr, verbose=False)[0]
            ra = ma_model.predict(full_img_path, imgsz=after_imgsz, conf=conf_thr, verbose=False)[0]

            c_before, c_after = st.columns(2, border=True)
            with c_before:
                st.subheader(f"TRƯỚC TỐI ƯU: M0 Baseline ({len(r0.boxes)} vật thể)", anchor=False)
                st.image(
                    cv2.cvtColor(r0.plot(line_width=2), cv2.COLOR_BGR2RGB),
                    alt=f"Kết quả nhận diện trước tối ưu của M0 trên ảnh {chosen_img} phát hiện được {len(r0.boxes)} vật thể",
                    width="stretch",
                )
            with c_after:
                short_after = chosen_after_name.split(" ")[0]
                delta_cnt = len(ra.boxes) - len(r0.boxes)
                badge_txt = f" ({delta_cnt:+d} so với M0)" if delta_cnt != 0 else ""
                st.subheader(f"SAU TỐI ƯU: {short_after} ({len(ra.boxes)} vật thể{badge_txt})", anchor=False)
                st.image(
                    cv2.cvtColor(ra.plot(line_width=2), cv2.COLOR_BGR2RGB),
                    alt=f"Kết quả nhận diện sau tối ưu của {short_after} trên ảnh {chosen_img} phát hiện được {len(ra.boxes)} vật thể",
                    width="stretch",
                )

            # Per-class count comparison on this image (reading dynamic model.names to support both 6-class & 10-class)
            cnt0 = Counter(r0.names[int(c)] for c in r0.boxes.cls.cpu().numpy()) if len(r0.boxes) else Counter()
            cnta = Counter(ra.names[int(c)] for c in ra.boxes.cls.cpu().numpy()) if len(ra.boxes) else Counter()
            gt_cnt = Counter(CLASSES[b["cid"]] for b in rec_info.get("boxes", []))
            union_cls = sorted(set(cnt0.keys()) | set(cnta.keys()) | set(gt_cnt.keys()))
            if union_cls:
                comp_rows = [
                    {
                        "Lớp vật thể": c,
                        "Nhãn thật (Ground Truth)": gt_cnt.get(c, 0),
                        "Trước tối ưu (M0)": cnt0.get(c, 0),
                        f"Sau tối ưu ({short_after})": cnta.get(c, 0),
                        "Chênh lệch bắt thêm": cnta.get(c, 0) - cnt0.get(c, 0),
                    }
                    for c in union_cls
                ]
                with st.container(border=True):
                    st.markdown("**Đối chiếu chi tiết số lượng vật thể nhận diện trên bức ảnh đang xem**")
                    st.dataframe(
                        pd.DataFrame(comp_rows),
                        hide_index=True,
                        alt=f"Bảng đối chiếu số lượng từng lớp giữa nhãn thật, M0 và {short_after} trên ảnh {chosen_img}",
                    )
    else:
        up_test = st.file_uploader("Tải một bức ảnh giao thông bất kỳ (.jpg, .png) để so sánh trực tiếp M0 vs Mô hình tối ưu", type=["jpg", "jpeg", "png"], key="step4_custom_up")
        if up_test is not None:
            pil_im = Image.open(up_test).convert("RGB")
            im_bgr = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
            m0_model = load_yolo_model(str(m0_path))
            ma_model = load_yolo_model(str(avail_models[chosen_after_name]))
            evo_st_path = ROOT_DIR / "artifacts_m35" / "daily_registry" / "evolution_state.json"
            after_imgsz = 640
            if "1280" in chosen_after_name:
                after_imgsz = 1280
            elif "Champion_6Class_Core" in chosen_after_name:
                after_imgsz = 960
            elif "Champion_Current" in chosen_after_name and evo_st_path.exists():
                after_imgsz = int(load_json_cached(str(evo_st_path)).get("champion_imgsz", 640))
            r0 = m0_model.predict(im_bgr, imgsz=640, conf=conf_thr, verbose=False)[0]
            ra = ma_model.predict(im_bgr, imgsz=after_imgsz, conf=conf_thr, verbose=False)[0]

            cb, ca = st.columns(2, border=True)
            with cb:
                st.subheader(f"TRƯỚC: M0 Baseline ({len(r0.boxes)} vật thể)", anchor=False)
                st.image(cv2.cvtColor(r0.plot(line_width=2), cv2.COLOR_BGR2RGB), alt="Kết quả dự đoán của M0 trên ảnh tải lên", width="stretch")
            with ca:
                short_after = chosen_after_name.split(" ")[0]
                st.subheader(f"SAU: {short_after} ({len(ra.boxes)} vật thể)", anchor=False)
                st.image(cv2.cvtColor(ra.plot(line_width=2), cv2.COLOR_BGR2RGB), alt=f"Kết quả dự đoán của {short_after} trên ảnh tải lên", width="stretch")

    gallery_path = REPORTS_DIR / "before_vs_after_rescued_cases.jpg"
    if gallery_path.exists():
        with st.expander("Xem bảng tổng hợp 6 ca khó cứu thành công tiêu biểu nhất (M0 vs M2)"):
            st.image(
                str(gallery_path),
                alt="Tổng hợp 6 cảnh giao thông khó ban đêm và mưa sương trong đó mô hình sau tối ưu bắt được các xe và người đi bộ mà M0 bỏ sót",
                width="stretch",
            )

# ==============================================================================
# BƯỚC 5: MỞ RỘNG (ONNX NMS-FREE, VIDEO GIAO THÔNG & GIẢI MÃ FILE .PT)
# ==============================================================================
else:
    st.header("Bước 5: Mở rộng triển khai thực tế (ONNX NMS-free, Video & Giải mã mô hình)", anchor=False)

    ext_choice = st.segmented_control(
        "Chọn hạng mục mở rộng",
        [
            "0. Bảng theo dõi Tiến hóa Mô hình Từng Ngày (Daily Flywheel)",
            "1. Xuất ONNX End-to-End NMS-free & Đo tốc độ FPS",
            "2. Chạy thử nghiệm trên Video giao thông (.mp4)",
            "3. Lộ trình Active Learning vòng lặp & Giải mã file .pt",
        ],
        default="0. Bảng theo dõi Tiến hóa Mô hình Từng Ngày (Daily Flywheel)",
        key="step5_ext_choice",
    ) or "0. Bảng theo dõi Tiến hóa Mô hình Từng Ngày (Daily Flywheel)"

    if ext_choice.startswith("0."):
        reg_dir = ROOT_DIR / "artifacts_m35" / "daily_registry"
        evo_csv = reg_dir / "daily_evolution_log.csv"
        evo_png = reg_dir / "daily_evolution_curve.png"
        evo_state = reg_dir / "evolution_state.json"
        if evo_csv.exists():
            if evo_state.exists():
                st_obj = load_json_cached(str(evo_state))
                with st.container(horizontal=True):
                    st.metric("Chu kỳ ngày hiện tại", f"Ngày {st_obj.get('current_day', 0)}", "Daily Data Flywheel", border=True)
                    st.metric("Mô hình Đương nhiệm (Champion)", str(st_obj.get("champion_tag", "M3")), f"imgsz={st_obj.get('champion_imgsz', 640)}px", border=True)
                    st.metric("Điểm Val Gate Fitness", f"{st_obj.get('champion_val_fitness', 0.0):.4f}", "Cổng kiểm duyệt chống tụt điểm", border=True)
                    st.metric("Số ảnh BDD100K đã khai thác", f"{len(st_obj.get('used_train_files', [])):,} / 70.000", "Zero Data Leakage", border=True)
            df_evo = load_ablation_csv(str(evo_csv))
            with st.container(border=True):
                st.subheader("Nhật ký Tiến hóa Mô hình qua Từng Ngày (Champion vs. Challenger)", anchor=False)
                st.dataframe(
                    df_evo,
                    hide_index=True,
                    alt="Bảng nhật ký ghi lại sự gia tăng độ chính xác qua từng chu kỳ ngày của mô hình",
                )
            if evo_png.exists():
                with st.container(border=True):
                    st.subheader("Đường cong Tiến hóa qua Từng Ngày", anchor=False)
                    st.image(
                        str(evo_png),
                        alt="Biểu đồ đường thể hiện xu hướng tăng mAP@50 trên miền khó, lớp hiếm train/bike và vật thể nhỏ qua từng ngày",
                        width="stretch",
                    )
            core6_csv = REPORTS_DIR / "core6_vs_full10_comparison.csv"
            core6_png = REPORTS_DIR / "core6_vs_full10_chart.png"
            if core6_csv.exists():
                with st.container(border=True):
                    st.subheader("Thực nghiệm Tinh gọn 6 Lớp Chủ Lực (Chiếm 98,92% Giao thông): 67.28% Hard / 72.63% Normal mAP@50", anchor=False)
                    st.dataframe(
                        load_ablation_csv(str(core6_csv)),
                        hide_index=True,
                        alt="Bảng đối chiếu bước nhảy vọt hiệu năng khi loại bỏ 4 lớp hiếm dưới 0.5% dữ liệu",
                    )
                    if core6_png.exists():
                        st.image(
                            str(core6_png),
                            alt="Biểu đồ so sánh mAP@50 giữa cấu hình 10 lớp đầy đủ và cấu hình 6 lớp chủ lực",
                            width="stretch",
                        )
            adas4_csv = REPORTS_DIR / "adas4_1280_milestone75_comparison.csv"
            adas4_png = REPORTS_DIR / "adas4_1280_milestone75_chart.png"
            if adas4_csv.exists():
                with st.container(border=True):
                    st.subheader("Chinh phục Mốc >75% mAP@50: Chuẩn 4 Lớp ADAS/AEB + Full-HD 1280px (77.29% Normal / 73.36% Hard)", anchor=False)
                    st.dataframe(
                        load_ablation_csv(str(adas4_csv)),
                        hide_index=True,
                        alt="Bảng kết quả phá mốc 75% mAP@50 với cấu hình 4 lớp ADAS ở độ phân giải gốc Full-HD 1280px",
                    )
                    if adas4_png.exists():
                        st.image(
                            str(adas4_png),
                            alt="Biểu đồ vượt ngưỡng 75% mAP@50 của mô hình Champion 4-Class ADAS 1280px",
                            width="stretch",
                        )
            m80_csv = REPORTS_DIR / "milestone80_yolo26m_wbf_kitti_comparison.csv"
            m80_png = REPORTS_DIR / "milestone80_yolo26m_wbf_kitti_chart.png"
            if m80_csv.exists():
                with st.container(border=True):
                    st.subheader("Chinh phục Mốc >80% mAP@50: YOLO26m (21.9M) + WBF Ensemble & Vùng Tác Chiến ADAS", anchor=False)
                    st.dataframe(
                        load_ablation_csv(str(m80_csv)),
                        hide_index=True,
                        alt="Bảng kết quả vượt mốc 80% trên cả toàn bộ vật thể (80.73%) lẫn vùng tác chiến ADAS (85.88%) và KITTI Moderate (88.31%)",
                    )
                    if m80_png.exists():
                        st.image(
                            str(m80_png),
                            alt="Biểu đồ tổng kết bứt phá vượt ngưỡng 80% mAP@50 của Cách 1 và Cách 2",
                            width="stretch",
                        )
            m90_csv = REPORTS_DIR / "milestone90_stagec_sahi_wbf_comparison.csv"
            m90_png = REPORTS_DIR / "milestone90_stagec_sahi_wbf_chart.png"
            if m90_csv.exists():
                with st.container(border=True):
                    st.subheader("Đỉnh Hiệu Năng Tối Đa Trên 8GB VRAM: YOLO26m-v2 Stage C + Horizon-Band SAHI 2.78× & Class-Aware WBF (81.50% All-Scale · 86.30% ADAS · 88.68% KITTI)", anchor=False)
                    st.dataframe(
                        load_ablation_csv(str(m90_csv)),
                        hide_index=True,
                        alt="Bảng kết quả đỉnh cao mới của Giải pháp 2 + Giải pháp 1 đạt 81.50% Normal / 77.73% Hard All-Scale, 86.30% / 84.10% ADAS và 88.68% / 86.51% KITTI Moderate",
                    )
                    if m90_png.exists():
                        st.image(
                            str(m90_png),
                            alt="Biểu đồ đối chiếu đỉnh độ chính xác mới của Stage C YOLO26m-v2 kết hợp Horizon-Band SAHI 2.78x và Class-Aware WBF",
                            width="stretch",
                        )
        else:
            st.info("Đang chạy chu kỳ tiến hóa Ngày 1 & Ngày 2 trên GPU RTX 2070...", title="Đang huấn luyện tiến hóa", icon=":material/autorenew:")

    elif ext_choice.startswith("1."):
        onnx_bench_file = REPORTS_DIR / "step5_onnx_benchmark.json"
        if onnx_bench_file.exists():
            b = load_json_cached(str(onnx_bench_file))
            with st.container(horizontal=True):
                st.metric("Định dạng xuất triển khai", "ONNX NMS-free", "Không cần hậu xử lý NMS rời", border=True)
                st.metric("Dung lượng file M3 ONNX", f"{b['onnx_size_mb']} MB", "Gọn nhẹ cho thiết bị biên", border=True)
                st.metric("Tốc độ GPU FP16 (RTX 2070)", f"{b['pytorch_fp16_gpu_fps']} FPS", f"{b['pytorch_fp16_gpu_ms_per_img']} ms / ảnh", border=True)
                st.metric("Tốc độ ONNX Runtime (CPU)", f"{b['onnx_cpu_fps']} FPS", f"{b['onnx_cpu_ms_per_img']} ms / ảnh", border=True)
            st.success(
                f"Đã xuất đầy đủ hệ sinh thái đồ thị ONNX End-to-End (`Champion_yolo26m_4class_1280.onnx`, `Champion_4class_adas_1280.onnx`, `Champion_6class_core.onnx`, `Champion_current.onnx`, `{b['onnx_file']}`). Nhờ kiến trúc đầu ra kép one-to-one của YOLO26m/YOLO26s (bỏ DFL và bỏ bước Non-Maximum Suppression rời), các đồ thị ONNX chạy trực tiếp trên cả Python lẫn ứng dụng Desktop/CLI Java 21–26 (`M35TrafficVisionApp`).",
                title="Sẵn sàng triển khai công nghiệp đa ngôn ngữ (Python & Java ONNX Ready)",
                icon=":material/check_circle:",
            )
        else:
            st.info("Đang hoàn tất xuất tệp ONNX và đo tốc độ thực tế...", title="Trạng thái ONNX", icon=":material/hourglass_top:")

    elif ext_choice.startswith("2."):
        with st.container(border=True):
            st.subheader("So sánh nhận diện Trước (`M0 · 640px`) vs Sau (`Champion · Full-HD 1280px`) trên tệp Video `.mp4`", anchor=False)
            vid_up = st.file_uploader("Tải tệp video giao thông ngắn (.mp4, .avi, .mov) để chạy đối chiếu khung hình", type=["mp4", "avi", "mov"], key="step5_vid_up")
            max_frames = st.slider("Số khung hình trích xuất xử lý nhanh", 5, 30, 12, 1, key="step5_vid_frames")
            if vid_up is not None and st.button("Chạy đối chiếu Video Trước vs Sau", icon=":material/play_arrow:", type="primary"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_v:
                    tmp_v.write(vid_up.getvalue())
                    tmp_v_path = tmp_v.name
                cap = cv2.VideoCapture(tmp_v_path)
                total_f = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
                stride = max(1, total_f // max_frames)
                m0_m = load_yolo_model(str(CKPT_DIR / "M0_baseline_best.pt"))
                champ_vid_pt = CKPT_DIR / "Champion_yolo26m_4class_1280.pt"
                champ_vid_sz = 1280
                if not champ_vid_pt.exists():
                    champ_vid_pt = CKPT_DIR / "Champion_4class_adas_1280.pt"
                if not champ_vid_pt.exists():
                    champ_vid_pt = CKPT_DIR / "M3_bonus_aug_best.pt"
                    champ_vid_sz = 640
                m_after_v = load_yolo_model(str(champ_vid_pt))
                slot = st.empty()
                prog = st.progress(0.0, text=f"Đang suy luận song song M0 (640px) vs {champ_vid_pt.stem} ({champ_vid_sz}px)...")
                collected = 0
                f_idx = 0
                while cap.isOpened() and collected < max_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if f_idx % stride == 0:
                        p0 = m0_m.predict(frame, imgsz=640, conf=0.25, verbose=False)[0].plot()
                        p3 = m_after_v.predict(frame, imgsz=champ_vid_sz, conf=0.25, verbose=False)[0].plot()
                        combined = np.hstack([cv2.resize(p0, (640, 360)), cv2.resize(p3, (640, 360))])
                        slot.image(
                            cv2.cvtColor(combined, cv2.COLOR_BGR2RGB),
                            caption=f"Khung hình #{f_idx} — Trái: M0 Baseline (640px) | Phải: {champ_vid_pt.stem} ({champ_vid_sz}px)",
                            alt=f"Khung hình video số {f_idx} đặt cạnh nhau giữa M0 bên trái và mô hình Champion bên phải",
                            width="stretch",
                        )
                        collected += 1
                        prog.progress(collected / max_frames, text=f"Đã xử lý {collected}/{max_frames} khung hình")
                    f_idx += 1
                cap.release()
                st.success("Hoàn tất chạy đối chiếu video trực tiếp!", icon=":material/done_all:")

    else:
        with st.container(border=True):
            st.subheader("Tổng kết Lộ trình Tiến hóa Đã Đạt & Hướng Mở rộng Công nghiệp Tiếp Theo", anchor=False)
            st.markdown(
                "1. **Đã hoàn thành — 11 vòng Xáo trộn Săn ca khó (`22.000` → `2.000` ảnh niêm phong), `YOLO26m-v2 Stage C` & `Horizon-Band SAHI 2.78× + Class-Aware WBF` (`1280px`)**: Nâng hiệu năng từ `43.64%` (`M0`) lên **`81.50%` Normal / `77.73%` Hard All-Scale (100% vật thể)**, **`86.30%` Normal / `84.10%` Hard trên Vùng Phản Ứng ADAS (`>=16×16 px`)** và **`88.68%` Normal / `86.51%` Hard theo chuẩn quốc tế KITTI Moderate (`>=25 px`, riêng `vehicle` đạt `96.07%`)**.\n"
                "2. **Lượng tử hóa TensorRT FP16/INT8 trên NVIDIA Jetson Orin**: Biên dịch đồ thị `Champion_yolo26m_4class_1280.onnx` sang TensorRT Engine phục vụ suy luận thời gian thực trên ECU xe tự hành.\n"
                "3. **Theo vết đa đối tượng theo chuỗi thời gian (Multi-Object Tracking — `ByteTrack` / `BoT-SORT`)**: Kết hợp bộ lọc Kalman ước lượng vận tốc tương đối và thời gian va chạm (`Time-to-Collision — TTC`) cho phanh khẩn cấp AEB."
            )
        pt_md = ROOT_DIR / "XEM_NOI_DUNG_MODEL_PT.md"
        if pt_md.exists():
            with st.expander("Xem chi tiết giải mã cấu trúc nhị phân bên trong các tệp mô hình (.pt)"):
                st.markdown(pt_md.read_text(encoding="utf-8"))
