"""Extract human-readable architecture, metadata, and weights summary from binary PyTorch (.pt) files."""
from __future__ import annotations

from pathlib import Path
import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent


def main() -> None:
    lines = [
        "# Nội dung Giải mã Các File Mô hình Nhị phân (`.pt`)\n",
        "> **Lưu ý:** File `.pt` (PyTorch Checkpoint) là định dạng nén nhị phân (ZIP + Pickle Tensor) chứa hàng triệu con số thực FP16/FP32 của mạng nơ-ron. Mở trực tiếp `.pt` bằng trình soạn thảo chữ sẽ hiện ký tự máy (`PK`, `NUL`, `ETX`). File này giải mã toàn bộ nội dung bên trong để bạn đọc trực tiếp trên IDE.\n",
    ]

    pt_files = [ROOT_DIR / "yolo26s.pt"] + sorted((ROOT_DIR / "checkpoints").glob("*.pt"))
    for pt_path in pt_files:
        if not pt_path.exists():
            continue
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        model_obj = ckpt.get("model", None)
        names = getattr(model_obj, "names", {})
        epoch = ckpt.get("epoch", "Pretrained")
        best_fitness = ckpt.get("best_fitness", None)
        date_str = ckpt.get("date", "N/A")
        train_args = ckpt.get("train_args", {})

        total_params = sum(p.numel() for p in model_obj.parameters()) if model_obj is not None else 0
        dtype_str = str(next(model_obj.parameters()).dtype) if model_obj is not None else "N/A"

        lines.append(f"---\n\n## 📦 File: `{pt_path.name}`")
        lines.append(f"- **Đường dẫn**: `{pt_path}`")
        lines.append(f"- **Dung lượng**: `{pt_path.stat().st_size / (1024*1024):.2f} MB`")
        lines.append(f"- **Ngày lưu**: `{date_str}`")
        lines.append(f"- **Tổng số tham số (Parameters)**: `{total_params:,}` (`{dtype_str}`)")
        lines.append(f"- **Số lượng Class (`nc`)**: `{len(names)}` -> `{list(names.values())[:10]}{'...' if len(names) > 10 else ''}`")
        if best_fitness is not None:
            lines.append(f"- **Best Validation Fitness**: `{float(best_fitness):.5f}`")
        if train_args:
            lines.append(
                f"- **Cấu hình Huấn luyện lưu kèm**: `optimizer={train_args.get('optimizer')}`, "
                f"`lr0={train_args.get('lr0')}`, `epochs={train_args.get('epochs')}`, "
                f"`imgsz={train_args.get('imgsz')}`, `batch={train_args.get('batch')}`"
            )
        lines.append("")

    # Detailed Layer-by-Layer table for M2_hard_replay_best.pt (or yolo26s.pt)
    ref_pt = ROOT_DIR / "checkpoints" / "M2_hard_replay_best.pt"
    if not ref_pt.exists():
        ref_pt = ROOT_DIR / "yolo26s.pt"
    if ref_pt.exists():
        y = YOLO(str(ref_pt))
        lines.append("---\n\n## 🧠 Bảng Kiến trúc Chi tiết Từng Tầng (Layer-by-Layer Architecture — `YOLO26s`)\n")
        lines.append("| Layer # | Tên Module | Số lượng Tham số | Cấu hình Đầu vào / Kênh |")
        lines.append("| :---: | :--- | ---: | :--- |")
        for idx, m in enumerate(y.model.model):
            p_cnt = sum(p.numel() for p in m.parameters())
            m_type = m.__class__.__name__
            args_info = getattr(m, "f", "")
            lines.append(f"| `{idx}` | `{m_type}` | `{p_cnt:,}` | `from={args_info}` |")

    out_md = ROOT_DIR / "XEM_NOI_DUNG_MODEL_PT.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported readable .pt summary -> {out_md}")


if __name__ == "__main__":
    main()
