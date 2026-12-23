<div align="center">

# 🚘 Visual Traffic Perception System for Autonomous Driving

**Data-Centric Continual Hard-Example Mining, Noise-Aware Label QC & End-to-End NMS-Free ONNX Deployment (`Python` · `Java 21–26`)**

[**🇬🇧 English**](README.md) · [**🇻🇳 Tiếng Việt**](README_VI.md) · [**📊 Benchmarks**](#-quantitative-benchmarks) · [**⚡ Quickstart**](#-quickstart) · [**📦 Pretrained Weights**](https://github.com/hoalandodat-png/autonomous-driving-perception-ai/releases)

[![CI](https://github.com/hoalandodat-png/autonomous-driving-perception-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/hoalandodat-png/autonomous-driving-perception-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Java 21-26](https://img.shields.io/badge/Java-21%E2%80%9326%20ONNX-ED8B00?logo=openjdk&logoColor=white)](java_src/m35/Yolo26OnnxDetector.java)
[![Architecture](https://img.shields.io/badge/Model-YOLO26s%20NMS--Free-00B4D8)](XEM_NOI_DUNG_MODEL_PT.md)
[![Dataset](https://img.shields.io/badge/Dataset-BDD100K%20Zero--Leakage-10B981)](data/splits/zero_leakage_audit.json)

<br>

<img src="assets/hero_before_vs_after.gif" width="100%" alt="Side-by-side dashcam perception demo comparing Baseline M0 vs Continual Champion in rain, night glare, dense intersections, and native Java ONNX Runtime">

*Real dashcam perception on frozen **BDD100K Test-Hard** scenes: **Baseline `M0` (`43.64%` mAP@50)** vs. **Continual Champion (`53.15%` mAP@50, `+9.51%` gain)** — rescuing occluded cyclists, night pedestrians, and distant signals on a single **8 GB consumer GPU**.*

</div>

---

## ✨ Why This Project Matters

Standard object detectors trained on dashcam datasets degrade sharply under **night glare, heavy rain, dense occlusion, small distant signals (`<32×32 px`), and long-tail Vulnerable Road Users (VRUs)**. Worse, naive active learning on real-world driving datasets often *backfires* due to unlabelled ground-truth noise and optimizer warmup shock.

This repository provides a **complete, reproducible 5-stage Data-Centric AI + Continual Evolution pipeline** built on **`Ultralytics YOLO26s`** (`~9.5M` fused parameters, `20.8 GFLOPs`, native one-to-one **NMS-free** dual head with `STAL + ProgLoss` and `MuSGD`):

1. **SHA-256 Audited 5-Way Zero-Leakage Protocol**: Deduplicates `80,000` raw BDD100K frames by `ride_prefix` so frames from the same driving video clip never leak across `Train-Base (3.5k)`, `Mining Pool (5.5k)`, `Val (1k)`, `Test-Normal (1k)`, and `Test-Hard (1k)`.
2. **Noise-Aware Hard-Example Mining & CVAT QC**: Combines VRU-weighted false-negative hardness scoring (`2.5×` critical weight) with FP ceiling clamping to avoid BDD100K missing-label traps—recovering **137 genuine unlabelled traffic objects** in the top-200 CVAT QC audit.
3. **Zero Catastrophic Forgetting**: Eliminates classification-head warmup shock (`optimizer="MuSGD"`, `warmup_bias_lr=0.0`, `lr0=1e-3`, `close_mosaic=8`) paired with a **30% Dynamic Experience Replay Buffer**, improving daytime `Test-Normal mAP@50` by **`+8.32%`** alongside hard-domain gains.
4. **Champion-vs-Challenger Daily Data Flywheel**: Automates multi-day continual evolution (`Rare-Tail Mining` $\rightarrow$ `960px Hi-Res Small-Object Upgrade` $\rightarrow$ `Hardness + Shannon Entropy Active Mining`) gated strictly on `Val` before promoting new `Champion_current.pt` & `.onnx` weights.
5. **Cross-Language Zero-NMS Production Deployment**: Exports end-to-end `[1, 300, 6]` ONNX graphs deployed natively in both an **interactive 5-step Streamlit web suite** and a **standalone pure Java (`Swing + Microsoft ONNX Runtime`) desktop/CLI engine** with dynamic `640px` / `960px` tensor detection.

---

## 📊 Quantitative Benchmarks

All models are evaluated independently on the **exact same frozen test suites**: **`Test-Hard`** (`1,000` adverse night/rain/small/occluded frames · `20,530` ground-truth objects) and **`Test-Normal`** (`1,000` daytime clear frames · `10,372` ground-truth objects) on an `NVIDIA GeForce RTX 2070 (8 GB VRAM)`.

### 1. Continual Daily Evolution Flywheel (`M0` $\rightarrow$ `Day-3 Champion`)

| Stage / Model | Strategy & Input Resolution | Test-Hard `mAP@50` | Test-Hard `mAP@50-95` | Test-Hard `Recall` | Small Objects `AP_small@50` | Night `mAP@50` | Rare `train` `AP@50` | `bike` `AP@50` | `rider` `AP@50` | Test-Normal `mAP@50` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline`** | `3,500` Train-Base (`640px`) | `43.64%` | `24.05%` | `39.56%` | `25.32%` | `44.39%` | `0.00%` | `27.24%` | `32.20%` | `49.40%` |
| **`M3_Bonus_Aug`** | Round-1 Hard + Replay + Synth (`640px`) | `45.12%` | `24.70%` | `42.53%` | `25.39%` | `46.20%` | `0.00%` | `32.18%` | `32.99%` | `50.74%` |
| **`M_Day1_rare_tail`** | Rare-Tail Mining from 61k Stream (`640px`) | `46.23%` | `25.29%` | `45.30%` | `25.07%` | `47.45%` | `1.76%` | `32.94%` | `33.79%` | `53.62%` |
| **`M_Day2_hires_960`** | Small-Object Hi-Res Transition (`960px`) | `51.19%` | `28.15%` | **`49.97%`** | `31.74%` | `49.30%` | `5.61%` | **`38.71%`** | `39.83%` | `56.45%` |
| **`M_Day3_active_mining`** 🏆 | Hardness + Entropy Active Mining (`960px`) | **`53.15%`** | **`29.58%`** | `47.47%` | **`32.08%`** | **`52.34%`** | **`21.00%`** | `38.37%` | **`40.58%`** | **`57.72%`** |
| **Net Gain vs. `M0`** | *Same `YOLO26s` Backbone (~9.5M params)* | **`+9.51%`** | **`+5.53%`** | **`+7.91%`** | **`+6.76%`** | **`+7.95%`** | **`+21.00%`** | **`+11.13%`** | **`+8.38%`** | **`+8.32%`** |

<p align="center">
  <img src="artifacts_m35/daily_registry/daily_evolution_curve.png" width="96%" alt="Continual Day-by-Day Model Evolution Curve across Test-Hard, Test-Normal, Night, Rare Classes, and Small Objects">
</p>

### 2. Controlled 6-Model Fixed-Resolution Ablation (`640×640`, Identical Compute Budget)

To prove scientifically that performance gains come from **data selection & anti-forgetting methodology** rather than extra epochs, we ran two strict random controls (`M_rand` and fair-budget `M_rand_replay`) with architecture and hyperparameters locked:

| Model Variant | Fine-Tuning Data Strategy | Test-Hard `mAP@50` | Test-Hard `mAP@50-95` | Test-Hard `Recall` | Test-Hard `Precision` | `Night mAP@50` | `VRU Recall` *(conf=0.25)* | Test-Normal `mAP@50` | Normal $\Delta$ `mAP@50-95` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline`** | *Initial `3,500` Train-Base* | `43.64%` | `24.05%` | `39.56%` | `66.96%` | `44.39%` | `44.99%` | `49.40%` | `0.00%` |
| **`M_rand`** *(Control 1)* | `1,200` Uniform Random (*degrades Hard!*) | `43.29%` | `23.87%` | `39.56%` | `67.49%` | `43.11%` | `43.56%` | `49.90%` | `+0.33%` |
| **`M_rand_replay`** *(Control 2)* | `1,200` Random + `350` Replay | `44.55%` | `24.49%` | `40.60%` | `66.87%` | `44.04%` | `45.91%` | **`51.35%`** | `+1.12%` |
| **`M1_Hard_Only`** | `1,200` Stratified Noise-QC Hard | `44.75%` | `24.45%` | `39.94%` | **`69.46%`** | `45.07%` | `46.43%` | `50.72%` | `+0.89%` |
| **`M2_Hard_Replay`** | `1,200` Hard + `350` Experience Replay | `44.59%` | `24.16%` | `39.14%` | `69.13%` | `43.61%` | **`47.47%`** | `50.85%` | `+0.86%` |
| **`M3_Bonus_Aug`** ⭐ | `M2` + `240` Targeted Rain/Night VRU Synth | **`45.12%`** | **`24.70%`** | **`42.53%`** | `67.26%` | **`46.20%`** | `46.14%` | `50.74%` | **`+1.16%`** |

<p align="center">
  <img src="artifacts_m35/reports/ablation_bar_chart.png" width="49%" alt="Controlled Ablation Bar Chart">
  <img src="artifacts_m35/reports/stability_vs_plasticity.png" width="49%" alt="Plasticity vs Stability Scatter Plot">
</p>

<details>
<summary><b>🔍 View Baseline M0 Failure Diagnosis & CVAT Missing-Label Noise Audit</b></summary>
<br>
<p align="center">
  <img src="artifacts_m35/reports/m0_weakness_diagnosis.png" width="94%" alt="M0 Weakness Diagnosis by Class and Object Scale">
</p>
<p align="center">
  <img src="artifacts_m35/cvat_qc/qc_top_suspected_noise_grid.jpg" width="88%" alt="CVAT Top-200 Label Noise QC Grid: Green = Raw BDD100K GT, Red = Genuine Unlabelled Objects Discovered at >80% Confidence">
</p>
</details>

---

## ⚡ Quickstart

> 💡 **Zero-Dataset Repository Design**: Raw BDD100K JPEGs are decoupled from Git so this repository clones fast and runs out-of-the-box on any custom dashcam image or `.mp4` video. Set `M35_DATA_DIR=/path/to/bdd100k_m35` anytime to mount the full offline dataset.

### 1. Clone & Install Python Environment

```bash
git clone https://github.com/hoalandodat-png/autonomous-driving-perception-ai.git
cd autonomous-driving-perception-ai

# Option A: Fast reproducible setup with uv (Python 3.12 + PyTorch CUDA 12.4)
uv sync

# Option B: Standard venv + pip
python -m venv .venv
# Windows: .\.venv\Scripts\pip install -r requirements.txt
# Linux/macOS: ./.venv/bin/pip install -r requirements.txt
```

### 2. Launch Interactive 5-Step Web Suite (`Streamlit`)

```bash
# Windows (1-click): .\run_demo.bat
streamlit run app_demo.py
```

### 3. Launch Pure Java ONNX Runtime Desktop / CLI Engine (`Java 21–26`)

No Python runtime required—ideal for embedded ADAS gateways, JVM backends, and cross-platform desktop inspection:

```bash
# Windows 1-click GUI launcher (auto-fetches onnxruntime-1.20.0.jar if absent):
.\run_java_demo.bat

# Cross-platform CLI verification (Linux / macOS / Windows):
mkdir -p lib out_java
curl -sSL "https://repo1.maven.org/maven2/com/microsoft/onnxruntime/onnxruntime/1.20.0/onnxruntime-1.20.0.jar" -o lib/onnxruntime-1.20.0.jar
javac --release 21 -encoding UTF-8 -cp "lib/*" -d out_java java_src/m35/*.java
java -cp "out_java:lib/*" m35.M35TrafficVisionApp --cli
```

---

## 🧩 Minimal Inference Examples

### Python (`Ultralytics YOLO26s` / `ONNX`)

```python
from ultralytics import YOLO

model = YOLO("checkpoints/Champion_current.pt")  # or "checkpoints/Champion_current.onnx"
results = model.predict("dashcam_night_rain.jpg", imgsz=960, conf=0.25)
results[0].save("prediction_960px.jpg")
```

### Pure Java (`Microsoft ONNX Runtime` · Dynamic `640px` / `960px` NMS-Free Tensor)

```java
import m35.Yolo26OnnxDetector;
import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.file.Path;

BufferedImage frame = ImageIO.read(new File("dashcam_night_rain.jpg"));
try (var detector = new Yolo26OnnxDetector(Path.of("checkpoints/Champion_current.onnx"))) {
    var result = detector.predict(frame, 0.25f, 0.45f);
    System.out.printf("Detected %d traffic agents in %.1f ms (input=%dpx)%n",
        result.detections().size(), result.latencyMs(), detector.getInputSize());
    BufferedImage annotated = Yolo26OnnxDetector.renderDetections(frame, result.detections());
    ImageIO.write(annotated, "jpg", new File("java_onnx_output.jpg"));
}
```

---

## 📂 Repository Architecture

```text
autonomous-driving-perception-ai/
├── assets/                             # Animated Before-vs-After GIF & OpenGraph social card
├── app_demo.py                         # 5-step interactive web suite (Streamlit 1.68+)
├── java_src/m35/                       # Pure Java (21-26) + Microsoft ONNX Runtime deployment
│   ├── Yolo26OnnxDetector.java         # Auto-resolution letterbox & NMS-free [1,300,6] decoder
│   └── M35TrafficVisionApp.java        # Side-by-side Swing desktop app & headless --cli runner
├── src/
│   ├── config.py                       # Central classes, quotas, hyperparameters & M35_DATA_DIR
│   ├── daily_evolve.py                 # Champion-vs-Challenger continual evolution flywheel
│   ├── step1_prepare_bdd100k.py        # Parallel ingestion, quality filter & SHA-256 split audit
│   ├── step2_train_m0.py               # Baseline M0 training & BEFORE benchmark
│   ├── step3_hard_mining_qc.py         # Stratified hardness scoring & CVAT 1.1 XML noise QC
│   ├── step4_finetune_ablation.py      # Controlled ablation (MuSGD, warmup_bias_lr=0.0, Replay)
│   ├── step5_evaluate_and_report.py    # Frozen test-suite evaluation & visual error analysis
│   └── step_extra_diagnostics_and_onnx.py # Failure mode diagnostics & end-to-end ONNX export
├── checkpoints/                        # Pretrained .pt & NMS-free .onnx weights (M0, M1-M3, Champion)
├── artifacts_m35/                      # Evaluation JSONs, CSV logs, plots & CVAT Top-200 XML
├── data/                               # Portable Ultralytics YAML configs & SHA-256 split manifests
├── .github/workflows/ci.yml            # Automated Python 3.12 + Java ONNX CI verification
├── CITATION.cff                        # Academic citation metadata (GitHub native citation widget)
└── LICENSE                             # MIT License
```

---

## 📖 Citation

If you find this benchmark protocol, continual hard-mining pipeline, or Java/Python ONNX deployment useful in your research or engineering projects, please cite:

```bibtex
@software{do2026autonomous_perception,
  author       = {Do, Thanh Dat},
  title        = {Visual Traffic Perception System for Autonomous Driving: Continual Hard-Example Mining and End-to-End ONNX Deployment},
  year         = {2026},
  version      = {1.0.0},
  publisher    = {GitHub},
  url          = {https://github.com/hoalandodat-png/autonomous-driving-perception-ai}
}
```

Dataset credit: Fisher Yu *et al.*, *"BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning"*, IEEE/CVF CVPR 2020.

---

## 📄 License

Released under the [MIT License](LICENSE).
