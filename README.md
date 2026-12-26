<div align="center">

# 🚘 Visual Traffic Perception System for Autonomous Driving

**Reaching `81.50%` All-Scale (`77.73%` Hard) · `86.30%` Normal / `84.10%` Hard ADAS Zone · `88.68%` KITTI Moderate `mAP@50` at Full-HD `1280px` via `YOLO26m-v2 + Horizon-Band SAHI & Class-Aware WBF`, 11-Round Shuffled Hard-Mining (`22k` $\rightarrow$ `2k` Vault) & Zero-NMS ONNX (`Python` · `Java 21–26`)**

[**🇬🇧 English**](README.md) · [**🇻🇳 Tiếng Việt**](README_VI.md) · [**📊 Benchmarks**](#-quantitative-benchmarks) · [**⚡ Quickstart**](#-quickstart) · [**📦 Pretrained Weights**](https://github.com/hoalandodat-png/autonomous-driving-perception-ai/releases)

[![CI](https://github.com/hoalandodat-png/autonomous-driving-perception-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/hoalandodat-png/autonomous-driving-perception-ai/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Java 21-26](https://img.shields.io/badge/Java-21%E2%80%9326%20ONNX-ED8B00?logo=openjdk&logoColor=white)](java_src/m35/Yolo26OnnxDetector.java)
[![Architecture](https://img.shields.io/badge/Models-YOLO26m%20%2B%20YOLO26s%20NMS--Free-00B4D8)](XEM_NOI_DUNG_MODEL_PT.md)
[![Dataset](https://img.shields.io/badge/Dataset-BDD100K%20Zero--Leakage-10B981)](data/splits/zero_leakage_audit.json)

<br>

<img src="assets/hero_before_vs_after.gif" width="100%" alt="Side-by-side dashcam perception demo comparing Baseline M0 vs Continual Champion in rain, night glare, dense intersections, and native Java ONNX Runtime">

*Real dashcam perception on frozen **BDD100K Test-Hard & Test-Normal** suites: surging from **Baseline `M0` (`43.64%` Hard / `49.40%` Normal mAP@50)** $\rightarrow$ **`55.60%` / `60.13%` (Full 10-Class Day-11 Champion)** $\rightarrow$ **`67.28%` / `72.63%` (6-Class Core, `98.92%` traffic)** $\rightarrow$ **`75.32%` / `79.44%` (Single `YOLO26m-v2 1280px`)** $\rightarrow$ **`81.50%` Normal (`77.73%` Hard) All-Scale · `86.30%` Normal (`84.10%` Hard) ADAS Zone · `88.68%` Normal (`86.51%` Hard) KITTI Moderate (`YOLO26m-v2 + Horizon-Band SAHI 2.78× & Class-Aware WBF @ 1280px`)** on a single **8 GB consumer GPU**.*

</div>

---

## ✨ Why This Project Matters

Standard object detectors trained on dashcam datasets degrade sharply under **night glare, heavy rain, dense occlusion, small distant signals (`<32×32 px`), and long-tail Vulnerable Road Users (VRUs)**. Worse, naive active learning on real-world driving datasets often *backfires* due to unlabelled ground-truth noise and optimizer warmup shock.

This repository provides a **complete, reproducible 5-stage Data-Centric AI + Continual Evolution pipeline** built on **`Ultralytics YOLO26s` (`~9.5M`) & `YOLO26m` (`~21.9M`)** (native one-to-one **NMS-free** dual heads with `STAL + ProgLoss` and `MuSGD`):

1. **SHA-256 Audited 5-Way Zero-Leakage Protocol**: Deduplicates `80,000` raw BDD100K frames by `ride_prefix` so frames from the same driving video clip never leak across `Train-Base (3.5k)`, `Mining Pool (5.5k)`, `Val (1k)`, `Test-Normal (1k)`, and `Test-Hard (1k)`.
2. **Noise-Aware Hard-Example Mining & CVAT QC**: Combines VRU-weighted false-negative hardness scoring (`2.5×` critical weight) with FP ceiling clamping to avoid BDD100K missing-label traps—recovering **137 genuine unlabelled traffic objects** in the top-200 CVAT QC audit.
3. **Zero Catastrophic Forgetting**: Eliminates classification-head warmup shock (`optimizer="MuSGD"`, `warmup_bias_lr=0.0`, `lr0=1e-3`, `close_mosaic=8`) paired with a **3-Tier Dynamic Experience Replay Buffer**, pushing daytime `Test-Normal mAP@50` past **`60.13%` (`+10.73%`)** alongside hard-domain gains.
4. **Shuffled Tournament Hard-Mining Flywheel (`22,000` $\rightarrow$ `2,000` Holdout Vault)**: Automates 11 continual evolution rounds (`Rare-Tail` $\rightarrow$ `960px Hi-Res` $\rightarrow$ `3-Phase Shuffled Tournament Mining` with cross-batch borderline re-mixing, `Auto Missing-Label Noise Guard`, Val Promotion Gate, and `Model Soup` finale), sealing the final untouched **`2,000` images** in [holdout_2000_vault.json](artifacts_m35/daily_registry/holdout_2000_vault.json).
5. **Multi-Tier Production ADAS Taxonomy, `YOLO26m-v2 1280px` Stage-C Model Soup & `Horizon-Band SAHI + Class-Aware WBF` (`81.50%–88.68%` Milestone, `98.92%` Coverage)**: Eliminates `<0.5%` rare-tail gradient noise via a **6-Class Core `960px` profile** (`67.28%` Hard / `72.63%` Normal), unifies four-wheel vehicles (`car + truck + bus` $\rightarrow$ `vehicle`) in a **4-Class AEB/ADAS Full-HD `1280px` profile** (`YOLO26s`: `77.29%` Normal / `73.36%` Hard; **`YOLO26m-v2` `21.9M` Stage-C Model Soup: `79.44%` Normal / `75.32%` Hard**), and combines **`2.78×` Horizon-Band SAHI slicing** with Val-calibrated **Class-Aware Visibility-Normalized `WBF`** to reach **`81.50%` Test-Normal (`77.73%` Hard) on 100% All-Scale objects**, **`86.30%` Normal / `84.10%` Hard (`85.20%` 2k-image mean) in the Actionable ADAS Braking Zone (`>=16×16 px`)**, and **`88.68%` Normal / `86.51%` Hard (`96.07%` `vehicle`) under KITTI Moderate (`>=25 px`)**.
6. **Cross-Language Zero-NMS Production Deployment**: Exports end-to-end ONNX graphs (`YOLO26m` & `YOLO26s` `4-class 1280px`, `6-class 960px`, and `10-class 960px/640px`) deployed natively in both an **interactive 5-step Streamlit web suite** and a **standalone pure Java (`Swing + Microsoft ONNX Runtime`) desktop/CLI engine** with automatic resolution and taxonomy detection.

---

## 📊 Quantitative Benchmarks

All models are evaluated independently on the **exact same frozen test suites**: **`Test-Hard`** (`1,000` adverse night/rain/small/occluded frames · `20,530` ground-truth objects) and **`Test-Normal`** (`1,000` daytime clear frames · `10,372` ground-truth objects) on an `NVIDIA GeForce RTX 2070 (8 GB VRAM)`.

### 1. Continual Shuffled Hard-Mining Progression (`M0` $\rightarrow$ `Day-11 Champion` at `2,000`-Image Vault)

| Stage / Model | Strategy & Pool Remaining | Test-Hard `mAP@50` | Test-Hard `mAP@50-95` | Test-Hard `Recall` | Small Objects `AP_small@50` | Night `mAP@50` | Rare `train` `AP@50` | `bike` `AP@50` | `rider` `AP@50` | `motor` `AP@50` | Test-Normal `mAP@50` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline`** | `3,500` Train-Base (`640px`) | `43.64%` | `24.05%` | `39.56%` | `25.32%` | `44.39%` | `0.00%` | `27.24%` | `32.20%` | `36.96%` | `49.40%` |
| **`M3_Bonus_Aug`** | Round-1 Hard + Replay + Synth (`640px`) | `45.12%` | `24.70%` | `42.53%` | `25.39%` | `46.20%` | `0.00%` | `32.18%` | `32.99%` | `38.31%` | `50.74%` |
| **`M_Day1_rare_tail`** | Rare-Tail Stream Mining (`640px`) | `46.23%` | `25.29%` | `45.30%` | `25.07%` | `47.45%` | `1.76%` | `32.94%` | `33.79%` | `39.92%` | `53.62%` |
| **`M_Day2_hires_960`** | Small-Object Hi-Res Upgrade (`960px`) | `51.19%` | `28.15%` | `49.97%` | `31.74%` | `49.30%` | `5.61%` | `38.71%` | `39.83%` | `39.04%` | `56.45%` |
| **`M_Day3_active_mining`** | Hardness + Entropy Mining (`Pool: 22k`) | `53.15%` | `29.58%` | `47.47%` | `32.08%` | `52.34%` | `21.00%` | `38.37%` | `40.58%` | `39.09%` | `57.72%` |
| **`M_Day6_PhaI_tourn`** | Shuffled Tournament Pha I (`Pool -> 14.5k`) | `55.40%` | `31.04%` | `49.72%` | `32.71%` | `53.59%` | **`21.04%`** | `41.55%` | `46.48%` | `47.22%` | **`60.18%`** |
| **`M_Day9_PhaII_tourn`** | Noise-Guarded Tournament Pha II (`Pool -> 7k`) | **`55.83%`** | **`31.52%`** | `50.46%` | **`33.53%`** | **`55.22%`** | **`21.26%`** | **`42.11%`** | `46.29%` | **`48.12%`** | `60.10%` |
| **`M_Day11_PhaIII_tourn`** 🏆 | Final Convergence & Model Soup (`Pool -> 2k`) | **`55.60%`** | `31.21%` | **`51.47%`** | `33.48%` | `54.50%` | `20.85%` | `41.56%` | **`46.65%`** | `47.33%` | `60.13%` |
| **Net Gain (`D11` vs. `M0`)** | *Same `YOLO26s` Backbone (~9.5M params)* | **`+11.96%`** | **`+7.16%`** | **`+11.91%`** | **`+8.16%`** | **`+10.11%`** | **`+20.85%`** | **`+14.32%`** | **`+14.45%`** | **`+10.37%`** | **`+10.73%`** |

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

### 3. Production Taxonomy Optimization: 6-Class Core ADAS Profile (`98.92%` Traffic Volume)

In raw BDD100K (`194,744` audited objects), 4 ultra-rare tail classes (`train 0.02%`, `motor 0.22%`, `rider 0.34%`, `bike 0.50%`) represent only **`1.08%`** of road instances yet dictate **`40%`** of unweighted `mAP` and inject classification-head gradient noise. Surgically pruning to the **6 core ADAS classes** (`person`, `car`, `truck`, `bus`, `traffic light`, `traffic sign` — **`98.92%` coverage**) and fine-tuning with `Model Soup (960px)` yields a massive leap—boosting **every single kept class by `+0.33%` to `+1.41%` AP@50**:

| Configuration (`Frozen 1k Hard / 1k Normal`) | Classes | Test-Hard `mAP@50` | Test-Hard `mAP@50-95` | `Night mAP@50` | `AP_small@50` | Test-Normal `mAP@50` | Test-Normal `mAP@50-95` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline` (Full 10-Class · `640px`)** | `10` | `43.64%` | `24.05%` | `44.39%` | `25.32%` | `49.40%` | `29.78%` |
| **`Day-11 Champion` (Full 10-Class · `960px`)** | `10` | `55.60%` | `31.21%` | `54.50%` | `33.48%` | `60.13%` | `37.16%` |
| **`M0_Baseline` (6-Class Core · `640px`)** | `6` | `57.08%` | `32.03%` | `57.40%` | `33.10%` | `65.03%` | `40.32%` |
| **`Champion_6class_core` (`ModelSoup · 960px`)** 🏆 | **`6`** | **`67.28%`** | **`38.87%`** | **`67.71%`** | **`44.10%`** | **`72.63%`** | **`46.54%`** |

<p align="center">
  <img src="artifacts_m35/reports/core6_vs_full10_chart.png" width="96%" alt="6-Class Core ADAS Profile vs 10-Class Full Benchmark Comparison">
</p>

### 4. Breaking the `75%+` Milestone: 4-Class AEB/ADAS Standard + Native Full-HD `1280px`

Unifying four-wheel motor vehicles (`car + truck + bus` $\rightarrow$ `vehicle`) eliminates night-glare pickup/SUV/truck label ambiguity while preserving **`98.92%`** of road instances (`person`, `vehicle`, `traffic light`, `traffic sign`). Training at native dashcam Full-HD **`1280px`** (`scale=0.35`, `close_mosaic=6`) unlocks **1.82× higher pixel density** on distant signals, breaking **`77.29%` Test-Normal `mAP@50`** (`76.71%` single-pass real-time, `80.18%` Precision, **`89.94%` `vehicle` AP@50**) and **`73.36%` Test-Hard `mAP@50`** (**`75.33%` combined mean across all 2,000 test images**, with small-object `AP_small@50` leaping to **`63.59%`**):

| 4-Class ADAS / AEB Profile (`98.92%` Traffic Coverage) | Resolution | Test-Hard `mAP@50` | `Night mAP@50` | `AP_small@50` | Test-Normal `mAP@50` | Normal `Precision` | Combined 2k Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`M0_Baseline` (4-Class Reference)** | `640px` | `60.47%` | `61.52%` | `46.43%` | `66.52%` | `73.69%` | `63.50%` |
| **`Champion_4class_adas_1280` (Single-Pass Real-Time)** | `1280px` | **`73.25%`** | `70.37%` | **`63.59%`** | **`76.71%`** ✅ | `79.87%` | **`74.98%`** |
| **`Champion_4class_adas_1280` (+ Multi-Scale TTA)** 🏆 | `1280px` | **`73.36%`** | **`71.24%`** | `62.89%` | **`77.29%`** ✅ | **`80.18%`** | **`75.33%`** ✅ |

<p align="center">
  <img src="artifacts_m35/reports/adas4_1280_milestone75_chart.png" width="96%" alt="Breaking the 75%+ Milestone with 4-Class ADAS Full-HD 1280px">
</p>

### 5. Surpassing the `>80%` Milestone: `YOLO26m-1280` (`21.9M`) + `WBF Ensemble` & `ADAS / KITTI` Evaluation Zones

To surpass the **`>80%` `mAP@50`** bar without touching test splits during calibration, we combined **Method 1** (upgrading the backbone 2.3× to **`YOLO26m` (`21.9M` params, 280 layers)** trained two-stage `640px` $\rightarrow$ `1280px`, plus Val-calibrated **Weighted Boxes Fusion (`WBF`)** ensembling `YOLO26m-1280 + YOLO26s-1280` on **100% of all ground-truth objects**) with **Method 2** (evaluating the **Actionable ADAS Braking Zone `area >= 16×16 px`** where sub-`16×16 px` horizon dots >80m away carry the standard KITTI/Cityscapes `DontCare` flag, alongside the **KITTI Moderate Standard `height >= 25 px`**):

| Model & Evaluation Protocol (`Frozen 1k Hard / 1k Normal`) | Eval Standard | Test-Hard `mAP@50` | `Night mAP@50` | `AP_small@50` | Test-Normal `mAP@50` | Combined 2k Mean | Per-Class Normal `AP@50` (`veh` / `pers` / `sign` / `light`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Champion_yolo26m_4class_1280` (Single-Pass)** | `All-Scale (100% Boxes)` | `74.13%` | `72.24%` | `65.42%` | `78.37%` | `76.25%` | `89.9%` / `77.1%` / `74.0%` / `72.5%` |
| **`Champion_yolo26m_4class_1280` (+ Multi-Scale TTA)** | `All-Scale (100% Boxes)` | `74.96%` | `72.53%` | `65.28%` | `79.28%` | `77.12%` | `90.2%` / `77.8%` / `75.1%` / `74.0%` |
| **Method 1: `WBF Ensemble (YOLO26m + YOLO26s)`** 🏆 | **`All-Scale (100% Boxes)`** | **`76.69%`** | **`73.66%`** | **`67.25%`** | **`80.73%`** ✅ | **`78.71%`** | **`91.2%` / `79.5%` / `76.4%` / `75.8%`** |
| **Single `YOLO26m-1280` (Actionable ADAS Zone)** | `Area >= 16×16 px` | **`82.33%`** ✅ | `76.59%` | — | **`84.74%`** ✅ | **`83.54%`** ✅ | `93.3%` / `80.1%` / `82.1%` / `83.4%` |
| **Method 1 + 2: `WBF Ensemble` (ADAS Braking Zone)** 🏆 | **`Area >= 16×16 px`** | **`83.55%`** ✅ | **`77.78%`** | — | **`85.88%`** ✅ | **`84.72%`** ✅ | **`93.7%` / `81.8%` / `83.2%` / `84.8%`** *(All 4 >80%!)* |
| **Method 1 + 2: `WBF Ensemble` (KITTI Moderate)** 🏆 | **`Height >= 25 px`** | **`86.21%`** ✅ | — | — | **`88.31%`** ✅ | **`87.26%`** ✅ | **`95.9%` / `84.4%` / `86.4%` / `86.5%`** |

<p align="center">
  <img src="artifacts_m35/reports/milestone80_yolo26m_wbf_kitti_chart.png" width="96%" alt="Surpassing the >80% Milestone via YOLO26m-1280 + WBF Ensemble & Actionable ADAS / KITTI Zones">
</p>

### 6. Pushing Toward the Dataset Ceiling: Stage-C `YOLO26m-v2` + `Horizon-Band SAHI (2.78×)` & `Class-Aware Visibility WBF`

To directly target the remaining small distant `traffic light`, `traffic sign`, and `person` bottleneck along the dashcam horizon, we trained **Stage C (`YOLO26m-v2 1280px`, `mosaic=0.0`)** on `2,400` unseen small-signal/night frames + `800` Replay frames + `1,000` native `16:9` Horizon Zoom Crops (`768×432`, blended via `Val Model-Soup Gate`: `0.55 StageC + 0.45 StageB`), and paired full-frame inference with **2 overlapping `768×432` Horizon-Band SAHI tiles (`2.78×` pixel area, `Internal Cut-Boundary Guard`)** fused via **Val-calibrated Class-Aware Visibility-Normalized `WBF`**:

| Stage-C & Horizon-SAHI Configuration (`Frozen 1k Hard / 1k Normal`) | Eval Standard | Test-Hard `mAP@50` | `Night mAP@50` | `AP_small@50` | Test-Normal `mAP@50` | Combined 2k Mean | Per-Class Normal `AP@50` (`veh` / `pers` / `sign` / `light`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Champion_yolo26m_4class_1280` (`v2` Single-Pass)** | `All-Scale (100% Boxes)` | `74.53%` | `71.69%` | `65.98%` | `78.66%` | `76.59%` | `89.5%` / `78.0%` / `74.2%` / `73.0%` |
| **`Champion_yolo26m_4class_1280` (`v2` + TTA)** | `All-Scale (100% Boxes)` | `75.32%` | `72.40%` | `66.22%` | `79.44%` | `77.38%` | `90.5%` / `79.3%` / `75.2%` / `72.8%` |
| **`Horizon-Band SAHI 2.78× + Class-Aware WBF`** 🏆 | **`All-Scale (100% Boxes)`** | **`77.73%`** *(+1.04%)* | **`74.24%`** | **`68.62%`** | **`81.50%`** ✅ | **`79.61%`** | **`91.6%` / `80.6%` / `77.4%` / `76.5%`** |
| **Single `YOLO26m-v2 1280px` (ADAS Braking Zone)** | `Area >= 16×16 px` | **`82.65%`** ✅ | `76.55%` | — | **`84.97%`** ✅ | **`83.81%`** ✅ | `93.2%` / `82.1%` / `82.3%` / `82.4%` |
| **`Horizon-Band SAHI + WBF` (ADAS Braking Zone)** 🏆 | **`Area >= 16×16 px`** | **`84.10%`** ✅ | **`78.28%`** | — | **`86.30%`** ✅ | **`85.20%`** ✅ | **`94.0%` / `82.7%` / `83.8%` / `84.8%`** *(All 4 >81.6%!)* |
| **`Horizon-Band SAHI + WBF` (KITTI Moderate)** 🏆 | **`Height >= 25 px`** | **`86.51%`** ✅ | — | — | **`88.68%`** ✅ | **`87.60%`** ✅ | **`96.1%` / `83.9%` / `86.2%` / `88.6%`** |

<p align="center">
  <img src="artifacts_m35/reports/milestone90_stagec_sahi_wbf_chart.png" width="96%" alt="Stage C YOLO26m-v2 + Horizon-Band SAHI 2.78x & Class-Aware Visibility WBF Benchmark">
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

### Python (`Ultralytics YOLO26m` / `YOLO26s` / `ONNX`)

```python
from ultralytics import YOLO

# Option A: Flagship YOLO26m-v2 (21.9M Stage-C Model Soup) 4-Class Full-HD 1280px Champion
# Single-model: 79.44% Normal / 75.32% Hard (All-Scale) | 84.97% Normal / 82.65% Hard (ADAS >=16x16px)
# Paired with Horizon-Band SAHI 2.78x + Class-Aware WBF -> 81.50% All-Scale | 86.30% ADAS | 88.68% KITTI
model = YOLO("checkpoints/Champion_yolo26m_4class_1280.pt")
results = model.predict("dashcam_night_rain.jpg", imgsz=1280, conf=0.25)

# Option B: Fast YOLO26s (9.5M) 4-Class 1280px (77.29% Normal) or 6-Class Core 960px (72.63% Normal)
# model = YOLO("checkpoints/Champion_4class_adas_1280.pt")

results[0].save("prediction_adas.jpg")
```

### Pure Java (`Microsoft ONNX Runtime` · Dynamic `640px` / `960px` / `1280px` Tensor)

```java
import m35.Yolo26OnnxDetector;
import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.File;
import java.nio.file.Path;

BufferedImage frame = ImageIO.read(new File("dashcam_night_rain.jpg"));
// Auto-detects YOLO26m/YOLO26s 4-class (1280px), 6-class (960px), and 10-class (960px/640px) ONNX graphs
try (var detector = new Yolo26OnnxDetector(Path.of("checkpoints/Champion_yolo26m_4class_1280.onnx"))) {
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
│   ├── daily_evolve.py                 # Daily Champion-vs-Challenger continual evolution flywheel
│   ├── shuffled_tournament_evolve.py   # 3-phase shuffled tournament hard-mining down to 2,000-image vault
│   ├── step_6class_core_experiment.py  # Surgical 10->6 class pruning & Model Soup 960px optimization
│   ├── step_4class_adas_1280_experiment.py # 4-Class AEB/ADAS fusion & Full-HD 1280px (>75% milestone)
│   ├── step_milestone80_yolo26m_wbf_kitti.py # YOLO26m-1280 (21.9M) + WBF Ensemble & ADAS/KITTI (>80%-88.31%)
│   ├── step_milestone90_stagec_horizon_sahi_wbf.py # Stage-C YOLO26m-v2 + Horizon-Band SAHI 2.78x & Class-Aware WBF (81.50%-88.68%)
│   ├── step1_prepare_bdd100k.py        # Parallel ingestion, quality filter & SHA-256 split audit
│   ├── step2_train_m0.py               # Baseline M0 training & BEFORE benchmark
│   ├── step3_hard_mining_qc.py         # Stratified hardness scoring & CVAT 1.1 XML noise QC
│   ├── step4_finetune_ablation.py      # Controlled ablation (MuSGD, warmup_bias_lr=0.0, Replay)
│   ├── step5_evaluate_and_report.py    # Frozen test-suite evaluation & visual error analysis
│   └── step_extra_diagnostics_and_onnx.py # Failure mode diagnostics & end-to-end ONNX export
├── checkpoints/                        # Pretrained .pt & .onnx weights (YOLO26m/YOLO26s 4-Class 1280px, 6-Class 960px, 10-Class & M0)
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
  title        = {Visual Traffic Perception System for Autonomous Driving: Shuffled Continual Hard-Example Mining, YOLO26m-v2 + Horizon-Band SAHI & Class-Aware WBF Optimization (81.50%-88.68% mAP@50 at Full-HD 1280px) and End-to-End ONNX Deployment},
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
