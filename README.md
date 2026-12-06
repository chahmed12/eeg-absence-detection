<div align="center">

<img src="assets/eeg-banner-en.svg" alt="Automated Epileptic Absence Seizure Detection from Multi-Channel EEG" width="100%"/>

<br/>

**[English](README.md) · [Français](README.fr.md)**

<br/>

[![CI Pipeline](https://github.com/chahmed12/eeg-absence-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/chahmed12/eeg-absence-detection/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-88%25-brightgreen)](tests/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Gradient%20Boosting-02A676?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EEGNet-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Demo-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://eeg-absence-detection.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

![Patients](https://img.shields.io/badge/Cohort-19%20Patients%20%7C%2022%20Recordings-38BDF8?style=flat-square)
![Sampling](https://img.shields.io/badge/Sampling-256%20Hz-34D399?style=flat-square)
![Validation](https://img.shields.io/badge/Validation-Nested%20GroupKFold-F43F5E?style=flat-square)

**[Overview](#overview) · [Key Results](#key-results) · [Architecture](#architecture) · [Live Demo](#streamlit-demo--deployment) · [Quickstart](#installation--quickstart) · [Limitations](#limitations--roadmap)**

</div>

---

## Overview

This project performs **automated epileptic absence seizure detection** (~3 Hz generalized spike-and-wave discharges) from **multi-channel clinical EEG recordings**.

It bridges the gap between **window-level classification** and **clinical event detection**: sliding-window probabilities are post-processed causally to reconstruct seizure intervals (`start`, `end`) aligned with clinical annotations.

> [!IMPORTANT]
> **Core methodological focus: preventing data leakage.**
> With 2 s sliding windows and 50% overlap, a standard random split leaks adjacent windows across train and test (~0.87 optimistic F1). All headline metrics here are evaluated under **strictly nested patient-wise `GroupKFold`** (`P0` protocol): causal upstream filtering (`sosfilt`), inner-fold threshold & early-stopping calibration, and a single untouched outer test evaluation.

<table>
<tr>
<td align="center" width="25%"><h3>93.9%</h3>seizures detected (77/82)</td>
<td align="center" width="25%"><h3>4.46 s</h3>causal detection latency</td>
<td align="center" width="25%"><h3>4.55 / h</h3>causal false alarms</td>
<td align="center" width="25%"><h3>0.705</h3>pooled window F1</td>
</tr>
</table>

---

## Dataset & Problem

| Aspect | Details |
|---|---|
| **Format** | Raw multi-channel MATLAB MCOS `timetable` files (`*_0000d.mat`), parsed without MATLAB via [`src/io.py`](src/io.py) |
| **Annotations** | Clinical onset/offset timestamps (`Annotations MAJ.xlsx`) |
| **Cohort** | 19 annotated patients (82 seizures) across 22 recordings (9.23 h total, including 3 seizure-free recordings) |
| **Montages** | Heterogeneous 12–23 channels (EEG + auxiliary EMG / ECG / SLI); standardized onto **8 common EEG channels** |
| **Sampling Rate** | 256 Hz, zero missing values |
| **Class Imbalance** | **3.54%** seizure windows vs **96.46%** non-seizure |

> [!NOTE]
> Raw clinical recordings are **not** included in this repository for patient privacy. See [`data/README.md`](data/README.md). The Streamlit app includes an **autonomous synthetic EEG demo mode** so anyone can run and explore the interface immediately without clinical data.

---

## Architecture

<p align="center">
  <img src="report/figures/07_architecture_globale_en.svg" alt="Global P0 pipeline architecture: causal filtering, nested GroupKFold, LightGBM & EEGNet, causal post-processing, event evaluation" width="100%"/>
</p>

1. **Custom MCOS Parser & Caching** ([`src/io.py`](src/io.py)): extracts channel blocks from MATLAB `timetable` objects and caches preprocessed `float32` signals with automatic cache versioning (`v3_causal`).
2. **Causal Preprocessing** ([`src/preprocess.py`](src/preprocess.py)): 4th-order Butterworth bandpass (0.5–40 Hz) + 50 Hz notch filter using causal `sosfilt` initialized on the first sample (zero future leakage).
3. **Feature Engineering (260 features)** ([`src/features.py`](src/features.py)): time-domain statistics (line length, RMS, energy, skewness, kurtosis), frequency-domain PSD/band powers (Delta, Theta, Alpha, Beta, spectral entropy/centroid), Hjorth parameters, permutation entropy, wavelet energy, and inter-channel synchrony.
4. **Classical ML vs Deep Learning** ([`src/models.py`](src/models.py), [`src/deep_learning.py`](src/deep_learning.py)):
   - **Baseline (EXP-00)**: LightGBM on 260 engineered features across 8 common EEG channels.
   - **Compact DL (EXP-04)**: 1,489-parameter **EEGNet** on raw `(8, 512)` windows with fold-strict `FoldScaler` z-score normalization and inner-fold threshold calibration.
5. **Causal Event Post-Processing** ([`src/postprocess.py`](src/postprocess.py), [`src/evaluation.py`](src/evaluation.py)): sliding causal median smoothing, thresholding at $\tau^*$, minimum duration filtering, and ±2 s tolerance event matching.

<p align="center">
  <img src="report/figures/07_architecture_dl_eegnet_en.svg" alt="EEGNet architecture (EXP-04): 8x512 input, temporal conv, depthwise spatial conv, separable pointwise conv" width="100%"/>
</p>

---

## Key Results

### P0 Benchmark (Strictly Nested Patient-Wise 5-Fold GroupKFold)

| Experiment | Model | Window F1 | Seizure Detection | Causal FP/h | Causal Latency |
|---|---|---|:---:|:---:|:---:|
| **EXP-00** | **LightGBM (260 features)** | **0.700 ± 0.121** *(0.705 pooled)* | **93.9% (77/82)** | **4.55** | **4.46 s** |
| EXP-01 | Temporal 1D CNN | 0.488 ± 0.119 | 96.3% | 19.50 | 3.33 s |
| EXP-02 | Spatio-Temporal CNN | 0.527 ± 0.140 | 93.9% | 19.93 | 2.96 s |
| EXP-03 | EEGNet (fixed τ = 0.50) | 0.522 ± 0.100 | 93.9% | 11.48 | 1.19 s |
| **EXP-04** | **EEGNet (calibrated τ\* = 0.77 ± 0.15)** | **0.643 ± 0.077** | **93.9% (77/82)** | **8.88** | **3.86 s** |

- **Engineering Trade-off**: LightGBM EXP-00 is retained as the clinical reference (half as many false alarms: `4.55` vs `8.88` FP/h, higher window F1 `0.705`). EEGNet EXP-04 is retained for embedded monitoring (`5.96 KB` weights, `10.35 ms` vs `16.81 ms` end-to-end per 2 s window on CPU synthetic benchmark). Full 7-dimension analysis in [`report/EXPERIMENTS_LOG.md`](report/EXPERIMENTS_LOG.md) and [`report/RESULTS_SUMMARY.md`](report/RESULTS_SUMMARY.md).

---

## Streamlit Demo & Deployment

**Live Demo:** [eeg-absence-detection.streamlit.app](https://eeg-absence-detection.streamlit.app/) *(runs autonomously in synthetic demo mode without private clinical data)*

The interactive dashboard ([`app/streamlit_app.py`](app/streamlit_app.py)) covers the full workflow across **9 tabs**: **Cohort Timeline & Inventory**, **Patient Signal & Spectrogram Explorer**, **Multi-Patient & Event-Locked Comparison**, **Dataset Imbalance & Pearson Correlations**, **Models & Benchmarks (Classical ML, P0 EEGNet, CPU Latency, Window Sensitivity)**, **Real-Time Detection Replay & Live Pipeline Simulator**, **Explainability (Features & Scalp Topomap)**, **Window/Event Error Analysis**, and **Before vs. During Seizure Spectral Comparison**.

- **Autonomous Demo Mode**: if raw clinical files are not found locally, the app automatically generates a deterministic 6-patient synthetic 256 Hz EEG cohort with simulated ~3 Hz absence seizures, filtered and scored live.

```bash
# Run locally with lightweight demo dependencies
pip install -r requirements-demo.txt
streamlit run app/streamlit_app.py
```

### Deploy on Streamlit Community Cloud
1. Connect `chahmed12/eeg-absence-detection` on [share.streamlit.io](https://share.streamlit.io/).
2. Set **Main file path** to `app/streamlit_app.py` and **Python version** to `3.11`.
3. Streamlit Cloud always installs `requirements.txt` from the selected branch: for a fast, lightweight demo deploy, use a `deploy` branch where `requirements-demo.txt` replaces `requirements.txt` (no secrets or private data required).

<p align="center">
  <img src="assets/streamlit-overview.png" width="48%" alt="Streamlit overview"/>
  <img src="assets/streamlit-detection.png" width="48%" alt="Streamlit detection replay"/>
</p>

---

## Installation & Quickstart

### 1. Local Full Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Docker (Autonomous Streamlit Demo)
```bash
docker build -t eeg-absence-demo .
docker run --rm -p 8501:8501 eeg-absence-demo
# Open http://localhost:8501
```

### 3. Reproducible Pipeline (`run_pipeline.py`)
When clinical `.mat` + `Annotations MAJ.xlsx` are configured (`$env:EEG_DATA_DIR = "path/to/data"`):
```powershell
python run_pipeline.py --stage p0        # Run EXP-00..04 + export app predictions
python run_pipeline.py --stage verify    # Run P1 audit checks + end-to-end CPU benchmark
python run_pipeline.py --stage classic   # Run baseline LOPO / feature / window sensitivity scripts
```

### 4. Tests & Quality Checks
```powershell
python -m pytest tests -v --cov=src --cov-report=term-missing
```

---

## Repository Structure

```text
eeg-absence-detection/
├── .github/workflows/ci.yml   # Multi-OS CI (Ubuntu & Windows): Ruff lint, compileall, pytest + coverage
├── .streamlit/config.toml     # Streamlit theme & server configuration
├── app/streamlit_app.py       # 9-tab interactive dashboard (clinical + autonomous demo + live simulator)
├── src/                       # Modular library (io, preprocess, features, models, deep_learning, postprocess, evaluation, viz, demo)
├── scripts/                   # Reproducible experiment & benchmark scripts (step1 -> step6 P0)
├── tests/                     # Unit & integration test suite (including Streamlit AppTest)
├── notebooks/                 # Annotated exploration & modeling notebooks (01–06)
├── report/                    # Experiment logs (EXPERIMENTS_LOG.md, RESULTS_SUMMARY.md) & figures
├── Dockerfile                 # Containerized Streamlit demo
├── pyproject.toml             # Project metadata, pytest, coverage & Ruff config
├── requirements.txt           # Full research/training dependencies
├── requirements-demo.txt      # Lightweight dependencies for Streamlit Cloud / Docker demo
└── run_pipeline.py            # CLI orchestrator for classic, P0, and verification stages
```

---

## Limitations & Roadmap

- **Cohort Size**: 19 annotated patients (22 recordings / 9.23 h); external validation on public cohorts (e.g., CHB-MIT / TUH EEG) is a next step.
- **Clinical False Alarms**: `4.55` FP/h (LightGBM) shows strong recall (`93.9%`) but still requires clinical review rather than unattended alarming.
- **Retrospective Inner Calibration**: threshold $\tau^*$ is chosen strictly without outer test leakage, yet still optimizes retrospective inner-fold event metrics rather than prospective deployment.
- **Future Work**: CRF/HMM temporal decoding, external multi-center evaluation, and lightweight ONNX/TFLite export for EEGNet.

---

## Authors

**Cheikh Ahmed** · Computer Science Engineering Student, ENIT  
[![GitHub](https://img.shields.io/badge/GitHub-chahmed12-181717?style=flat-square&logo=github)](https://github.com/chahmed12)

**Yessine Adil** · Computer Science Engineering Student, ENIT  
[![GitHub](https://img.shields.io/badge/GitHub-YessineADIL-181717?style=flat-square&logo=github)](https://github.com/YessineADIL)

Licensed under [MIT](LICENSE)
