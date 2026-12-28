# Multimodal Federated Learning for Cardiovascular Disease Prediction

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Flower FL](https://img.shields.io/badge/Flower-FL-ffd43b.svg)](https://flower.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A decentralized, privacy-preserving multimodal deep learning framework that simulates **3 heterogeneous hospitals** training a shared global cardiovascular disease (CVD) prediction model **without exchanging raw patient data**.

Using **100% real patient data** from **PTB-XL v1.0.3** (21,388 labeled 12-lead ECG waveforms + patient demographics) and **`cardio_train.csv`** (68,622 cleaned outpatient clinical EHR records), the unified global model accurately predicts cardiovascular risk from:
- **Tabular clinical CSV records only** (`m = [1, 0, 0]`)
- **12-lead ECG time-series waveforms only** (`m = [0, 1, 1]` / `[0, 1, 0]`)
- **Combined clinical demographics + 12-lead ECG waveforms** (`m = [1, 1, 1]`)

---

## Architecture & Hospital Simulation

### 1. Three Heterogeneous Simulated Hospitals (Zero Raw Data Sharing)
| Hospital Node | Real Private Dataset | Available Modalities | Presence Mask `m` | Train Samples |
| :--- | :--- | :--- | :---: | ---: |
| **Hospital 0** *(Tertiary Cardiology Center)* | PTB-XL Site 0 (`strat_fold` 1–8) | Unified Clinical EHR + 12-Lead 1D ECG + 2D STFT Spectrogram | `[1, 1, 1]` | 7,691 |
| **Hospital 1** *(Regional Cardiac Clinic)* | PTB-XL Sites 1+ (`strat_fold` 1–8) | Unified Clinical EHR + 12-Lead 1D ECG | `[1, 1, 0]` | 9,393 |
| **Hospital 2** *(Primary Care Clinic)* | `cardio_train.csv` (train split) | Full 13-Feature Clinical EHR CSV only | `[1, 0, 0]` | 49,407 |

### 2. Presence-Masked Gated Multimodal Network (`CardioMultimodalNet`)
- **`TabularEHREncoder` (Residual MLP + LayerNorm):** Processes the unified 13-feature clinical schema paired with an explicit 13-bit observed-feature mask (`26` inputs), so unobserved fields in PTB-XL are zero-masked rather than fabricated.
- **`ECG1DResNetEncoder` (Multi-Scale 1D-ResNet + GroupNorm):** Extracts morphological & rhythm embeddings from raw 12-lead ECG signals `(12, 1000)` at 100 Hz. Uses `GroupNorm` (zero `BatchNorm` running-stat drift across non-IID hospitals).
- **`ECG2DSpectrogramEncoder` (Deterministic STFT + 2D-CNN + GroupNorm):** Computes log-magnitude 2D time-frequency spectrograms on-the-fly from 4 orthogonal diagnostic leads (`I, II, V1, V5`) natively on CPU/MPS/CUDA.
- **`GatedPresenceFusion`:** Active-row sparse computation guarantees exact zero gradients on absent encoders; masked attention weights (`-inf` for unavailable streams) + presence mask `m ∈ {0, 1}³` fuse available modalities into a shared 256-d patient representation.

### 3. Modality-Aware Federated Averaging (`src/federated_agg.py`)
- `ecg_encoder.*` weights aggregate **only across hospitals with active ECG data** (`H0`, `H1`).
- `spec_encoder.*` weights aggregate **only across hospitals with active 2D spectrogram data** (`H0`).
- Shared layers (`ehr_encoder`, `gate_net`, `fusion`, `classifier`) aggregate across all hospitals with tempered `sqrt(n_k)` weighting so the larger primary-care tabular clinic does not drown out cardiology centers.

---

## Verified Held-Out Test Results (`hybrid_multimodal`)

Evaluated on **15,883 strictly held-out patients** (patient-disjoint PTB-XL `strat_fold == 10` = 2,158 encounters + 20% stratified `cardio_train.csv` = 13,725 encounters):

| Held-Out Test Scenario | Modality Mask | N | Centralized ROC-AUC | Federated (`ModalityAwareFedAvg`) ROC-AUC | Federated F1 | Federated Acc |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| **Combined Held-Out Test** | Mixed | 15,883 | 0.8169 | **0.8201** | **0.7573** | **73.58%** |
| **Tabular CSV Only (`cardio_train.csv`)** | `[1, 0, 0]` | 13,725 | 0.7965 | **0.7982** | **0.7384** | **72.00%** |
| **PTB-XL Full Multimodal (EHR + 1D + 2D)** | `[1, 1, 1]` | 2,158 | 0.9210 | **0.9278** | **0.8643** | **83.64%** |
| **PTB-XL EHR + 1D ECG** | `[1, 1, 0]` | 2,158 | 0.9200 | **0.9277** | **0.8640** | **83.60%** |
| **PTB-XL Waveform Only (1D + 2D, no EHR)** | `[0, 1, 1]` | 2,158 | 0.9221 | **0.9239** | **0.8602** | **83.69%** |
| **PTB-XL 1D ECG Only (no EHR, no 2D)** | `[0, 1, 0]` | 2,158 | 0.9221 | **0.9239** | **0.8602** | **83.78%** |

Generated plots and artifacts are saved under `runs/hybrid_multimodal/`:
- `runs/hybrid_multimodal/federated/accuracy_curve.png`
- `runs/hybrid_multimodal/federated/loss_curve.png`
- `runs/hybrid_multimodal/federated/confusion_matrix.png`
- `runs/hybrid_multimodal/federated/model_comparison.png`
- `runs/hybrid_multimodal/checkpoints/best_validation_model.pt`
- `runs/hybrid_multimodal/unified_scaler.json`

---

## Quickstart

### 1. Environment Setup
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Centralized Baseline & 3-Hospital Federated Training
```bash
# Default mode: hybrid_multimodal (PTB-XL + cardio_train.csv)
python baseline.py --mode hybrid_multimodal --epochs 8
python federated_main.py --mode hybrid_multimodal --rounds 8 --local-epochs 2

# Optional single-cohort modes:
python federated_main.py --mode ptbxl_multimodal   # Pure PTB-XL across real clinical sites
python federated_main.py --mode tabular            # Pure cardio_train.csv 3-hospital non-IID
```

### 3. Live Prediction on CSV, ECG Waveform, or Both (`predict.py`)
```bash
# Tabular clinical CSV row only (m = [1, 0, 0])
python predict.py --csv cardio_train.csv --row 1

# Clinical JSON features only (m = [1, 0, 0])
python predict.py --json '{"age_years": 63, "sex": 1, "ap_hi": 165, "ap_lo": 100, "cholesterol": 3}'

# 12-lead ECG waveform only (m = [0, 1, 1])
python predict.py --ecg ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/records100/00000/00001_lr

# Full multimodal: demographics + 12-lead ECG waveform (m = [1, 1, 1])
python predict.py --json '{"age_years": 65, "sex": 1, "height": 175, "weight": 82}' \
                  --ecg ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/records100/00000/00001_lr
```

### 4. Run Automated Tests
```bash
pytest -v tests/test_pipeline.py
```

---

## Repository Structure
```
├── cardio_train.csv                 # Outpatient clinical tabular EHR dataset (70,000 rows)
├── ptb-xl-...-1.0.3/                # PTB-XL 12-lead ECG waveforms & metadata (ignored by Git)
├── data/cache/                      # Fast memory-mapped 100 Hz PTB-XL cache (auto-generated)
├── baseline.py                      # Centralized baseline trainer & cohort evaluation
├── federated_main.py                # 3-hospital Modality-Aware FedAvg simulation runner
├── predict.py                       # Live multimodal inference CLI (CSV, ECG, or both)
├── tests/test_pipeline.py           # Automated unit & end-to-end integration test suite
└── src/
    ├── config.py                    # Paths, hyperparameters, device selection, hospital modalities
    ├── ptbxl_data.py                # PTB-XL WFDB loader/cache, UnifiedTabularScaler, MultimodalCardioDataset
    ├── multimodal_model.py          # CardioMultimodalNet (EHR + 1D-ResNet + 2D-STFT + Gated Fusion)
    ├── federated_agg.py             # Modality-Aware FedAvg aggregation
    ├── data_utils.py                # cardio_train cleaning/feature engineering & mode dispatcher
    ├── evaluate.py                  # Unified batch forward, validation macro-AUC, cohort test suite
    ├── model.py                     # Model factory, CardioMLP, checkpoint helpers
    ├── client.py                    # Flower NumPyClient hospital implementation
    ├── server.py                    # Flower strategy helpers
    └── visualize.py                 # Training, convergence, confusion matrix, and comparison plots
```
