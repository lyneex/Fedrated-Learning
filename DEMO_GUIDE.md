# Major Project Review — Live Demo Guide

## 1. One-Command Launch
From the project root (`/Users/gouravnahar/Desktop/Major-Project`):

```bash
./run_demo.sh
```
*(or `.venv/bin/python demo_app.py`)*

Then open **http://127.0.0.1:8000** in Chrome/Safari.  
*(100% offline-capable — requires no internet connection during the presentation.)*

---

## 2. Suggested 5-Minute Live Demo Flow for Reviewers

### Minute 1 — **Tab 1: Overview & Results**
- Show the **3-Hospital Decentralized Topology**:
  - **H0 (Tertiary Cardiology Center — PTB-XL Site 0):** EHR + 12-Lead 1D ECG + 2D STFT Spectrogram (`[1, 1, 1]`)
  - **H1 (Regional Cardiac Clinic — PTB-XL Sites 1+):** EHR + 12-Lead 1D ECG (`[1, 1, 0]`)
  - **H2 (Primary Care Clinic — `cardio_train.csv`):** Tabular EHR CSV only (`[1, 0, 0]`)
- Point out the **Held-Out Test Benchmark (`15,883` unseen patients)**:
  - Federated global model achieves **0.9278 ROC-AUC** on PTB-XL multimodal (vs. 0.9210 centralized) and **0.7982 ROC-AUC** on pure outpatient CSV (vs. 0.7965 centralized), with **0.8201 combined ROC-AUC (`+0.0032` over centralized)**.
- Scroll down to show the saved convergence curves, confusion matrix, and model comparison bar chart.

### Minute 2–3 — **Tab 2: Live Patient Predictor (Best Interactive Moment)**
1. Start on the pre-loaded **Cardiology ECG — Myocardial Infarction (MI)** preset (unseen PTB-XL Fold 10 patient) — point out the real **4-lead ECG waveform trace**, the **ground truth match**, and the **learned modality attention weights**.
2. **Demonstrate Missing-Modality Resilience live:** Uncheck **Tabular EHR** (`mask` flips `[1, 1, 1] → [0, 1, 1]`) and **2D Spectrogram** (`→ [0, 1, 0]`) — show that the attention weight on EHR drops to **0.0%** and the model still predicts accurately from the waveform alone.
3. Click **Primary Care CSV — Hypertensive CVD** (`[1, 0, 0]`): show that the exact same global model handles tabular-only clinics with **100% EHR attention** and **no ECG required**.
4. Invite the reviewer to click **"Random Held-Out PTB-XL"** or **"Random Held-Out CSV"** (or change Systolic BP from `115` to `170`) to test the model live on any unseen patient!

### Minute 4 — **Tab 3: Live Federated Round Simulator**
- Click **"Simulate 1 Live Federated Round"**.
- Show the reviewer the audit table:
  - **Raw Patient Rows Sent to Server = `0`** across all 3 hospitals.
  - **`Δ spec_encoder = 0.00000`** on H1 and H2, and **`Δ ecg_encoder = 0.00000`** on H2 — live proof that absent encoders receive exact zero gradients and `Modality-Aware FedAvg` never dilutes cardiac weights with tabular-only clients.

### Minute 5 — **Tab 4: Reviewer Validation & Automated Tests**
- Click **"Run Live Validation"** (`500 patients / cohort`, ~4 s) to compute held-out accuracy, F1, and ROC-AUC live across all 5 modality masks.
- Click **"Run Automated Tests (9 checks)"** to run `pytest` live and display **9/9 PASSED**.

---

## 3. Quick Answers to Common Reviewer Questions
- **Q: Is any data synthetic?**  
  *No — 100% real clinical data from PhysioNet PTB-XL v1.0.3 (21,388 labeled 12-lead ECGs, 18,869 patients) and Kaggle `cardio_train.csv` (68,622 cleaned outpatient EHR rows). Unobserved EHR columns in PTB-XL are zero-masked with an explicit observed-feature mask rather than fabricated.*
- **Q: How do you prevent patient data leakage?**  
  *PTB-XL uses patient-disjoint `strat_fold` splits (folds 1–8 train, 9 validation, 10 held-out test — verified with strict `patient_id` disjoint assertions). `UnifiedTabularScaler` fits mean/std strictly on observed training rows only.*
- **Q: Why does Federated slightly beat Centralized here?**  
  *Two reasons: (1) `Modality-Aware FedAvg` prevents Hospital 2 (tabular-only) from diluting the ECG encoders, and (2) separate local updates across distinct hospital sites act as implicit regularization on the 1D/2D ECG CNNs while `GroupNorm` eliminates BatchNorm non-IID drift.*
- **Q: Can we also run it from the terminal without the browser?**  
  *Yes — `.venv/bin/python predict.py --csv cardio_train.csv --row 1` or `--ecg <ptbxl_record_path>`, and `.venv/bin/pytest -v tests/test_pipeline.py`.*
