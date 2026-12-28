"""
demo_app.py -- Interactive Demo & Live Validation Server for Major Project Review.

Launch with:
    .venv/bin/python demo_app.py
Then open:
    http://127.0.0.1:8000

Provides:
  - Clinical-grade single-page interactive dashboard (demo_ui/index.html)
  - Real-time multimodal CVD prediction (Tabular CSV / 12-Lead ECG / Both)
    with live modality toggles, ECG waveform traces, and learned attention weights
  - Curated & random unseen held-out test patients (PTB-XL fold 10 & cardio_train test)
  - Live held-out validation runner across all missing-modality scenarios
  - Live 1-round 3-hospital Modality-Aware FedAvg simulator (zero raw data sharing)
  - Live pytest automated test suite runner
  - Direct access to saved training metrics and plots under runs/hybrid_multimodal/
"""
import copy
import io
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

import src.config as config
from src.data_utils import clean, engineer_features, load_raw
from src.evaluate import evaluate_model
from src.federated_agg import extract_modality_counts, modality_aware_fedavg
from src.multimodal_model import CardioMultimodalNet
from src.ptbxl_data import (
    MultimodalCardioDataset,
    UnifiedTabularScaler,
    _build_cardio_unified_arrays,
    _build_ptbxl_unified_arrays,
    load_or_build_ptbxl_cache,
    normalize_ecg_waveform,
    read_wfdb_record,
)
from federated_main import train_local

# ==============================================================================
# Global App State (loaded once at startup for instant demo responses)
# ==============================================================================

app = FastAPI(
    title="FedCardio Multimodal FL Demo",
    description="Interactive 3-Hospital Multimodal Federated Learning CVD Prediction Demo",
    version="1.0.0",
)

DEMO_UI_DIR = os.path.join(config.PROJECT_DIR, "demo_ui")
EXP_DIR = os.path.join(config.RUNS_DIR, "hybrid_multimodal")

STATE: Dict[str, Any] = {}


def _load_json_if_exists(path: str) -> Optional[Dict[str, Any]]:
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def _init_demo_state() -> None:
    if STATE.get("ready"):
        return

    device = torch.device("cpu")  # deterministic, fast single-sample & demo latency
    ckpt_path = os.path.join(EXP_DIR, "checkpoints", "best_validation_model.pt")
    scaler_path = os.path.join(EXP_DIR, "unified_scaler.json")
    if not os.path.isfile(ckpt_path) or not os.path.isfile(scaler_path):
        raise RuntimeError(
            "Trained model or scaler not found under runs/hybrid_multimodal/. "
            "Run baseline.py and federated_main.py first."
        )

    model = CardioMultimodalNet(n_ehr_features=config.UNIFIED_EHR_DIM).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()
    scaler = UnifiedTabularScaler.load(scaler_path)

    fed_metrics = _load_json_if_exists(os.path.join(EXP_DIR, "federated", "final_metrics.json")) or {}
    threshold = float(fed_metrics.get("threshold", 0.31))

    # Load held-out cardio_train test split (exact same seed/split as training!)
    cardio_df = engineer_features(clean(load_raw(config.CARDIO_CSV_PATH)))
    c_train_full, c_test_df = train_test_split(
        cardio_df,
        test_size=config.TEST_SIZE,
        stratify=cardio_df["cardio"],
        random_state=config.SEED,
    )
    c_train_df, _ = train_test_split(
        c_train_full,
        test_size=config.VALIDATION_SIZE,
        stratify=c_train_full["cardio"],
        random_state=config.SEED,
    )
    c_test_df = c_test_df.reset_index(drop=True)
    c_train_df = c_train_df.reset_index(drop=True)

    # Load PTB-XL cached waveforms & fold-10 held-out test set
    ptb_meta, ptb_signals = load_or_build_ptbxl_cache()
    p_train_meta = ptb_meta[ptb_meta["strat_fold"] <= 8].reset_index(drop=True)
    p_test_meta = ptb_meta[ptb_meta["strat_fold"] == 10].reset_index(drop=True)

    # Pre-transform held-out test tensors for instant live validation
    c_test_vals, c_test_obs, c_test_y = _build_cardio_unified_arrays(c_test_df)
    c_test_ehr = scaler.transform(c_test_vals, c_test_obs)
    p_test_vals, p_test_obs = _build_ptbxl_unified_arrays(p_test_meta)
    p_test_ehr = scaler.transform(p_test_vals, p_test_obs)

    test_cardio_ds = MultimodalCardioDataset(
        ehr=c_test_ehr,
        mask=np.tile([1.0, 0.0, 0.0], (len(c_test_y), 1)).astype(np.float32),
        labels=c_test_y,
        cohort_ids=np.zeros(len(c_test_y), dtype=np.int64),
    )
    test_ptb_ds = MultimodalCardioDataset(
        ehr=p_test_ehr,
        mask=np.tile([1.0, 1.0, 1.0], (len(p_test_meta), 1)).astype(np.float32),
        labels=p_test_meta["label"].to_numpy(dtype=np.float32),
        cohort_ids=np.ones(len(p_test_meta), dtype=np.int64),
        ecg_signals=ptb_signals,
        ecg_indices=p_test_meta["cache_idx"].to_numpy(dtype=np.int64),
    )

    # Build curated real held-out patient presets for 1-click reviewer demos
    presets = _build_curated_presets(c_test_df, p_test_meta, ptb_signals)

    STATE.update(
        {
            "ready": True,
            "device": device,
            "model": model,
            "scaler": scaler,
            "threshold": threshold,
            "ckpt_path": ckpt_path,
            "c_train_df": c_train_df,
            "c_test_df": c_test_df,
            "p_train_meta": p_train_meta,
            "p_test_meta": p_test_meta,
            "ptb_signals": ptb_signals,
            "test_cardio_ds": test_cardio_ds,
            "test_ptb_ds": test_ptb_ds,
            "presets": presets,
        }
    )


def _cardio_row_to_dict(row: pd.Series) -> Dict[str, Any]:
    return {
        "age_years": round(float(row["age_years"]), 1),
        "sex": int(row["gender"]),  # already harmonized 0=female, 1=male
        "height": round(float(row["height"]), 1),
        "weight": round(float(row["weight"]), 1),
        "ap_hi": int(row["ap_hi"]),
        "ap_lo": int(row["ap_lo"]),
        "cholesterol": int(row["cholesterol"]),
        "gluc": int(row["gluc"]),
        "smoke": int(row["smoke"]),
        "alco": int(row["alco"]),
        "active": int(row["active"]),
    }


def _ptb_row_to_dict(row: pd.Series) -> Dict[str, Any]:
    age = float(row["age"])
    if age >= 300.0:
        age = 90.0
    d: Dict[str, Any] = {
        "age_years": round(age, 1),
        "sex": int(1 - int(row["sex"])),  # harmonized: 0=female, 1=male
    }
    h = pd.to_numeric(row["height"], errors="coerce")
    w = pd.to_numeric(row["weight"], errors="coerce")
    if np.isfinite(h) and 100.0 <= h <= 230.0:
        d["height"] = round(float(h), 1)
    if np.isfinite(w) and 25.0 <= w <= 220.0:
        d["weight"] = round(float(w), 1)
    return d


def _build_curated_presets(
    c_test_df: pd.DataFrame,
    p_test_meta: pd.DataFrame,
    ptb_signals: np.ndarray,
) -> List[Dict[str, Any]]:
    presets = []

    # 1. Held-out Primary Care CSV - Low Risk (Normal)
    low_csv_pool = c_test_df[
        (c_test_df["cardio"] == 0)
        & (c_test_df["age_years"] <= 48)
        & (c_test_df["ap_hi"] <= 115)
        & (c_test_df["cholesterol"] == 1)
    ]
    low_csv = low_csv_pool.iloc[0] if len(low_csv_pool) else c_test_df[c_test_df["cardio"] == 0].iloc[0]
    presets.append({
        "id": "csv_normal",
        "title": "Primary Care CSV — Healthy Patient",
        "subtitle": "Held-out cardio_train.csv | Tabular EHR only [1, 0, 0]",
        "cohort": "cardio_csv",
        "ground_truth": 0,
        "ground_truth_label": "Normal (No CVD)",
        "clinical": _cardio_row_to_dict(low_csv),
        "ptb_cache_idx": None,
        "ecg_id": None,
        "superclasses": None,
    })

    # 2. Held-out Primary Care CSV - High Risk (CVD)
    high_csv = c_test_df[(c_test_df["cardio"] == 1) & (c_test_df["ap_hi"] >= 160) & (c_test_df["cholesterol"] >= 2)].iloc[0]
    presets.append({
        "id": "csv_cvd",
        "title": "Primary Care CSV — Hypertensive CVD",
        "subtitle": "Held-out cardio_train.csv | Tabular EHR only [1, 0, 0]",
        "cohort": "cardio_csv",
        "ground_truth": 1,
        "ground_truth_label": "Cardiovascular Disease (cardio=1)",
        "clinical": _cardio_row_to_dict(high_csv),
        "ptb_cache_idx": None,
        "ecg_id": None,
        "superclasses": None,
    })

    # 3. Held-out PTB-XL Fold 10 - Normal Sinus Rhythm (pure NORM, younger adult)
    norm_pool = p_test_meta[
        (p_test_meta["label"] == 0)
        & (p_test_meta["age"] <= 50)
        & p_test_meta["height"].notna()
        & p_test_meta["weight"].notna()
    ]
    norm_ptb = norm_pool.iloc[0] if len(norm_pool) else p_test_meta[p_test_meta["label"] == 0].iloc[0]
    presets.append({
        "id": "ptb_norm",
        "title": "Cardiology ECG — Normal Sinus Rhythm",
        "subtitle": f"Held-out PTB-XL Fold 10 (ecg_id={int(norm_ptb['ecg_id'])}) | Multimodal [1, 1, 1]",
        "cohort": "ptbxl",
        "ground_truth": 0,
        "ground_truth_label": "Normal ECG (NORM)",
        "clinical": _ptb_row_to_dict(norm_ptb),
        "ptb_cache_idx": int(norm_ptb["cache_idx"]),
        "ecg_id": int(norm_ptb["ecg_id"]),
        "superclasses": str(norm_ptb["superclasses"]),
    })

    # 4. Held-out PTB-XL Fold 10 - Myocardial Infarction (MI)
    mi_candidates = p_test_meta[p_test_meta["superclasses"] == "MI"]
    mi_ptb = mi_candidates.iloc[min(1, len(mi_candidates) - 1)]
    presets.append({
        "id": "ptb_mi",
        "title": "Cardiology ECG — Myocardial Infarction (MI)",
        "subtitle": f"Held-out PTB-XL Fold 10 (ecg_id={int(mi_ptb['ecg_id'])}) | Multimodal [1, 1, 1]",
        "cohort": "ptbxl",
        "ground_truth": 1,
        "ground_truth_label": "Abnormal CVD (MI)",
        "clinical": _ptb_row_to_dict(mi_ptb),
        "ptb_cache_idx": int(mi_ptb["cache_idx"]),
        "ecg_id": int(mi_ptb["ecg_id"]),
        "superclasses": str(mi_ptb["superclasses"]),
    })

    # 5. Held-out PTB-XL Fold 10 - Hypertrophy + ST/T Change (HYP, STTC)
    hyp_candidates = p_test_meta[p_test_meta["superclasses"].str.contains("HYP") & p_test_meta["superclasses"].str.contains("STTC")]
    hyp_ptb = hyp_candidates.iloc[0] if len(hyp_candidates) else p_test_meta[p_test_meta["label"] == 1].iloc[0]
    presets.append({
        "id": "ptb_hyp",
        "title": "Cardiology ECG — Hypertrophy & ST/T Change",
        "subtitle": f"Held-out PTB-XL Fold 10 (ecg_id={int(hyp_ptb['ecg_id'])}) | Multimodal [1, 1, 1]",
        "cohort": "ptbxl",
        "ground_truth": 1,
        "ground_truth_label": f"Abnormal CVD ({hyp_ptb['superclasses']})",
        "clinical": _ptb_row_to_dict(hyp_ptb),
        "ptb_cache_idx": int(hyp_ptb["cache_idx"]),
        "ecg_id": int(hyp_ptb["ecg_id"]),
        "superclasses": str(hyp_ptb["superclasses"]),
    })

    return presets


def _extract_lead_traces(signal_12x1000: np.ndarray) -> Dict[str, List[float]]:
    """Return downsampled (250-point) traces of the 4 diagnostic leads for smooth UI rendering."""
    lead_names = {0: "Lead I", 1: "Lead II", 6: "Lead V1", 10: "Lead V5"}
    traces = {}
    for idx, name in lead_names.items():
        # Downsample 1000 -> 250 (every 4th sample = 25 Hz visual trace over 10 s)
        traces[name] = [round(float(v), 3) for v in signal_12x1000[idx, ::4]]
    return traces


def _run_inference(
    clinical: Optional[Dict[str, Any]],
    ecg_signal: Optional[np.ndarray],
    use_ehr: bool,
    use_ecg: bool,
    use_spec: bool,
) -> Dict[str, Any]:
    model: CardioMultimodalNet = STATE["model"]
    scaler: UnifiedTabularScaler = STATE["scaler"]
    threshold: float = STATE["threshold"]
    device: torch.device = STATE["device"]

    has_ehr = False
    if use_ehr and clinical:
        x_ehr_np, has_ehr = scaler.transform_dict(clinical)
    else:
        x_ehr_np = np.zeros((config.UNIFIED_EHR_DIM,), dtype=np.float32)

    has_ecg = bool(use_ecg and ecg_signal is not None)
    has_spec = bool(use_spec and ecg_signal is not None)

    if has_ecg or has_spec:
        x_ecg_np = normalize_ecg_waveform(ecg_signal)
    else:
        x_ecg_np = np.zeros((config.ECG_LEADS, config.ECG_SEQ_LEN), dtype=np.float32)

    if not (has_ehr or has_ecg or has_spec):
        raise HTTPException(
            status_code=400,
            detail="Enable at least one available modality (Tabular EHR or ECG Waveform).",
        )

    mask_np = np.array([float(has_ehr), float(has_ecg), float(has_spec)], dtype=np.float32)
    x_ehr_t = torch.from_numpy(x_ehr_np).unsqueeze(0).to(device)
    x_ecg_t = torch.from_numpy(x_ecg_np).unsqueeze(0).to(device)
    mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(device)

    t0 = time.perf_counter()
    with torch.no_grad():
        logits, alpha = model(x_ehr_t, x_ecg_t, mask_t, return_attention=True)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    prob = float(torch.sigmoid(logits).item())
    pred = int(prob >= threshold)
    att = [round(float(v), 4) for v in alpha[0].cpu().numpy().tolist()]
    risk_tier = "High" if prob >= 0.70 else ("Moderate" if prob >= threshold else "Low")

    return {
        "cvd_probability": round(prob, 4),
        "prediction": pred,
        "label": "Cardiovascular Disease Detected" if pred == 1 else "Normal / Low CVD Risk",
        "risk_tier": risk_tier,
        "threshold": round(threshold, 2),
        "modality_mask": [int(has_ehr), int(has_ecg), int(has_spec)],
        "attention_weights": {
            "ehr": att[0],
            "ecg_1d": att[1],
            "ecg_2d_spec": att[2],
        },
        "latency_ms": round(latency_ms, 2),
        "ecg_traces": _extract_lead_traces(x_ecg_np) if (has_ecg or has_spec) else None,
    }


# ==============================================================================
# Pydantic Request Schemas
# ==============================================================================

class PredictRequest(BaseModel):
    clinical: Optional[Dict[str, Any]] = None
    ptb_cache_idx: Optional[int] = None
    use_ehr: bool = True
    use_ecg: bool = True
    use_spec: bool = True


class ValidateRequest(BaseModel):
    max_samples_per_cohort: int = 300


class SimulateRoundRequest(BaseModel):
    samples_per_hospital: int = 128
    local_epochs: int = 1


# ==============================================================================
# Routes
# ==============================================================================

@app.on_event("startup")
def startup_event() -> None:
    _init_demo_state()


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = os.path.join(DEMO_UI_DIR, "index.html")
    if not os.path.isfile(html_path):
        raise HTTPException(status_code=404, detail="demo_ui/index.html not found")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/overview")
def get_overview():
    _init_demo_state()
    baseline_suite = _load_json_if_exists(os.path.join(EXP_DIR, "baseline", "suite_metrics.json")) or {}
    fed_suite = _load_json_if_exists(os.path.join(EXP_DIR, "federated", "suite_metrics.json")) or {}
    rounds_log = _load_json_if_exists(os.path.join(EXP_DIR, "federated", "rounds_log.json")) or []
    local_hosp = _load_json_if_exists(os.path.join(EXP_DIR, "federated", "local_hospital_metrics.json")) or {}

    return {
        "model_name": "CardioMultimodalNet",
        "total_parameters": int(sum(p.numel() for p in STATE["model"].parameters())),
        "threshold": STATE["threshold"],
        "hospitals": [
            {
                "id": "H0",
                "name": "Hospital 0 — Tertiary Cardiology Center",
                "dataset": "PTB-XL Site 0 (folds 1–8)",
                "modalities": ["Tabular EHR", "12-Lead 1D ECG", "2D STFT Spectrogram"],
                "mask": [1, 1, 1],
                "train_samples": 7691,
                "cvd_rate": 0.579,
            },
            {
                "id": "H1",
                "name": "Hospital 1 — Regional Cardiac Clinic",
                "dataset": "PTB-XL Sites 1+ (folds 1–8)",
                "modalities": ["Tabular EHR", "12-Lead 1D ECG"],
                "mask": [1, 1, 0],
                "train_samples": 9393,
                "cvd_rate": 0.574,
            },
            {
                "id": "H2",
                "name": "Hospital 2 — Primary Care Clinic",
                "dataset": "cardio_train.csv (train split)",
                "modalities": ["Tabular EHR CSV (13 clinical features)"],
                "mask": [1, 0, 0],
                "train_samples": 49407,
                "cvd_rate": 0.495,
            },
        ],
        "baseline_suite": baseline_suite,
        "federated_suite": fed_suite,
        "rounds_log": rounds_log,
        "local_hospital_metrics": local_hosp,
        "plots": {
            "model_comparison": "/runs/hybrid_multimodal/federated/model_comparison.png",
            "accuracy_curve": "/runs/hybrid_multimodal/federated/accuracy_curve.png",
            "loss_curve": "/runs/hybrid_multimodal/federated/loss_curve.png",
            "confusion_matrix": "/runs/hybrid_multimodal/federated/confusion_matrix.png",
            "baseline_history": "/runs/hybrid_multimodal/baseline/training_history.png",
        },
    }


@app.get("/api/presets")
def get_presets():
    _init_demo_state()
    return {"presets": STATE["presets"]}


@app.get("/api/random-patient")
def get_random_patient(cohort: str = "ptbxl"):
    """Sample a random unseen held-out test patient for live reviewer validation."""
    _init_demo_state()
    rng = np.random.default_rng()
    if cohort == "cardio_csv":
        df = STATE["c_test_df"]
        idx = int(rng.integers(0, len(df)))
        row = df.iloc[idx]
        gt = int(row["cardio"])
        return {
            "id": f"rand_csv_{idx}",
            "title": f"Random Held-Out Primary Care Patient #{idx}",
            "subtitle": "Unseen cardio_train.csv 20% test split | [1, 0, 0]",
            "cohort": "cardio_csv",
            "ground_truth": gt,
            "ground_truth_label": "Cardiovascular Disease (cardio=1)" if gt == 1 else "Normal (cardio=0)",
            "clinical": _cardio_row_to_dict(row),
            "ptb_cache_idx": None,
            "ecg_id": None,
            "superclasses": None,
        }

    meta = STATE["p_test_meta"]
    idx = int(rng.integers(0, len(meta)))
    row = meta.iloc[idx]
    gt = int(row["label"])
    return {
        "id": f"rand_ptb_{int(row['ecg_id'])}",
        "title": f"Random Held-Out Cardiology Patient (ecg_id={int(row['ecg_id'])})",
        "subtitle": f"Unseen PTB-XL Fold 10 (patient_id={int(row['patient_id'])}) | [1, 1, 1]",
        "cohort": "ptbxl",
        "ground_truth": gt,
        "ground_truth_label": f"Abnormal CVD ({row['superclasses']})" if gt == 1 else "Normal ECG (NORM)",
        "clinical": _ptb_row_to_dict(row),
        "ptb_cache_idx": int(row["cache_idx"]),
        "ecg_id": int(row["ecg_id"]),
        "superclasses": str(row["superclasses"]),
    }


@app.post("/api/predict")
def api_predict(req: PredictRequest):
    _init_demo_state()
    ecg_sig = None
    if req.ptb_cache_idx is not None:
        signals = STATE["ptb_signals"]
        if req.ptb_cache_idx < 0 or req.ptb_cache_idx >= signals.shape[0]:
            raise HTTPException(status_code=400, detail="Invalid ptb_cache_idx")
        ecg_sig = np.array(signals[req.ptb_cache_idx], dtype=np.float32, copy=True)

    return _run_inference(
        clinical=req.clinical,
        ecg_signal=ecg_sig,
        use_ehr=req.use_ehr,
        use_ecg=req.use_ecg,
        use_spec=req.use_spec,
    )


@app.post("/api/predict-upload")
async def api_predict_upload(file: UploadFile = File(...)):
    """Upload a clinical .csv (predicts first row) or a 12-lead ECG .npy waveform."""
    _init_demo_state()
    content = await file.read()
    fname = (file.filename or "").lower()

    if fname.endswith(".npy"):
        arr = np.load(io.BytesIO(content))
        res = _run_inference(clinical=None, ecg_signal=arr, use_ehr=False, use_ecg=True, use_spec=True)
        res["source_file"] = file.filename
        return res

    if fname.endswith(".csv"):
        text = content.decode("utf-8", errors="ignore")
        first_line = text.splitlines()[0] if text.splitlines() else ""
        sep = ";" if first_line.count(";") > first_line.count(",") else ","
        df = pd.read_csv(io.StringIO(text), sep=sep)
        if df.empty:
            raise HTTPException(status_code=400, detail="Uploaded CSV is empty.")
        # Detect if numeric 12-lead waveform matrix vs clinical tabular CSV
        if df.shape[1] == 12 and df.shape[0] >= 100:
            arr = df.to_numpy(dtype=np.float32)
            res = _run_inference(clinical=None, ecg_signal=arr, use_ehr=False, use_ecg=True, use_spec=True)
            res["source_file"] = f"{file.filename} (detected 12-lead waveform)"
            return res
        row_dict = df.iloc[0].to_dict()
        res = _run_inference(clinical=row_dict, ecg_signal=None, use_ehr=True, use_ecg=False, use_spec=False)
        res["source_file"] = f"{file.filename} (row 0 of {len(df)})"
        res["parsed_clinical"] = {k: (None if pd.isna(v) else v) for k, v in row_dict.items()}
        return res

    raise HTTPException(status_code=400, detail="Please upload a .csv (clinical/waveform) or .npy (12-lead ECG) file.")


@app.post("/api/validate-live")
def api_validate_live(req: ValidateRequest):
    """Run live held-out validation across all missing-modality scenarios on demand."""
    _init_demo_state()
    model = STATE["model"]
    device = STATE["device"]
    thr = STATE["threshold"]
    cap = max(50, min(int(req.max_samples_per_cohort), 2158))

    rng = np.random.default_rng(config.SEED)
    c_ds = STATE["test_cardio_ds"]
    p_ds = STATE["test_ptb_ds"]

    c_idx = rng.choice(len(c_ds), size=min(cap, len(c_ds)), replace=False).tolist()
    p_idx = rng.choice(len(p_ds), size=min(cap, len(p_ds)), replace=False).tolist()

    t0 = time.perf_counter()
    scenarios = {
        "cardio_csv_only [1,0,0]": Subset(c_ds, c_idx),
        "ptbxl_full [1,1,1]": Subset(p_ds, p_idx),
        "ptbxl_ehr_ecg [1,1,0]": Subset(p_ds.with_mask((1.0, 1.0, 0.0)), p_idx),
        "ptbxl_ecg_only [0,1,1]": Subset(p_ds.with_mask((0.0, 1.0, 1.0)), p_idx),
        "ptbxl_1d_only [0,1,0]": Subset(p_ds.with_mask((0.0, 1.0, 0.0)), p_idx),
    }

    results = {}
    for name, ds in scenarios.items():
        results[name] = evaluate_model(model, ds, batch_size=128, device=device, threshold=thr)

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "threshold": thr,
        "samples_per_cohort": cap,
        "results": results,
    }


@app.post("/api/simulate-round")
def api_simulate_round(req: SimulateRoundRequest):
    """Run 1 real live federated round across 3 private hospital slices -> Modality-Aware FedAvg."""
    _init_demo_state()
    n_s = max(32, min(int(req.samples_per_hospital), 256))
    local_ep = max(1, min(int(req.local_epochs), 2))
    device = STATE["device"]
    scaler: UnifiedTabularScaler = STATE["scaler"]
    ptb_signals = STATE["ptb_signals"]

    t0 = time.perf_counter()
    # Work on a cloned copy so the deployed production model isn't mutated by demos
    global_model = copy.deepcopy(STATE["model"]).to(device)
    thr = STATE["threshold"]

    # Quick validation slice (150 PTB-XL + 150 Cardio)
    val_ptb = Subset(STATE["test_ptb_ds"], list(range(150)))
    val_csv = Subset(STATE["test_cardio_ds"], list(range(150)))
    before_ptb = evaluate_model(global_model, val_ptb, device=device, threshold=thr)
    before_csv = evaluate_model(global_model, val_csv, device=device, threshold=thr)

    # Sample private hospital training slices
    p_train = STATE["p_train_meta"]
    site_num = pd.to_numeric(p_train["site"], errors="coerce")
    h0_meta = p_train[site_num == 0.0].sample(n=n_s, random_state=int(time.time()) % 10000).reset_index(drop=True)
    h1_meta = p_train[site_num != 0.0].sample(n=n_s, random_state=int(time.time()) % 10000 + 1).reset_index(drop=True)
    h2_df = STATE["c_train_df"].sample(n=n_s, random_state=int(time.time()) % 10000 + 2).reset_index(drop=True)

    h0_v, h0_o = _build_ptbxl_unified_arrays(h0_meta)
    h1_v, h1_o = _build_ptbxl_unified_arrays(h1_meta)
    h2_v, h2_o, h2_y = _build_cardio_unified_arrays(h2_df)

    h0_ds = MultimodalCardioDataset(
        ehr=scaler.transform(h0_v, h0_o),
        mask=np.tile([1.0, 1.0, 1.0], (n_s, 1)).astype(np.float32),
        labels=h0_meta["label"].to_numpy(dtype=np.float32),
        cohort_ids=np.ones(n_s, dtype=np.int64),
        ecg_signals=ptb_signals,
        ecg_indices=h0_meta["cache_idx"].to_numpy(dtype=np.int64),
    )
    h1_ds = MultimodalCardioDataset(
        ehr=scaler.transform(h1_v, h1_o),
        mask=np.tile([1.0, 1.0, 0.0], (n_s, 1)).astype(np.float32),
        labels=h1_meta["label"].to_numpy(dtype=np.float32),
        cohort_ids=np.ones(n_s, dtype=np.int64),
        ecg_signals=ptb_signals,
        ecg_indices=h1_meta["cache_idx"].to_numpy(dtype=np.int64),
    )
    h2_ds = MultimodalCardioDataset(
        ehr=scaler.transform(h2_v, h2_o),
        mask=np.tile([1.0, 0.0, 0.0], (n_s, 1)).astype(np.float32),
        labels=h2_y,
        cohort_ids=np.zeros(n_s, dtype=np.int64),
    )

    hospitals = [
        ("H0 (PTB-XL Site 0: EHR+1D+2D)", h0_ds),
        ("H1 (PTB-XL Sites 1+: EHR+1D)", h1_ds),
        ("H2 (Primary Care CSV: EHR Only)", h2_ds),
    ]
    global_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}
    client_states = []
    client_counts = []
    hospital_logs = []

    for h_name, h_ds in hospitals:
        local_model = copy.deepcopy(global_model).to(device)
        local_model.load_state_dict(global_state)
        st, cnt, local_loss = train_local(
            model=local_model,
            dataset=h_ds,
            device=device,
            local_epochs=local_ep,
            batch_size=32,
            lr=2e-4,
            hospital_name=h_name,
            fl_round=1,
        )
        client_states.append(st)
        client_counts.append(cnt)
        # Measure L2 weight delta per encoder to prove zero drift on absent encoders
        ecg_delta = float(torch.norm(st["ecg_encoder.stem.0.weight"] - global_state["ecg_encoder.stem.0.weight"]).item())
        spec_delta = float(torch.norm(st["spec_encoder.conv.0.weight"] - global_state["spec_encoder.conv.0.weight"]).item())
        ehr_delta = float(torch.norm(st["ehr_encoder.input_proj.0.weight"] - global_state["ehr_encoder.input_proj.0.weight"]).item())
        hospital_logs.append({
            "hospital": h_name,
            "local_loss": round(float(local_loss), 4),
            "counts": cnt,
            "raw_records_sent_to_server": 0,
            "encoder_weight_deltas": {
                "ehr_encoder": round(ehr_delta, 5),
                "ecg_encoder": round(ecg_delta, 5),
                "spec_encoder": round(spec_delta, 5),
            },
        })

    agg_state = modality_aware_fedavg(client_states, client_counts, fallback_state_dict=global_state)
    global_model.load_state_dict(agg_state)

    after_ptb = evaluate_model(global_model, val_ptb, device=device, threshold=thr)
    after_csv = evaluate_model(global_model, val_csv, device=device, threshold=thr)

    return {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "raw_data_shared": 0,
        "parameters_communicated_per_hospital": int(sum(p.numel() for p in global_model.parameters())),
        "aggregation_routing": {
            "ecg_encoder.*": "Averaged strictly across H0 + H1 (H2 excluded: 0 ECG samples)",
            "spec_encoder.*": "Averaged strictly from H0 (H1 & H2 excluded: 0 Spec samples)",
            "ehr_encoder.* & fusion/classifier": "Tempered sqrt(n_k) FedAvg across H0 + H1 + H2",
        },
        "hospital_logs": hospital_logs,
        "validation_before": {
            "ptbxl_auc": round(before_ptb["roc_auc"], 4),
            "cardio_csv_auc": round(before_csv["roc_auc"], 4),
        },
        "validation_after": {
            "ptbxl_auc": round(after_ptb["roc_auc"], 4),
            "cardio_csv_auc": round(after_csv["roc_auc"], 4),
        },
    }


@app.post("/api/run-tests")
def api_run_tests():
    """Execute the automated pytest verification suite live for the reviewer."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", os.path.join(config.PROJECT_DIR, "tests", "test_pipeline.py")],
        capture_output=True,
        text=True,
        cwd=config.PROJECT_DIR,
    )
    return {
        "passed": proc.returncode == 0,
        "returncode": proc.returncode,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "output": (proc.stdout + "\n" + proc.stderr).strip(),
    }


# Serve generated plots under /runs
if os.path.isdir(config.RUNS_DIR):
    app.mount("/runs", StaticFiles(directory=config.RUNS_DIR), name="runs")


if __name__ == "__main__":
    import uvicorn

    _init_demo_state()
    print("\n" + "=" * 64)
    print("  FEDCARDIO INTERACTIVE DEMO READY")
    print("  Open in browser: http://127.0.0.1:8000")
    print("=" * 64 + "\n")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
