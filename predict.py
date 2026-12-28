"""
predict.py -- End-to-End Multimodal Cardiovascular Disease Risk Inference CLI.

Uses the trained federated global model (`CardioMultimodalNet`) to predict CVD
risk from ANY combination of available patient inputs:
  1. Tabular clinical CSV row or JSON dictionary         -> mask [1, 0, 0]
  2. 12-lead ECG time-series waveform (.hea/.dat/.npy)   -> mask [0, 1, 1]
  3. Both clinical tabular + ECG waveform together       -> mask [1, 1, 1]

Examples
--------
  # 1) Tabular CSV patient (cardio_train.csv row 0)
  python predict.py --csv cardio_train.csv --row 0

  # 2) Clinical JSON values only
  python predict.py --json '{"age_years": 63, "sex": 1, "ap_hi": 165, "ap_lo": 100, "cholesterol": 3}'

  # 3) 12-lead ECG waveform only (WFDB .hea/.dat record)
  python predict.py --ecg ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/records100/00000/00001_lr

  # 4) Full multimodal (demographics + ECG waveform)
  python predict.py --json '{"age_years": 65, "sex": 1, "height": 175, "weight": 82}' \
                    --ecg ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3/records100/00000/00001_lr
"""
import argparse
import json
import os
import sys
from typing import Any, Dict, Optional

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import torch

import src.config as config
from src.multimodal_model import CardioMultimodalNet
from src.ptbxl_data import UnifiedTabularScaler, normalize_ecg_waveform, read_wfdb_record


def load_ecg_input(ecg_path: str) -> np.ndarray:
    """Load an ECG waveform from WFDB (.hea/.dat), NumPy (.npy), or CSV into (12, 1000) float32."""
    if ecg_path.endswith(".npy"):
        return normalize_ecg_waveform(np.load(ecg_path))
    if ecg_path.endswith(".csv"):
        arr = np.loadtxt(ecg_path, delimiter=",")
        return normalize_ecg_waveform(arr)
    return read_wfdb_record(ecg_path)


def load_csv_row(csv_path: str, row_idx: int = 0) -> Dict[str, Any]:
    """Load a single patient row from a comma- or semicolon-delimited clinical CSV."""
    with open(csv_path, "r", encoding="utf-8") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    df = pd.read_csv(csv_path, sep=sep)
    if row_idx < 0 or row_idx >= len(df):
        raise IndexError(f"Row index {row_idx} out of bounds for {csv_path} ({len(df)} rows)")
    return df.iloc[row_idx].to_dict()


def load_trained_bundle(
    mode: str = "hybrid_multimodal",
    checkpoint_path: Optional[str] = None,
    scaler_path: Optional[str] = None,
    device: Optional[torch.device] = None,
):
    """Load the trained CardioMultimodalNet, UnifiedTabularScaler, and decision threshold."""
    exp_dir = os.path.join(config.RUNS_DIR, mode)
    ckpt = checkpoint_path or os.path.join(exp_dir, "checkpoints", "best_validation_model.pt")
    if not os.path.isfile(ckpt):
        fallback = os.path.join(exp_dir, "baseline", "baseline_model.pt")
        if os.path.isfile(fallback):
            ckpt = fallback
        else:
            raise FileNotFoundError(
                f"No trained checkpoint found at {ckpt!r}. Run federated_main.py or baseline.py first."
            )

    sc_path = scaler_path or os.path.join(exp_dir, "unified_scaler.json")
    if not os.path.isfile(sc_path):
        raise FileNotFoundError(f"Unified tabular scaler not found at {sc_path!r}.")

    threshold = 0.50
    metrics_path = os.path.join(exp_dir, "federated", "final_metrics.json")
    if os.path.isfile(metrics_path):
        with open(metrics_path, "r", encoding="utf-8") as f:
            threshold = float(json.load(f).get("threshold", 0.50))

    dev = device or config.get_device()
    model = CardioMultimodalNet(n_ehr_features=config.UNIFIED_EHR_DIM).to(dev)
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    scaler = UnifiedTabularScaler.load(sc_path)
    return model, scaler, threshold, dev, ckpt


def predict_patient(
    model: CardioMultimodalNet,
    scaler: UnifiedTabularScaler,
    clinical_record: Optional[Dict[str, Any]] = None,
    ecg_waveform: Optional[np.ndarray] = None,
    use_spectrogram: bool = True,
    threshold: float = 0.50,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run multimodal CVD inference for one patient given EHR, ECG, or both."""
    if clinical_record is None and ecg_waveform is None:
        raise ValueError("Provide at least one modality: clinical_record or ecg_waveform.")

    dev = device or next(model.parameters()).device

    if clinical_record is not None:
        x_ehr_np, has_ehr = scaler.transform_dict(clinical_record)
    else:
        x_ehr_np = np.zeros((config.UNIFIED_EHR_DIM,), dtype=np.float32)
        has_ehr = False

    if ecg_waveform is not None:
        x_ecg_np = normalize_ecg_waveform(ecg_waveform)
        has_ecg = True
        has_spec = bool(use_spectrogram)
    else:
        x_ecg_np = np.zeros((config.ECG_LEADS, config.ECG_SEQ_LEN), dtype=np.float32)
        has_ecg = False
        has_spec = False

    if not (has_ehr or has_ecg):
        raise ValueError("No valid clinical features or ECG waveform were observed.")

    mask_np = np.array([float(has_ehr), float(has_ecg), float(has_spec)], dtype=np.float32)

    x_ehr_t = torch.from_numpy(x_ehr_np).unsqueeze(0).to(dev)
    x_ecg_t = torch.from_numpy(x_ecg_np).unsqueeze(0).to(dev)
    mask_t = torch.from_numpy(mask_np).unsqueeze(0).to(dev)

    model.eval()
    with torch.no_grad():
        logit = model(x_ehr_t, x_ecg_t, mask_t).item()
    prob = float(1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0))))
    pred = int(prob >= threshold)
    risk_tier = "High" if prob >= 0.70 else ("Moderate" if prob >= 0.40 else "Low")

    active_modalities = [
        name
        for name, on in [("Tabular EHR", has_ehr), ("1D ECG Waveform", has_ecg), ("2D ECG Spectrogram", has_spec)]
        if on
    ]
    return {
        "cvd_probability": round(prob, 4),
        "prediction": pred,
        "label": "Cardiovascular Disease Detected" if pred == 1 else "Normal / Low CVD Risk",
        "risk_tier": risk_tier,
        "threshold": round(float(threshold), 2),
        "modality_mask": [int(has_ehr), int(has_ecg), int(has_spec)],
        "active_modalities": active_modalities,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multimodal CVD prediction from CSV and/or ECG waveforms.")
    parser.add_argument("--mode", type=str, default="hybrid_multimodal", help="Experiment mode directory")
    parser.add_argument("--checkpoint", type=str, default=None, help="Explicit model checkpoint .pt path")
    parser.add_argument("--scaler", type=str, default=None, help="Explicit unified_scaler.json path")
    parser.add_argument("--csv", type=str, default=None, help="Path to clinical CSV file")
    parser.add_argument("--row", type=int, default=0, help="Row index in --csv (default: 0)")
    parser.add_argument("--json", type=str, default=None, help="Inline JSON dict of clinical features")
    parser.add_argument("--ecg", type=str, default=None, help="Path to WFDB record (.hea/.dat base), .npy, or .csv waveform")
    parser.add_argument("--no-spec", action="store_true", help="Disable 2D spectrogram branch (use 1D ECG only)")
    parser.add_argument("--threshold", type=float, default=None, help="Override decision threshold")
    args = parser.parse_args()

    model, scaler, default_thr, dev, ckpt = load_trained_bundle(
        mode=args.mode,
        checkpoint_path=args.checkpoint,
        scaler_path=args.scaler,
    )
    threshold = args.threshold if args.threshold is not None else default_thr

    clinical_record = None
    if args.csv:
        clinical_record = load_csv_row(args.csv, args.row)
    if args.json:
        extra = json.loads(args.json)
        clinical_record = {**(clinical_record or {}), **extra}

    ecg_waveform = load_ecg_input(args.ecg) if args.ecg else None

    result = predict_patient(
        model=model,
        scaler=scaler,
        clinical_record=clinical_record,
        ecg_waveform=ecg_waveform,
        use_spectrogram=not args.no_spec,
        threshold=threshold,
        device=dev,
    )
    result["checkpoint"] = ckpt
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
