"""
src/ptbxl_data.py -- Real Patient-Linked Multimodal Pipeline (PTB-XL + cardio_train.csv).

Builds zero-synthetic-data multimodal datasets for 3-hospital Federated Learning:
  - Hospital 0 (Tertiary Cardiology Center): PTB-XL Site 0 -> [EHR, 1D ECG, 2D Spec]
  - Hospital 1 (Regional Cardiac Clinic):    PTB-XL Sites 1+ -> [EHR, 1D ECG]
  - Hospital 2 (Primary Care Clinic):        cardio_train.csv -> [EHR CSV only]

Also provides `prepare_ptbxl_multimodal_data()` (pure PTB-XL 3-site FL),
a fast WFDB 100 Hz disk cache, a JSON-serializable `UnifiedTabularScaler`
(with explicit observed-feature masks), and inference-ready helpers used by `predict.py`.
"""
import ast
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import ConcatDataset, Dataset

import src.config as config


# ==============================================================================
# Fast WFDB Waveform Reader & Preprocessing
# ==============================================================================

def normalize_ecg_waveform(signal: np.ndarray) -> np.ndarray:
    """Normalize a 12-lead ECG signal to shape (12, ECG_SEQ_LEN) float32.

    Accepts either (T, 12) or (12, T). Resamples linearly if T != ECG_SEQ_LEN,
    applies per-lead z-score normalization, and clips extreme spikes to [-10, 10].
    """
    arr = np.asarray(signal, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D ECG array, got shape {arr.shape}")
    if arr.shape[0] != config.ECG_LEADS and arr.shape[1] == config.ECG_LEADS:
        arr = arr.T
    if arr.shape[0] != config.ECG_LEADS:
        raise ValueError(f"Expected {config.ECG_LEADS} leads, got shape {arr.shape}")

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.shape[1] != config.ECG_SEQ_LEN:
        # Linear interpolation to canonical 100 Hz (1000 samples over 10 s)
        x_old = np.linspace(0.0, 1.0, arr.shape[1], dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, config.ECG_SEQ_LEN, dtype=np.float32)
        resampled = np.empty((config.ECG_LEADS, config.ECG_SEQ_LEN), dtype=np.float32)
        for lead in range(config.ECG_LEADS):
            resampled[lead] = np.interp(x_new, x_old, arr[lead])
        arr = resampled

    mean = arr.mean(axis=1, keepdims=True)
    std = arr.std(axis=1, keepdims=True)
    std = np.where(std < 1e-5, 1.0, std)
    arr = np.clip((arr - mean) / std, -10.0, 10.0)
    return arr.astype(np.float32)


def read_wfdb_record(record_base_path: str) -> np.ndarray:
    """Read a WFDB ECG record (.hea + .dat) into normalized (12, 1000) float32.

    Uses a fast direct binary reader for standard 16-bit WFDB records and falls
    back to `wfdb.rdsamp` for any other format.
    """
    base = record_base_path
    for ext in (".hea", ".dat"):
        if base.endswith(ext):
            base = base[: -len(ext)]

    hea_path = base + ".hea"
    dat_path = base + ".dat"
    if not os.path.isfile(hea_path) or not os.path.isfile(dat_path):
        raise FileNotFoundError(f"WFDB files not found for record base: {base}")

    try:
        with open(hea_path, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        header = lines[0].split()
        n_sig = int(header[1])
        n_samples = int(header[3])

        gains = np.ones(n_sig, dtype=np.float32)
        baselines = np.zeros(n_sig, dtype=np.float32)
        all_fmt16 = True
        for i in range(n_sig):
            parts = lines[1 + i].split()
            fmt = parts[1].split("+")[0]
            if fmt != "16":
                all_fmt16 = False
                break
            gain_token = parts[2].split("/")[0]
            if "(" in gain_token:
                g_str, b_str = gain_token.split("(", 1)
                gains[i] = float(g_str) if float(g_str) != 0 else 200.0
                baselines[i] = float(b_str.rstrip(")"))
            else:
                gains[i] = float(gain_token) if float(gain_token) != 0 else 200.0
                baselines[i] = 0.0

        if all_fmt16 and n_sig == config.ECG_LEADS:
            raw = np.fromfile(dat_path, dtype="<i2")
            if raw.size == n_samples * n_sig:
                sig = raw.reshape(n_samples, n_sig).astype(np.float32)
                sig = (sig - baselines[None, :]) / gains[None, :]
                return normalize_ecg_waveform(sig)
    except Exception:
        pass

    # Fallback to official wfdb library
    import wfdb

    sig, _ = wfdb.rdsamp(base)
    return normalize_ecg_waveform(sig)


# ==============================================================================
# Unified Clinical Tabular Schema & Leakage-Free Scaler
# ==============================================================================

class UnifiedTabularScaler:
    """JSON-serializable scaler for the 13-feature unified clinical schema.

    Fits mean/std strictly on observed training values (obs_mask == 1).
    Transforms inputs into (N, 26) float32 = [scaled_values (13) || obs_mask (13)].
    Unobserved features are set to 0.0 with obs_mask = 0.0 (zero hallucination).
    """

    def __init__(
        self,
        means: Optional[Dict[str, float]] = None,
        stds: Optional[Dict[str, float]] = None,
    ):
        self.continuous = list(config.UNIFIED_CONTINUOUS_FEATURES)
        self.binary = list(config.UNIFIED_BINARY_FEATURES)
        self.features = list(config.UNIFIED_EHR_FEATURES)
        self.means: Dict[str, float] = means or {}
        self.stds: Dict[str, float] = stds or {}

    def fit(self, values: np.ndarray, obs_mask: np.ndarray) -> "UnifiedTabularScaler":
        self.means = {}
        self.stds = {}
        for idx, name in enumerate(self.features):
            if name in self.continuous:
                observed = values[obs_mask[:, idx] > 0.5, idx]
                if observed.size > 0:
                    mu = float(np.mean(observed))
                    sd = float(np.std(observed))
                    self.means[name] = mu
                    self.stds[name] = sd if sd > 1e-6 else 1.0
                else:
                    self.means[name] = 0.0
                    self.stds[name] = 1.0
        return self

    def transform(self, values: np.ndarray, obs_mask: np.ndarray) -> np.ndarray:
        vals = np.asarray(values, dtype=np.float32).copy()
        mask = (np.asarray(obs_mask, dtype=np.float32) > 0.5).astype(np.float32)
        scaled = np.zeros_like(vals, dtype=np.float32)
        for idx, name in enumerate(self.features):
            obs = mask[:, idx] > 0.5
            if name in self.continuous:
                mu = self.means.get(name, 0.0)
                sd = self.stds.get(name, 1.0)
                scaled[obs, idx] = np.clip((vals[obs, idx] - mu) / sd, -8.0, 8.0)
            else:
                scaled[obs, idx] = vals[obs, idx]
        return np.concatenate([scaled, mask], axis=1).astype(np.float32)

    def transform_dict(self, record: Dict[str, object]) -> Tuple[np.ndarray, bool]:
        """Convert a single clinical feature dict (partial or full) into (26,) float32.

        Automatically derives `bmi` and `pulse_pressure` if component fields exist.
        Returns `(ehr_vec_26, has_any_observed_feature)`.
        """
        r = {k.strip().lower(): v for k, v in record.items()}

        # Normalize common column aliases
        age_years = r.get("age_years")
        if age_years is None and r.get("age") is not None:
            raw_age = float(r["age"])
            # cardio_train stores age in days (~10,000-25,000), PTB-XL in years (<=300)
            if raw_age > 350:
                age_years = raw_age / 365.25
            elif raw_age >= 300:
                age_years = 90.0
            else:
                age_years = raw_age

        sex = r.get("sex")
        if sex is None and r.get("gender") is not None:
            g = r["gender"]
            if isinstance(g, str):
                g_low = g.strip().lower()
                sex = 1.0 if g_low in ("m", "male", "1") else (0.0 if g_low in ("f", "female", "0") else None)
            else:
                g_num = float(g)
                # cardio_train uses 1=female, 2=male
                sex = 0.0 if g_num == 1.0 else (1.0 if g_num == 2.0 else (g_num if g_num in (0.0, 1.0) else None))

        height = r.get("height")
        weight = r.get("weight")
        bmi = r.get("bmi")
        if bmi is None and height is not None and weight is not None:
            h_val, w_val = float(height), float(weight)
            if 100.0 <= h_val <= 230.0 and 25.0 <= w_val <= 220.0:
                bmi = w_val / ((h_val / 100.0) ** 2)

        ap_hi = r.get("ap_hi", r.get("systolic_bp"))
        ap_lo = r.get("ap_lo", r.get("diastolic_bp"))
        pulse_pressure = r.get("pulse_pressure")
        if pulse_pressure is None and ap_hi is not None and ap_lo is not None:
            pulse_pressure = float(ap_hi) - float(ap_lo)

        mapped = {
            "age_years": age_years,
            "height": height,
            "weight": weight,
            "bmi": bmi,
            "ap_hi": ap_hi,
            "ap_lo": ap_lo,
            "pulse_pressure": pulse_pressure,
            "cholesterol": r.get("cholesterol"),
            "gluc": r.get("gluc", r.get("glucose")),
            "sex": sex,
            "smoke": r.get("smoke"),
            "alco": r.get("alco"),
            "active": r.get("active"),
        }

        vals = np.zeros((1, len(self.features)), dtype=np.float32)
        obs = np.zeros((1, len(self.features)), dtype=np.float32)
        for idx, name in enumerate(self.features):
            val = mapped.get(name)
            if val is not None and val != "" and not (isinstance(val, float) and np.isnan(val)):
                vals[0, idx] = float(val)
                obs[0, idx] = 1.0

        has_any = bool(obs.sum() > 0)
        return self.transform(vals, obs)[0], has_any

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        payload = {
            "features": self.features,
            "continuous": self.continuous,
            "binary": self.binary,
            "means": self.means,
            "stds": self.stds,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "UnifiedTabularScaler":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(means=payload["means"], stds=payload["stds"])


# ==============================================================================
# PTB-XL Cache Builder & Tabular Harmonizers
# ==============================================================================

def _build_cardio_unified_arrays(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert cleaned cardio_train DataFrame into (values_13, obs_mask_13, labels)."""
    n = len(df)
    n_feat = len(config.UNIFIED_EHR_FEATURES)
    vals = np.zeros((n, n_feat), dtype=np.float32)
    obs = np.ones((n, n_feat), dtype=np.float32)

    col_map = {
        "age_years": df["age_years"].to_numpy(dtype=np.float32),
        "height": df["height"].to_numpy(dtype=np.float32),
        "weight": df["weight"].to_numpy(dtype=np.float32),
        "bmi": df["bmi"].to_numpy(dtype=np.float32),
        "ap_hi": df["ap_hi"].to_numpy(dtype=np.float32),
        "ap_lo": df["ap_lo"].to_numpy(dtype=np.float32),
        "pulse_pressure": df["pulse_pressure"].to_numpy(dtype=np.float32),
        "cholesterol": df["cholesterol"].to_numpy(dtype=np.float32),
        "gluc": df["gluc"].to_numpy(dtype=np.float32),
        "sex": df["gender"].to_numpy(dtype=np.float32),  # already 0=female, 1=male
        "smoke": df["smoke"].to_numpy(dtype=np.float32),
        "alco": df["alco"].to_numpy(dtype=np.float32),
        "active": df["active"].to_numpy(dtype=np.float32),
    }
    for idx, name in enumerate(config.UNIFIED_EHR_FEATURES):
        vals[:, idx] = col_map[name]
    labels = df["cardio"].to_numpy(dtype=np.float32)
    return vals, obs, labels


def _build_ptbxl_unified_arrays(meta: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Convert PTB-XL metadata into unified (values_13, obs_mask_13).

    Only truly observed demographics (age, sex, physiologically valid height/weight/bmi)
    have obs_mask = 1; outpatient lab/lifestyle features unavailable in PTB-XL have obs_mask = 0.
    """
    n = len(meta)
    n_feat = len(config.UNIFIED_EHR_FEATURES)
    vals = np.zeros((n, n_feat), dtype=np.float32)
    obs = np.zeros((n, n_feat), dtype=np.float32)

    feat_idx = {name: i for i, name in enumerate(config.UNIFIED_EHR_FEATURES)}

    # Age: PTB-XL caps HIPAA >89 as 300.0 -> clamp to 90.0
    age = pd.to_numeric(meta["age"], errors="coerce").to_numpy(dtype=np.float32)
    age = np.where(age >= 300.0, 90.0, age)
    valid_age = np.isfinite(age) & (age >= 1.0) & (age <= 110.0)
    vals[valid_age, feat_idx["age_years"]] = age[valid_age]
    obs[valid_age, feat_idx["age_years"]] = 1.0

    # Sex: PTB-XL uses 0=male, 1=female (verified empirically via median height: 174cm vs 160cm)
    # Harmonize to unified convention: 0=female, 1=male
    raw_sex = pd.to_numeric(meta["sex"], errors="coerce").to_numpy(dtype=np.float32)
    valid_sex = np.isin(raw_sex, [0.0, 1.0])
    vals[valid_sex, feat_idx["sex"]] = 1.0 - raw_sex[valid_sex]
    obs[valid_sex, feat_idx["sex"]] = 1.0

    # Height & Weight: filter out corrupted/implausible values
    height = pd.to_numeric(meta["height"], errors="coerce").to_numpy(dtype=np.float32)
    valid_h = np.isfinite(height) & (height >= 100.0) & (height <= 230.0)
    vals[valid_h, feat_idx["height"]] = height[valid_h]
    obs[valid_h, feat_idx["height"]] = 1.0

    weight = pd.to_numeric(meta["weight"], errors="coerce").to_numpy(dtype=np.float32)
    valid_w = np.isfinite(weight) & (weight >= 25.0) & (weight <= 220.0)
    vals[valid_w, feat_idx["weight"]] = weight[valid_w]
    obs[valid_w, feat_idx["weight"]] = 1.0

    # Derived BMI only where both height and weight are valid
    valid_bmi = valid_h & valid_w
    bmi = np.zeros(n, dtype=np.float32)
    bmi[valid_bmi] = weight[valid_bmi] / ((height[valid_bmi] / 100.0) ** 2)
    valid_bmi = valid_bmi & (bmi >= 12.0) & (bmi <= 70.0)
    vals[valid_bmi, feat_idx["bmi"]] = bmi[valid_bmi]
    obs[valid_bmi, feat_idx["bmi"]] = 1.0

    return vals, obs


def load_or_build_ptbxl_cache(
    ptbxl_dir: str = config.PTBXL_DIR,
    cache_dir: str = config.PTBXL_CACHE_DIR,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Load PTB-XL metadata and memory-mapped 100 Hz 12-lead waveforms.

    Builds `ptbxl_100hz_signals.npy` (float16, ~513 MB) and `ptbxl_100hz_meta.csv`
    on first run (~5-10 s), then reuses the cache instantly on subsequent runs.
    """
    db_path = os.path.join(ptbxl_dir, "ptbxl_database.csv")
    scp_path = os.path.join(ptbxl_dir, "scp_statements.csv")
    if not os.path.isfile(db_path) or not os.path.isfile(scp_path):
        raise FileNotFoundError(
            f"PTB-XL files not found in {ptbxl_dir!r}. Expected ptbxl_database.csv and scp_statements.csv."
        )

    os.makedirs(cache_dir, exist_ok=True)
    meta_cache = os.path.join(cache_dir, "ptbxl_100hz_meta.csv")
    sig_cache = os.path.join(cache_dir, "ptbxl_100hz_signals.npy")

    if os.path.isfile(meta_cache) and os.path.isfile(sig_cache):
        meta = pd.read_csv(meta_cache)
        signals = np.load(sig_cache, mmap_mode="r")
        if len(meta) == signals.shape[0] and signals.shape[1:] == (config.ECG_LEADS, config.ECG_SEQ_LEN):
            print(f"[PTB-XL] Loaded cached waveforms: {signals.shape} from {sig_cache}")
            return meta, signals

    print(f"[PTB-XL] Building 100 Hz waveform cache from {ptbxl_dir} ...")
    scp_df = pd.read_csv(scp_path, index_col=0)
    diag_map = scp_df[scp_df["diagnostic"] == 1.0]["diagnostic_class"].dropna().to_dict()

    db = pd.read_csv(db_path)
    keep_rows = []
    labels = []
    superclass_str = []

    for row in db.itertuples(index=False):
        codes = ast.literal_eval(row.scp_codes)
        classes = sorted({diag_map[k] for k in codes if k in diag_map})
        if not classes:
            continue
        # Binary CVD target: pure NORM = 0, any abnormal diagnostic superclass = 1
        label = 0 if classes == ["NORM"] else 1
        keep_rows.append(row)
        labels.append(label)
        superclass_str.append(",".join(classes))

    meta = pd.DataFrame(keep_rows).reset_index(drop=True)
    meta["label"] = np.asarray(labels, dtype=np.int64)
    meta["superclasses"] = superclass_str
    meta["cache_idx"] = np.arange(len(meta), dtype=np.int64)

    n = len(meta)
    signals = np.empty((n, config.ECG_LEADS, config.ECG_SEQ_LEN), dtype=np.float16)
    for i, rel_path in enumerate(meta["filename_lr"].tolist()):
        full_base = os.path.join(ptbxl_dir, rel_path)
        signals[i] = read_wfdb_record(full_base).astype(np.float16)
        if (i + 1) % 5000 == 0 or (i + 1) == n:
            print(f"[PTB-XL]   Cached {i + 1:,}/{n:,} ECG waveforms")

    tmp_sig = sig_cache + ".tmp.npy"
    np.save(tmp_sig, signals)
    os.replace(tmp_sig, sig_cache)
    meta.to_csv(meta_cache, index=False)
    print(f"[PTB-XL] Cache saved -> {sig_cache} ({signals.nbytes / 1e6:.1f} MB)")

    return meta, np.load(sig_cache, mmap_mode="r")


# ==============================================================================
# PyTorch Multimodal Dataset
# ==============================================================================

class MultimodalCardioDataset(Dataset):
    """Unified patient-level multimodal dataset supporting EHR CSV + 12-lead ECG.

    Each item returns `(x_ehr, x_ecg, mask, y)`:
      - x_ehr : (26,) float32       -- scaled features + observed flags
      - x_ecg : (12, 1000) float32  -- 12-lead ECG waveform (zeros when m_ecg == 0)
      - mask  : (3,) float32        -- [m_ehr, m_ecg_1d, m_ecg_spec_2d]
      - y     : () float32          -- binary CVD label (0=normal, 1=CVD)
    """

    def __init__(
        self,
        ehr: np.ndarray,
        mask: np.ndarray,
        labels: np.ndarray,
        cohort_ids: np.ndarray,
        ecg_signals: Optional[np.ndarray] = None,
        ecg_indices: Optional[np.ndarray] = None,
        modality_dropout_prob: float = 0.0,
    ):
        self.ehr = np.asarray(ehr, dtype=np.float32)
        self.mask = np.asarray(mask, dtype=np.float32)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.cohort_ids = np.asarray(cohort_ids, dtype=np.int64)
        self.ecg_signals = ecg_signals
        self.ecg_indices = (
            np.asarray(ecg_indices, dtype=np.int64)
            if ecg_indices is not None
            else np.full(len(self.labels), -1, dtype=np.int64)
        )
        self.modality_dropout_prob = float(modality_dropout_prob)
        self._zero_ecg = np.zeros((config.ECG_LEADS, config.ECG_SEQ_LEN), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def with_mask(
        self,
        new_mask: Tuple[float, float, float],
        modality_dropout_prob: float = 0.0,
    ) -> "MultimodalCardioDataset":
        """Return a view with a different modality mask (for missing-modality ablations)."""
        m = np.tile(np.asarray(new_mask, dtype=np.float32), (len(self), 1))
        return MultimodalCardioDataset(
            ehr=self.ehr,
            mask=m,
            labels=self.labels,
            cohort_ids=self.cohort_ids,
            ecg_signals=self.ecg_signals,
            ecg_indices=self.ecg_indices,
            modality_dropout_prob=modality_dropout_prob,
        )

    def __getitem__(self, idx: int):
        x_ehr = self.ehr[idx].copy()
        m = self.mask[idx].copy()

        has_ecg_data = (self.ecg_signals is not None) and (self.ecg_indices[idx] >= 0)
        if has_ecg_data and (m[1] > 0.5 or m[2] > 0.5):
            x_ecg = np.array(self.ecg_signals[self.ecg_indices[idx]], dtype=np.float32, copy=True)
        else:
            x_ecg = self._zero_ecg.copy()
            m[1] = 0.0
            m[2] = 0.0

        # Training-time modality dropout so global model generalizes to waveform-only
        # ([0, 1, 1] / [0, 1, 0]) and partial-modality inference.
        if self.modality_dropout_prob > 0.0 and m[1] > 0.5:
            if m[0] > 0.5 and np.random.random() < self.modality_dropout_prob:
                m[0] = 0.0
                x_ehr.fill(0.0)
            if m[2] > 0.5 and np.random.random() < self.modality_dropout_prob:
                m[2] = 0.0

        if m[0] <= 0.5:
            x_ehr.fill(0.0)

        return (
            torch.from_numpy(x_ehr),
            torch.from_numpy(x_ecg),
            torch.from_numpy(m),
            torch.tensor(self.labels[idx], dtype=torch.float32),
        )


@dataclass
class PreparedMultimodalData:
    """Structured container for multimodal centralized and federated training."""
    hospital_train_datasets: List[Dataset]
    hospital_names: List[str]
    validation_datasets: Dict[str, Dataset]
    validation_combined: Dataset
    test_datasets: Dict[str, Dataset]
    scaler: UnifiedTabularScaler
    n_ehr_features: int


# ==============================================================================
# Experiment Builders
# ==============================================================================

def prepare_hybrid_multimodal_data() -> PreparedMultimodalData:
    """Build the 3-hospital multimodal dataset from PTB-XL + cardio_train.csv.

    Hospital 0: PTB-XL Site 0 (folds 1-8)       -> EHR + 1D ECG + 2D Spec [1, 1, 1]
    Hospital 1: PTB-XL Sites 1+ (folds 1-8)     -> EHR + 1D ECG           [1, 1, 0]
    Hospital 2: cardio_train.csv (train split)  -> EHR CSV only           [1, 0, 0]

    Validation: PTB-XL fold 9 (patient-disjoint) + 10% stratified cardio_train val
    Test:       PTB-XL fold 10 (patient-disjoint) + 20% stratified cardio_train test
    """
    from src.data_utils import load_raw, clean, engineer_features

    # 1. Load & clean cardio_train.csv
    cardio_df = engineer_features(clean(load_raw(config.CARDIO_CSV_PATH)))
    c_train_full, c_test_df = train_test_split(
        cardio_df,
        test_size=config.TEST_SIZE,
        stratify=cardio_df["cardio"],
        random_state=config.SEED,
    )
    c_train_df, c_val_df = train_test_split(
        c_train_full,
        test_size=config.VALIDATION_SIZE,
        stratify=c_train_full["cardio"],
        random_state=config.SEED,
    )
    c_train_df = c_train_df.reset_index(drop=True)
    c_val_df = c_val_df.reset_index(drop=True)
    c_test_df = c_test_df.reset_index(drop=True)

    c_train_vals, c_train_obs, c_train_y = _build_cardio_unified_arrays(c_train_df)
    c_val_vals, c_val_obs, c_val_y = _build_cardio_unified_arrays(c_val_df)
    c_test_vals, c_test_obs, c_test_y = _build_cardio_unified_arrays(c_test_df)

    # 2. Load PTB-XL (patient-disjoint standard strat_fold split: 1-8 train, 9 val, 10 test)
    ptb_meta, ptb_signals = load_or_build_ptbxl_cache()
    p_train_meta = ptb_meta[ptb_meta["strat_fold"] <= 8].reset_index(drop=True)
    p_val_meta = ptb_meta[ptb_meta["strat_fold"] == 9].reset_index(drop=True)
    p_test_meta = ptb_meta[ptb_meta["strat_fold"] == 10].reset_index(drop=True)

    # Verify zero patient overlap across PTB-XL train/val/test
    train_pats = set(p_train_meta["patient_id"])
    val_pats = set(p_val_meta["patient_id"])
    test_pats = set(p_test_meta["patient_id"])
    assert train_pats.isdisjoint(test_pats), "Patient leakage between PTB-XL train and test!"
    assert train_pats.isdisjoint(val_pats), "Patient leakage between PTB-XL train and val!"
    assert val_pats.isdisjoint(test_pats), "Patient leakage between PTB-XL val and test!"

    p_train_vals, p_train_obs = _build_ptbxl_unified_arrays(p_train_meta)
    p_val_vals, p_val_obs = _build_ptbxl_unified_arrays(p_val_meta)
    p_test_vals, p_test_obs = _build_ptbxl_unified_arrays(p_test_meta)

    # 3. Fit UnifiedTabularScaler strictly on observed TRAINING values (both cohorts)
    all_train_vals = np.concatenate([c_train_vals, p_train_vals], axis=0)
    all_train_obs = np.concatenate([c_train_obs, p_train_obs], axis=0)
    scaler = UnifiedTabularScaler().fit(all_train_vals, all_train_obs)

    os.makedirs(config.EXPERIMENT_DIR, exist_ok=True)
    scaler_path = os.path.join(config.EXPERIMENT_DIR, "unified_scaler.json")
    scaler.save(scaler_path)
    print(f"[Hybrid] Unified tabular scaler saved -> {scaler_path}")

    c_train_ehr = scaler.transform(c_train_vals, c_train_obs)
    c_val_ehr = scaler.transform(c_val_vals, c_val_obs)
    c_test_ehr = scaler.transform(c_test_vals, c_test_obs)

    p_train_ehr = scaler.transform(p_train_vals, p_train_obs)
    p_val_ehr = scaler.transform(p_val_vals, p_val_obs)
    p_test_ehr = scaler.transform(p_test_vals, p_test_obs)

    # 4. Partition PTB-XL training folds by real clinical site -> H0 (Site 0) and H1 (Sites 1+)
    site_series = pd.to_numeric(p_train_meta["site"], errors="coerce")
    h0_sel = (site_series == 0.0).to_numpy()
    h1_sel = ~h0_sel

    def _make_ptb_ds(
        ehr_arr: np.ndarray,
        meta_df: pd.DataFrame,
        mask_tuple: Tuple[float, float, float],
        dropout_p: float = 0.0,
    ) -> MultimodalCardioDataset:
        n = len(meta_df)
        return MultimodalCardioDataset(
            ehr=ehr_arr,
            mask=np.tile(np.asarray(mask_tuple, dtype=np.float32), (n, 1)),
            labels=meta_df["label"].to_numpy(dtype=np.float32),
            cohort_ids=np.ones(n, dtype=np.int64),
            ecg_signals=ptb_signals,
            ecg_indices=meta_df["cache_idx"].to_numpy(dtype=np.int64),
            modality_dropout_prob=dropout_p,
        )

    def _make_cardio_ds(ehr_arr: np.ndarray, y_arr: np.ndarray) -> MultimodalCardioDataset:
        n = len(y_arr)
        return MultimodalCardioDataset(
            ehr=ehr_arr,
            mask=np.tile(np.asarray([1.0, 0.0, 0.0], dtype=np.float32), (n, 1)),
            labels=y_arr,
            cohort_ids=np.zeros(n, dtype=np.int64),
            ecg_signals=None,
            ecg_indices=None,
            modality_dropout_prob=0.0,
        )

    h0_mod = tuple(float(x) for x in config.HOSPITAL_MODALITIES[0])
    h1_mod = tuple(float(x) for x in config.HOSPITAL_MODALITIES[1])

    h0_ds = _make_ptb_ds(
        p_train_ehr[h0_sel],
        p_train_meta.loc[h0_sel].reset_index(drop=True),
        h0_mod,
        dropout_p=config.MODALITY_DROPOUT_PROB,
    )
    h1_ds = _make_ptb_ds(
        p_train_ehr[h1_sel],
        p_train_meta.loc[h1_sel].reset_index(drop=True),
        h1_mod,
        dropout_p=config.MODALITY_DROPOUT_PROB,
    )
    h2_ds = _make_cardio_ds(c_train_ehr, c_train_y)

    hospital_names = [
        "H0 (PTB-XL Site 0: EHR+1D+2D)",
        "H1 (PTB-XL Sites 1+: EHR+1D)",
        "H2 (Primary Care CSV: EHR Only)",
    ]

    # 5. Validation & Held-out Test Datasets
    val_ptb = _make_ptb_ds(p_val_ehr, p_val_meta, (1.0, 1.0, 1.0), dropout_p=0.0)
    val_cardio = _make_cardio_ds(c_val_ehr, c_val_y)
    val_combined = ConcatDataset([val_ptb, val_cardio])

    test_ptb_full = _make_ptb_ds(p_test_ehr, p_test_meta, (1.0, 1.0, 1.0), dropout_p=0.0)
    test_ptb_ehr_ecg = test_ptb_full.with_mask((1.0, 1.0, 0.0))
    test_ptb_ecg_only = test_ptb_full.with_mask((0.0, 1.0, 1.0))
    test_ptb_1d_only = test_ptb_full.with_mask((0.0, 1.0, 0.0))
    test_cardio = _make_cardio_ds(c_test_ehr, c_test_y)
    test_combined = ConcatDataset([test_ptb_full, test_cardio])

    print("\n[Hybrid] 3-Hospital Non-IID Heterogeneous Modality Split:")
    for name, ds in zip(hospital_names, [h0_ds, h1_ds, h2_ds]):
        print(f"  {name:34s} | {len(ds):6,} train | CVD rate: {ds.labels.mean():.3f}")
    print(f"  Validation : PTB-XL fold 9={len(val_ptb):,} | Cardio CSV={len(val_cardio):,}")
    print(f"  Held-out   : PTB-XL fold 10={len(test_ptb_full):,} | Cardio CSV={len(test_cardio):,}\n")

    return PreparedMultimodalData(
        hospital_train_datasets=[h0_ds, h1_ds, h2_ds],
        hospital_names=hospital_names,
        validation_datasets={
            "ptbxl_full": val_ptb,
            "cardio_csv": val_cardio,
        },
        validation_combined=val_combined,
        test_datasets={
            "combined": test_combined,
            "cardio_csv_only": test_cardio,
            "ptbxl_full": test_ptb_full,
            "ptbxl_ehr_ecg": test_ptb_ehr_ecg,
            "ptbxl_ecg_only": test_ptb_ecg_only,
            "ptbxl_1d_only": test_ptb_1d_only,
        },
        scaler=scaler,
        n_ehr_features=config.UNIFIED_EHR_DIM,
    )


def prepare_ptbxl_multimodal_data() -> PreparedMultimodalData:
    """Build pure PTB-XL 3-hospital FL split strictly by real recording `site`.

    Hospital 0: PTB-XL Site 0        -> [1, 1, 1] (EHR + 1D ECG + 2D Spec)
    Hospital 1: PTB-XL Site 1        -> [1, 1, 0] (EHR + 1D ECG)
    Hospital 2: PTB-XL Sites 2+      -> [1, 1, 0] (EHR + 1D ECG)
    """
    ptb_meta, ptb_signals = load_or_build_ptbxl_cache()
    p_train_meta = ptb_meta[ptb_meta["strat_fold"] <= 8].reset_index(drop=True)
    p_val_meta = ptb_meta[ptb_meta["strat_fold"] == 9].reset_index(drop=True)
    p_test_meta = ptb_meta[ptb_meta["strat_fold"] == 10].reset_index(drop=True)

    p_train_vals, p_train_obs = _build_ptbxl_unified_arrays(p_train_meta)
    p_val_vals, p_val_obs = _build_ptbxl_unified_arrays(p_val_meta)
    p_test_vals, p_test_obs = _build_ptbxl_unified_arrays(p_test_meta)

    scaler = UnifiedTabularScaler().fit(p_train_vals, p_train_obs)
    os.makedirs(config.EXPERIMENT_DIR, exist_ok=True)
    scaler.save(os.path.join(config.EXPERIMENT_DIR, "unified_scaler.json"))

    p_train_ehr = scaler.transform(p_train_vals, p_train_obs)
    p_val_ehr = scaler.transform(p_val_vals, p_val_obs)
    p_test_ehr = scaler.transform(p_test_vals, p_test_obs)

    site_series = pd.to_numeric(p_train_meta["site"], errors="coerce")
    h0_sel = (site_series == 0.0).to_numpy()
    h1_sel = (site_series == 1.0).to_numpy()
    h2_sel = ~(h0_sel | h1_sel)

    def _mk(ehr_arr, meta_df, mask_tuple, dropout_p=0.0):
        n = len(meta_df)
        return MultimodalCardioDataset(
            ehr=ehr_arr,
            mask=np.tile(np.asarray(mask_tuple, dtype=np.float32), (n, 1)),
            labels=meta_df["label"].to_numpy(dtype=np.float32),
            cohort_ids=np.ones(n, dtype=np.int64),
            ecg_signals=ptb_signals,
            ecg_indices=meta_df["cache_idx"].to_numpy(dtype=np.int64),
            modality_dropout_prob=dropout_p,
        )

    h0_ds = _mk(p_train_ehr[h0_sel], p_train_meta.loc[h0_sel].reset_index(drop=True), (1.0, 1.0, 1.0), config.MODALITY_DROPOUT_PROB)
    h1_ds = _mk(p_train_ehr[h1_sel], p_train_meta.loc[h1_sel].reset_index(drop=True), (1.0, 1.0, 0.0), config.MODALITY_DROPOUT_PROB)
    h2_ds = _mk(p_train_ehr[h2_sel], p_train_meta.loc[h2_sel].reset_index(drop=True), (1.0, 1.0, 0.0), config.MODALITY_DROPOUT_PROB)

    hospital_names = [
        "H0 (PTB-XL Site 0: EHR+1D+2D)",
        "H1 (PTB-XL Site 1: EHR+1D)",
        "H2 (PTB-XL Sites 2+: EHR+1D)",
    ]

    val_ptb = _mk(p_val_ehr, p_val_meta, (1.0, 1.0, 1.0))
    test_full = _mk(p_test_ehr, p_test_meta, (1.0, 1.0, 1.0))

    return PreparedMultimodalData(
        hospital_train_datasets=[h0_ds, h1_ds, h2_ds],
        hospital_names=hospital_names,
        validation_datasets={"ptbxl_full": val_ptb},
        validation_combined=val_ptb,
        test_datasets={
            "combined": test_full,
            "ptbxl_full": test_full,
            "ptbxl_ehr_ecg": test_full.with_mask((1.0, 1.0, 0.0)),
            "ptbxl_ecg_only": test_full.with_mask((0.0, 1.0, 1.0)),
            "ptbxl_1d_only": test_full.with_mask((0.0, 1.0, 0.0)),
        },
        scaler=scaler,
        n_ehr_features=config.UNIFIED_EHR_DIM,
    )
