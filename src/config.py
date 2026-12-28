"""
src/config.py -- Central configuration for the Federated Cardio project.

Supports:
  - "hybrid_multimodal" (default): 3-hospital multimodal FL combining real
        PTB-XL 12-lead ECG + demographics (H0, H1) and cardio_train.csv EHR (H2).
  - "ptbxl_multimodal": 3-hospital FL on PTB-XL alone partitioned by real clinical site.
  - "tabular": 3-hospital non-IID FL on cardio_train.csv alone (CardioMLP).
  - "cardiovascular_tabular", "image", "ecg_image", "multimodal" (MIMIC): legacy modes.
"""
import os

# -- Paths ---------------------------------------------------------------------
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")


def _first_existing(*candidates: str) -> str:
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0]


# Real local datasets (auto-resolve root paths or data/ paths)
CARDIO_CSV_PATH = _first_existing(
    os.path.join(PROJECT_DIR, "cardio_train.csv"),
    os.path.join(DATA_DIR, "tabular", "cardio_train.csv"),
)
DATA_PATH = CARDIO_CSV_PATH  # backwards-compatible alias

PTBXL_DIR = _first_existing(
    os.path.join(
        PROJECT_DIR,
        "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3",
    ),
    os.path.join(DATA_DIR, "ptb-xl"),
)
PTBXL_CACHE_DIR = os.path.join(DATA_DIR, "cache")

# -- Input mode ----------------------------------------------------------------
DATA_MODE = os.environ.get("DATA_MODE", "hybrid_multimodal")

RUNS_DIR = os.path.join(PROJECT_DIR, "runs")
EXPERIMENT_DIR = os.path.join(RUNS_DIR, DATA_MODE)
CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "checkpoints")
BASELINE_DIR = os.path.join(EXPERIMENT_DIR, "baseline")
FEDERATED_DIR = os.path.join(EXPERIMENT_DIR, "federated")

# -- Reproducibility -----------------------------------------------------------
SEED = 42

# -- Data Splitting ------------------------------------------------------------
TEST_SIZE = 0.20          # held-out test fraction for cardio_train.csv
VALIDATION_SIZE = 0.10    # validation fraction held out from training clients
NUM_CLIENTS = 3           # number of simulated hospitals
NON_IID = True            # True -> non-IID hospital split; False -> IID split

# -- Unified Clinical Tabular Schema -------------------------------------------
# 13 clinical features shared across cardio_train.csv and PTB-XL.
# Each feature is paired with an explicit binary observed flag -> 26 EHR inputs.
UNIFIED_CONTINUOUS_FEATURES = [
    "age_years",
    "height",
    "weight",
    "bmi",
    "ap_hi",
    "ap_lo",
    "pulse_pressure",
    "cholesterol",
    "gluc",
]
UNIFIED_BINARY_FEATURES = [
    "sex",     # harmonized: 0 = female, 1 = male
    "smoke",
    "alco",
    "active",
]
UNIFIED_EHR_FEATURES = UNIFIED_CONTINUOUS_FEATURES + UNIFIED_BINARY_FEATURES
UNIFIED_EHR_DIM = len(UNIFIED_EHR_FEATURES) * 2  # values + observed-feature mask

# -- ECG Waveform & Spectral Modality Settings ---------------------------------
ECG_LEADS = 12
ECG_SEQ_LEN = 1000           # 10 seconds at 100 Hz (records100)
ECG_SAMPLING_RATE = 100
SPEC_LEADS = (0, 1, 6, 10)   # orthogonal leads: I, II, V1, V5
SPEC_SIZE = 32               # 2D log-STFT spectrogram spatial size (32 x 32)
SPEC_N_FFT = 64
SPEC_HOP_LENGTH = 16

# -- Model Architecture --------------------------------------------------------
HIDDEN_DIMS = [64, 32]       # legacy CardioMLP hidden dims
DROPOUT = 0.25
EMBED_DIM = 128              # per-modality embedding dimension
FUSED_DIM = 256              # fused patient representation dimension
MODALITY_DROPOUT_PROB = 0.15 # training dropout on EHR/Spec for waveform-only robustness

# Legacy / MIMIC multimodal settings
MULTIMODAL = False
VITALS_SEQ_LEN = 64
VITALS_CHANNELS = 4
IMG_SIZE = 64
IMG_CHANNELS = 1

# Per-hospital modality availability: (has_ehr, has_ecg_1d, has_ecg_spec_2d)
HOSPITAL_MODALITIES = {
    0: (True, True, True),    # H0: Tertiary Cardiology Center (PTB-XL Site 0)
    1: (True, True, False),   # H1: Regional Cardiac Clinic (PTB-XL Sites 1+)
    2: (True, False, False),  # H2: Primary Care Clinic (cardio_train.csv EHR only)
}

# -- Legacy image & MIMIC paths (kept for backwards compatibility) -------------
IMAGE_ROOT = os.path.join(DATA_DIR, "images")
IMAGE_MANIFEST_PATH = os.path.join(DATA_DIR, "manifests", "image_manifest.csv")
IMAGE_PATH_COLUMN = "image_path"
IMAGE_LABEL_COLUMN = "label"

MIMIC_DB_DIR = os.path.join(DATA_DIR, "mimic-cxr-db")
MIMIC_ADMISSIONS_PATH = os.path.join(MIMIC_DB_DIR, "admissions.csv")
MIMIC_RADIOGRAPHS_PATH = os.path.join(MIMIC_DB_DIR, "radiographs.csv")
MIMIC_CHARTEVENTS_PATH = os.path.join(DATA_DIR, "mimic-iv", "icu", "chartevents.csv.gz")
MIMIC_CXR_ROOT = os.path.join(IMAGE_ROOT, "mimic-cxr-jpg")
MIMIC_COHORT_PATH = os.path.join(DATA_DIR, "manifests", "mimic_multimodal.csv")
MIMIC_VITALS_CACHE_PATH = os.path.join(DATA_DIR, "manifests", "mimic_vitals.npz")
MIMIC_TARGET_COLUMN = "Cardiomegaly"
MIMIC_MAX_SAMPLES = 5_000
MIMIC_CHARTEVENTS_CHUNK_SIZE = 1_000_000
MIMIC_VITAL_ITEM_IDS = {
    "heart_rate": (211, 220045),
    "spo2": (646, 220277),
    "sbp": (51, 220050, 220179),
    "dbp": (836, 220051, 220180),
}
KAGGLE_CARDIO_DIR = os.path.join(DATA_DIR, "cardiovascular_multimodal")
KAGGLE_CARDIO_CSV = os.path.join(KAGGLE_CARDIO_DIR, "cardiovascular_dataset.csv")
KAGGLE_ECG_IMAGE_ROOT = os.path.join(IMAGE_ROOT, "ecg_images")

# -- Training & Federated Hyperparameters --------------------------------------
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
BASELINE_EPOCHS = int(os.environ.get("BASELINE_EPOCHS", "15"))
LOCAL_EPOCHS = int(os.environ.get("LOCAL_EPOCHS", "2"))
NUM_ROUNDS = int(os.environ.get("NUM_ROUNDS", "12"))
EARLY_STOPPING_PATIENCE = 4
USE_POS_WEIGHT = True
FEDAVG_WEIGHT_POWER = 0.5    # sqrt(n_k) tempered weighting across disparate hospital sizes
THRESHOLD_START = 0.05
THRESHOLD_STOP = 0.95
THRESHOLD_STEP = 0.01


def get_device():
    """Select best available accelerator (CUDA > Apple MPS > CPU), with DEVICE env override."""
    import torch

    forced = os.environ.get("DEVICE", "").strip().lower()
    if forced:
        return torch.device(forced)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def refresh_experiment_paths(mode: str | None = None) -> None:
    """Update output directory globals when DATA_MODE is changed at runtime."""
    global DATA_MODE, EXPERIMENT_DIR, CHECKPOINT_DIR, BASELINE_DIR, FEDERATED_DIR
    if mode is not None:
        DATA_MODE = mode
    EXPERIMENT_DIR = os.path.join(RUNS_DIR, DATA_MODE)
    CHECKPOINT_DIR = os.path.join(EXPERIMENT_DIR, "checkpoints")
    BASELINE_DIR = os.path.join(EXPERIMENT_DIR, "baseline")
    FEDERATED_DIR = os.path.join(EXPERIMENT_DIR, "federated")
