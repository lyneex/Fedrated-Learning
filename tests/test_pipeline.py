"""
tests/test_pipeline.py -- End-to-End Automated Test Suite for Multimodal FL Cardio.

Verifies:
  1. UnifiedTabularScaler fit/transform, missing-feature masking, JSON round-trip, aliases
  2. Real PTB-XL WFDB waveform loading (100 Hz and 500 Hz automatic resampling)
  3. CardioMultimodalNet forward & exact zero-gradient isolation for every modality mask
  4. Modality-Aware FedAvg aggregation math (absent clients have 0.0 weight on missing encoders)
  5. End-to-end 1-round federated loop + live CSV-only, ECG-only, and multimodal inference
"""
import copy
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest
import torch

import src.config as config
from src.federated_agg import extract_modality_counts, modality_aware_fedavg
from src.multimodal_model import CardioMultimodalNet
from src.ptbxl_data import (
    MultimodalCardioDataset,
    UnifiedTabularScaler,
    normalize_ecg_waveform,
    read_wfdb_record,
)
from predict import predict_patient


def test_unified_scaler_masking_and_json_roundtrip(tmp_path):
    vals = np.array(
        [
            [50.0, 170.0, 70.0, 24.2, 120.0, 80.0, 40.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            [70.0, 160.0, 80.0, 31.2, 160.0, 100.0, 60.0, 3.0, 2.0, 0.0, 1.0, 0.0, 0.0],
            [60.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    obs = np.array(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],  # partial PTB-XL style record
        ],
        dtype=np.float32,
    )
    scaler = UnifiedTabularScaler().fit(vals, obs)
    # Continuous mean for height must ignore the unobserved 0.0 in row 2
    assert abs(scaler.means["height"] - 165.0) < 1e-4

    out = scaler.transform(vals, obs)
    assert out.shape == (3, config.UNIFIED_EHR_DIM)
    # Row 2 unobserved features must remain exact 0.0 with obs_mask == 0.0
    assert np.all(out[2, 1:9] == 0.0)
    assert np.all(out[2, 14:22] == 0.0)
    assert out[2, 13] == 1.0  # age_years observed

    # JSON save/load round-trip
    save_path = str(tmp_path / "scaler.json")
    scaler.save(save_path)
    loaded = UnifiedTabularScaler.load(save_path)
    out2 = loaded.transform(vals, obs)
    assert np.allclose(out, out2)

    # Alias handling (cardio_train age in days & gender 1=female, 2=male)
    vec_csv, has_any = loaded.transform_dict(
        {"age": 20089, "gender": 2, "height": 175, "weight": 80, "ap_hi": 140, "ap_lo": 90}
    )
    assert has_any
    assert vec_csv.shape == (config.UNIFIED_EHR_DIM,)
    # sex index in binary features -> index 9 in values, index 9+13=22 in mask
    assert vec_csv[9] == 1.0 and vec_csv[22] == 1.0
    # Derived bmi and pulse_pressure must be marked observed
    assert vec_csv[13 + 3] == 1.0  # bmi observed
    assert vec_csv[13 + 6] == 1.0  # pulse_pressure observed


def test_real_ptbxl_wfdb_reading_100hz_and_500hz():
    rec100 = os.path.join(config.PTBXL_DIR, "records100", "00000", "00001_lr")
    rec500 = os.path.join(config.PTBXL_DIR, "records500", "00000", "00001_hr")
    if not os.path.isfile(rec100 + ".hea"):
        pytest.skip("PTB-XL dataset not present on disk")

    sig100 = read_wfdb_record(rec100)
    sig500 = read_wfdb_record(rec500)
    assert sig100.shape == (12, 1000)
    assert sig500.shape == (12, 1000)
    assert np.isfinite(sig100).all() and np.isfinite(sig500).all()
    assert sig100.dtype == np.float32


@pytest.mark.parametrize(
    "mask_vec,active_encoders,inactive_encoders",
    [
        ([1.0, 0.0, 0.0], ["ehr_encoder"], ["ecg_encoder", "spec_encoder"]),
        ([0.0, 1.0, 0.0], ["ecg_encoder"], ["ehr_encoder", "spec_encoder"]),
        ([0.0, 1.0, 1.0], ["ecg_encoder", "spec_encoder"], ["ehr_encoder"]),
        ([1.0, 1.0, 0.0], ["ehr_encoder", "ecg_encoder"], ["spec_encoder"]),
        ([1.0, 1.0, 1.0], ["ehr_encoder", "ecg_encoder", "spec_encoder"], []),
    ],
)
def test_multimodal_net_forward_and_zero_grad_isolation(mask_vec, active_encoders, inactive_encoders):
    torch.manual_seed(0)
    model = CardioMultimodalNet(n_ehr_features=config.UNIFIED_EHR_DIM)
    x_ehr = torch.randn(4, config.UNIFIED_EHR_DIM)
    x_ecg = torch.randn(4, config.ECG_LEADS, config.ECG_SEQ_LEN)
    mask = torch.tensor([mask_vec] * 4, dtype=torch.float32)

    logits = model(x_ehr, x_ecg, mask)
    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()

    loss = logits.pow(2).mean()
    loss.backward()

    for enc_name in active_encoders:
        grads = [p.grad for p in getattr(model, enc_name).parameters() if p.requires_grad]
        assert any(g is not None and g.abs().sum().item() > 0 for g in grads), f"{enc_name} had no grad"

    for enc_name in inactive_encoders:
        grads = [p.grad for p in getattr(model, enc_name).parameters() if p.requires_grad]
        assert all(g is None or g.abs().sum().item() == 0 for g in grads), f"{enc_name} leaked grad"


def test_modality_aware_fedavg_excludes_absent_clients():
    base = CardioMultimodalNet(n_ehr_features=config.UNIFIED_EHR_DIM)
    s0 = copy.deepcopy(base.state_dict())
    s1 = copy.deepcopy(base.state_dict())
    s2 = copy.deepcopy(base.state_dict())

    # Set distinct constant values per client for easy exact verification
    for k, v in s0.items():
        if v.is_floating_point() and ".stft." not in k:
            s0[k] = torch.full_like(v, 10.0)
            s1[k] = torch.full_like(v, 20.0)
            s2[k] = torch.full_like(v, 100.0)

    counts = [
        {"total": 100, "ehr": 100, "ecg": 100, "spec": 100},  # H0: all 3
        {"total": 300, "ehr": 300, "ecg": 300, "spec": 0},    # H1: EHR + 1D ECG
        {"total": 900, "ehr": 900, "ecg": 0, "spec": 0},      # H2: EHR only
    ]
    agg = modality_aware_fedavg([s0, s1, s2], counts, weight_power=0.5)

    # spec_encoder: ONLY H0 had spec -> must equal 10.0 exactly (not diluted by H1/H2!)
    spec_key = next(k for k in agg if k.startswith("spec_encoder.conv.") and agg[k].is_floating_point())
    assert torch.allclose(agg[spec_key], torch.full_like(agg[spec_key], 10.0), atol=1e-5)

    # ecg_encoder: H0 (100) + H1 (300) linear weighted -> (100*10 + 300*20)/400 = 17.5 (H2 excluded!)
    ecg_key = next(k for k in agg if k.startswith("ecg_encoder.stem.") and agg[k].is_floating_point())
    assert torch.allclose(agg[ecg_key], torch.full_like(agg[ecg_key], 17.5), atol=1e-5)

    # classifier: sqrt-tempered across H0 (10), H1 (sqrt(300)), H2 (30)
    w0, w1, w2 = np.sqrt(100), np.sqrt(300), np.sqrt(900)
    expected_shared = (w0 * 10.0 + w1 * 20.0 + w2 * 100.0) / (w0 + w1 + w2)
    clf_key = next(k for k in agg if k.startswith("classifier.") and agg[k].is_floating_point())
    assert torch.allclose(agg[clf_key], torch.full_like(agg[clf_key], float(expected_shared)), atol=1e-4)


def test_end_to_end_federated_step_and_predict_cli_api():
    torch.manual_seed(42)
    np.random.seed(42)

    # Build tiny synthetic in-memory datasets matching the 3-hospital schema
    n = 16
    sigs = np.random.randn(n * 2, 12, 1000).astype(np.float32)
    h0 = MultimodalCardioDataset(
        ehr=np.random.randn(n, config.UNIFIED_EHR_DIM).astype(np.float32),
        mask=np.tile([1.0, 1.0, 1.0], (n, 1)).astype(np.float32),
        labels=np.random.randint(0, 2, size=n).astype(np.float32),
        cohort_ids=np.ones(n, dtype=np.int64),
        ecg_signals=sigs,
        ecg_indices=np.arange(0, n, dtype=np.int64),
        modality_dropout_prob=0.15,
    )
    h1 = MultimodalCardioDataset(
        ehr=np.random.randn(n, config.UNIFIED_EHR_DIM).astype(np.float32),
        mask=np.tile([1.0, 1.0, 0.0], (n, 1)).astype(np.float32),
        labels=np.random.randint(0, 2, size=n).astype(np.float32),
        cohort_ids=np.ones(n, dtype=np.int64),
        ecg_signals=sigs,
        ecg_indices=np.arange(n, 2 * n, dtype=np.int64),
    )
    h2 = MultimodalCardioDataset(
        ehr=np.random.randn(n, config.UNIFIED_EHR_DIM).astype(np.float32),
        mask=np.tile([1.0, 0.0, 0.0], (n, 1)).astype(np.float32),
        labels=np.random.randint(0, 2, size=n).astype(np.float32),
        cohort_ids=np.zeros(n, dtype=np.int64),
    )

    assert extract_modality_counts(h0) == {"total": 16, "ehr": 16, "ecg": 16, "spec": 16}
    assert extract_modality_counts(h1) == {"total": 16, "ehr": 16, "ecg": 16, "spec": 0}
    assert extract_modality_counts(h2) == {"total": 16, "ehr": 16, "ecg": 0, "spec": 0}

    from federated_main import train_local

    global_model = CardioMultimodalNet(n_ehr_features=config.UNIFIED_EHR_DIM)
    device = torch.device("cpu")
    c_states, c_counts = [], []
    for i, ds in enumerate([h0, h1, h2]):
        local = copy.deepcopy(global_model)
        st, cnt, loss = train_local(local, ds, device, local_epochs=1, batch_size=8, lr=1e-3, hospital_name=f"H{i}", fl_round=1)
        assert np.isfinite(loss)
        c_states.append(st)
        c_counts.append(cnt)

    global_model.load_state_dict(modality_aware_fedavg(c_states, c_counts))

    # Verify predict_patient works for CSV-only, ECG-only, and Multimodal
    scaler = UnifiedTabularScaler(
        means={k: 0.0 for k in config.UNIFIED_CONTINUOUS_FEATURES},
        stds={k: 1.0 for k in config.UNIFIED_CONTINUOUS_FEATURES},
    )
    res_csv = predict_patient(global_model, scaler, clinical_record={"age_years": 60, "sex": 1, "ap_hi": 150, "ap_lo": 95}, device=device)
    res_ecg = predict_patient(global_model, scaler, ecg_waveform=sigs[0], device=device)
    res_both = predict_patient(global_model, scaler, clinical_record={"age_years": 60, "sex": 1}, ecg_waveform=sigs[0], device=device)

    assert res_csv["modality_mask"] == [1, 0, 0]
    assert res_ecg["modality_mask"] == [0, 1, 1]
    assert res_both["modality_mask"] == [1, 1, 1]
    for r in (res_csv, res_ecg, res_both):
        assert 0.0 <= r["cvd_probability"] <= 1.0
        assert r["prediction"] in (0, 1)
