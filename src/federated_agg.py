"""
src/federated_agg.py -- Modality-Aware Federated Averaging (FedAvg).

In heterogeneous multimodal federated learning, hospitals lack subsets of
modalities (e.g., Hospital 2 has tabular EHR CSV only and zero ECG waveforms).
Standard FedAvg averages untouched encoder weights from absent-modality clients
with updated encoder weights from active clients, diluting ECG learning.

Modality-Aware FedAvg routes parameter aggregation by encoder prefix:
  - ecg_encoder.*   -> averaged ONLY over clients with active 1D ECG samples
  - spec_encoder.*  -> averaged ONLY over clients with active 2D spectrogram samples
  - ehr_encoder.*   -> averaged over clients with active EHR samples (tempered weight)
  - shared layers   -> averaged over all participating clients (tempered weight)

Raw patient data is never communicated; only model parameter tensors and
aggregate modality sample counts are sent to the server.
"""
from typing import Dict, List, Optional
from collections import OrderedDict

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, Subset

import src.config as config


def extract_modality_counts(dataset: Dataset) -> Dict[str, int]:
    """Return aggregate sample counts {'total', 'ehr', 'ecg', 'spec'} for a client dataset."""
    if isinstance(dataset, ConcatDataset):
        totals = {"total": 0, "ehr": 0, "ecg": 0, "spec": 0}
        for sub in dataset.datasets:
            c = extract_modality_counts(sub)
            for k in totals:
                totals[k] += c[k]
        return totals

    if isinstance(dataset, Subset):
        base = dataset.dataset
        idx = np.asarray(dataset.indices, dtype=int)
        if hasattr(base, "mask"):
            m = base.mask[idx]
            if isinstance(m, torch.Tensor):
                m = m.detach().cpu().numpy()
            return {
                "total": int(len(idx)),
                "ehr": int((m[:, 0] > 0.5).sum()),
                "ecg": int((m[:, 1] > 0.5).sum()),
                "spec": int((m[:, 2] > 0.5).sum()),
            }
        # Recurse if nested Subset
        if isinstance(base, Subset):
            parent_idx = np.asarray(base.indices, dtype=int)[idx]
            return extract_modality_counts(Subset(base.dataset, parent_idx.tolist()))
        return {"total": int(len(idx)), "ehr": int(len(idx)), "ecg": 0, "spec": 0}

    if hasattr(dataset, "mask"):
        m = dataset.mask
        if isinstance(m, torch.Tensor):
            m = m.detach().cpu().numpy()
        return {
            "total": int(len(dataset)),
            "ehr": int((m[:, 0] > 0.5).sum()),
            "ecg": int((m[:, 1] > 0.5).sum()),
            "spec": int((m[:, 2] > 0.5).sum()),
        }

    n = len(dataset)
    return {"total": int(n), "ehr": int(n), "ecg": 0, "spec": 0}


def _parameter_bucket(param_name: str) -> str:
    """Map a state_dict key to its modality aggregation bucket."""
    if param_name.startswith("ecg_encoder.") or param_name.startswith("vitals_encoder."):
        return "ecg"
    if param_name.startswith("spec_encoder.") or param_name.startswith("imaging_encoder."):
        return "spec"
    if param_name.startswith("ehr_encoder."):
        return "ehr"
    return "total"


def modality_aware_fedavg(
    client_state_dicts: List[Dict[str, torch.Tensor]],
    client_modality_counts: List[Dict[str, int]],
    weight_power: float = config.FEDAVG_WEIGHT_POWER,
    fallback_state_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> OrderedDict[str, torch.Tensor]:
    """Aggregate client state dicts using Modality-Aware Federated Averaging.

    Parameters
    ----------
    client_state_dicts     : list of CPU/device state_dicts from each hospital client
    client_modality_counts : list of {'total', 'ehr', 'ecg', 'spec'} count dicts
    weight_power           : exponent applied to sample counts for shared/EHR layers
                             (1.0 = standard linear FedAvg, 0.5 = sqrt-tempered FedAvg)
    fallback_state_dict    : previous global state_dict used if a modality had 0 samples

    Returns
    -------
    OrderedDict[str, torch.Tensor] -- aggregated global state_dict on CPU
    """
    if not client_state_dicts:
        raise ValueError("client_state_dicts must be non-empty")
    if len(client_state_dicts) != len(client_modality_counts):
        raise ValueError("client_state_dicts and client_modality_counts length mismatch")

    keys = list(client_state_dicts[0].keys())
    aggregated: OrderedDict[str, torch.Tensor] = OrderedDict()

    for key in keys:
        sample_tensor = client_state_dicts[0][key].detach().cpu()

        # Non-floating buffers (e.g. int counters) or fixed STFT filterbanks
        if (not sample_tensor.is_floating_point()) or (".stft." in key):
            aggregated[key] = sample_tensor.clone()
            continue

        bucket = _parameter_bucket(key)
        raw_counts = [max(0, int(c.get(bucket, 0))) for c in client_modality_counts]
        active_indices = [i for i, cnt in enumerate(raw_counts) if cnt > 0]

        if not active_indices:
            if fallback_state_dict is not None and key in fallback_state_dict:
                aggregated[key] = fallback_state_dict[key].detach().cpu().clone()
            else:
                aggregated[key] = sample_tensor.clone()
            continue

        # Modality-specific encoders (ecg/spec) use linear sample weighting across
        # their active hospitals; shared/EHR layers use tempered weighting so a
        # much larger tabular-only hospital does not overwhelm cardiology centers.
        power = 1.0 if bucket in ("ecg", "spec") else weight_power
        weights = np.array([raw_counts[i] ** power for i in active_indices], dtype=np.float64)
        weights /= weights.sum()

        acc = torch.zeros_like(sample_tensor, dtype=torch.float64)
        for idx, w in zip(active_indices, weights):
            acc += client_state_dicts[idx][key].detach().cpu().to(torch.float64) * float(w)
        aggregated[key] = acc.to(dtype=sample_tensor.dtype)

    return aggregated
