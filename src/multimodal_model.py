"""
src/multimodal_model.py -- Presence-Masked Multimodal Cardiovascular Models.

Provides:
  1. CardioMultimodalNet (primary architecture for PTB-XL + cardio_train.csv):
       - TabularEHREncoder:       MLP + residual block on (values || obs_mask) -> R^EMBED_DIM
       - ECG1DResNetEncoder:      Multi-scale 1D-ResNet with GroupNorm on (12, 1000) -> R^EMBED_DIM
       - ECG2DSpectrogramEncoder: Deterministic Hann-windowed STFT filterbank + 2D-CNN
                                  with GroupNorm on leads (I, II, V1, V5) -> R^EMBED_DIM
       - GatedPresenceFusion:     Masked attention gating + presence-mask concatenation -> logit

     Key Federated Learning properties:
       - Uses GroupNorm and LayerNorm exclusively (zero BatchNorm running-stat drift
         across non-IID hospitals or zero-filled missing modalities).
       - Absent modalities are strictly zero-gated and masked with -inf in attention.
       - Handles any modality combination at inference time:
           * [1, 0, 0] -> Tabular CSV only (cardio_train.csv / outpatient)
           * [0, 1, 0] -> 1D ECG waveform only
           * [0, 1, 1] -> 1D ECG + 2D spectral waveform only
           * [1, 1, 0] -> Demographics/EHR + 1D ECG
           * [1, 1, 1] -> Full multimodal (EHR + 1D ECG + 2D Spectrogram)

  2. Legacy MultimodalFusionModel & ImageClassifier (preserved for MIMIC / image-only modes).
"""
import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import src.config as config


# ==============================================================================
# Primary Architecture: CardioMultimodalNet (CSV + 1D ECG + 2D Spectral ECG)
# ==============================================================================

class ResidualMLPBlock(nn.Module):
    """Pre-norm residual MLP block (LayerNorm -> GELU -> Linear -> Dropout -> Linear)."""

    def __init__(self, dim: int, dropout: float = config.DROPOUT):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularEHREncoder(nn.Module):
    """Encodes unified clinical tabular features + observed-feature mask -> EMBED_DIM."""

    def __init__(
        self,
        in_dim: int = config.UNIFIED_EHR_DIM,
        embed_dim: int = config.EMBED_DIM,
        dropout: float = config.DROPOUT,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res1 = ResidualMLPBlock(embed_dim, dropout=dropout)
        self.res2 = ResidualMLPBlock(embed_dim, dropout=dropout)
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, in_dim) -> (B, embed_dim)"""
        h = self.input_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.out_norm(h)


class ResBlock1D(nn.Module):
    """1D Residual Convolutional Block using GroupNorm (FL-safe, no batch stats)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 5,
        stride: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        padding = kernel_size // 2
        groups1 = min(8, out_ch)
        groups2 = min(8, out_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False)
        self.gn1 = nn.GroupNorm(groups1, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups2, out_ch)
        self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(groups2, out_ch),
            )
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.gn1(self.conv1(x)))
        out = self.drop(out)
        out = self.gn2(self.conv2(out))
        return F.gelu(out + self.shortcut(x))


class ECG1DResNetEncoder(nn.Module):
    """Multi-scale 1D-ResNet for 12-lead ECG waveforms (B, 12, 1000) -> (B, embed_dim)."""

    def __init__(
        self,
        in_leads: int = config.ECG_LEADS,
        embed_dim: int = config.EMBED_DIM,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.stage1 = ResBlock1D(32, 64, kernel_size=7, stride=2, dropout=dropout)
        self.stage2 = ResBlock1D(64, 96, kernel_size=5, stride=2, dropout=dropout)
        self.stage3 = ResBlock1D(96, 128, kernel_size=5, stride=2, dropout=dropout)
        self.stage4 = ResBlock1D(128, 128, kernel_size=3, stride=2, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(256, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 12, T) -> (B, embed_dim)"""
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        avg_pool = h.mean(dim=-1)
        max_pool = h.amax(dim=-1)
        return self.head(torch.cat([avg_pool, max_pool], dim=1))


class DeterministicSTFT2D(nn.Module):
    """Real-valued Hann-windowed STFT filterbank (MPS / CUDA / CPU native, no complex ops).

    Transforms selected ECG leads (B, L, T) into log-magnitude 2D spectrograms
    of shape (B, L, SPEC_SIZE, SPEC_SIZE).
    """

    def __init__(
        self,
        lead_indices: Tuple[int, ...] = config.SPEC_LEADS,
        n_fft: int = config.SPEC_N_FFT,
        hop_length: int = config.SPEC_HOP_LENGTH,
        out_size: int = config.SPEC_SIZE,
    ):
        super().__init__()
        self.lead_indices = tuple(lead_indices)
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.out_size = out_size

        n_freqs = n_fft // 2 + 1
        t = torch.arange(n_fft, dtype=torch.float32)
        window = 0.5 * (1.0 - torch.cos(2.0 * math.pi * t / n_fft))
        freqs = torch.arange(n_freqs, dtype=torch.float32).unsqueeze(1)
        angles = 2.0 * math.pi * freqs * t.unsqueeze(0) / n_fft

        cos_basis = (torch.cos(angles) * window.unsqueeze(0)).unsqueeze(1)  # (n_freqs, 1, n_fft)
        sin_basis = (torch.sin(angles) * window.unsqueeze(0)).unsqueeze(1)
        self.register_buffer("cos_basis", cos_basis)
        self.register_buffer("sin_basis", sin_basis)

    @torch.no_grad()
    def forward(self, x_ecg: torch.Tensor) -> torch.Tensor:
        """x_ecg: (B, 12, T) -> (B, len(lead_indices), out_size, out_size)"""
        selected = x_ecg[:, self.lead_indices, :]  # (B, C_s, T)
        bsz, n_ch, seq_len = selected.shape
        flat = selected.reshape(bsz * n_ch, 1, seq_len)

        real = F.conv1d(flat, self.cos_basis, stride=self.hop_length, padding=self.n_fft // 2)
        imag = F.conv1d(flat, self.sin_basis, stride=self.hop_length, padding=self.n_fft // 2)
        mag = torch.log1p(torch.sqrt(real * real + imag * imag + 1e-6))

        spec = mag.reshape(bsz, n_ch, mag.shape[1], mag.shape[2])
        spec = F.interpolate(
            spec,
            size=(self.out_size, self.out_size),
            mode="bilinear",
            align_corners=False,
        )
        # Per-sample standardization so spectral scale is invariant across devices
        mean = spec.mean(dim=(2, 3), keepdim=True)
        std = spec.std(dim=(2, 3), keepdim=True).clamp_min(1e-5)
        return (spec - mean) / std


class ECG2DSpectrogramEncoder(nn.Module):
    """2D-CNN encoder over deterministic multi-lead ECG STFT spectrograms."""

    def __init__(
        self,
        lead_indices: Tuple[int, ...] = config.SPEC_LEADS,
        embed_dim: int = config.EMBED_DIM,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.stft = DeterministicSTFT2D(lead_indices=lead_indices)
        in_ch = len(lead_indices)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(6, 24),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(64, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )

    def forward(self, x_ecg: torch.Tensor) -> torch.Tensor:
        """x_ecg: (B, 12, T) -> (B, embed_dim)"""
        spec = self.stft(x_ecg)
        h = self.conv(spec).flatten(1)
        return self.head(h)


class CardioMultimodalNet(nn.Module):
    """Presence-Masked Gated Multimodal Network for Cardiovascular Disease Prediction.

    Inputs
    ------
    x_ehr         : (B, n_ehr_features) -- scaled clinical features || observed mask
    x_ecg         : (B, 12, 1000)       -- 12-lead ECG waveform (zeros when absent)
    modality_mask : (B, 3)              -- [m_ehr, m_ecg_1d, m_ecg_spec_2d] in {0, 1}

    Outputs
    -------
    logits : (B,) -- raw logits for binary CVD classification (use BCEWithLogitsLoss)
    """

    def __init__(
        self,
        n_ehr_features: int = config.UNIFIED_EHR_DIM,
        embed_dim: int = config.EMBED_DIM,
        fused_dim: int = config.FUSED_DIM,
        dropout: float = config.DROPOUT,
    ):
        super().__init__()
        self.n_ehr_features = n_ehr_features
        self.embed_dim = embed_dim
        self.fused_dim = fused_dim
        self.n_modalities = 3

        self.ehr_encoder = TabularEHREncoder(n_ehr_features, embed_dim, dropout=dropout)
        self.ecg_encoder = ECG1DResNetEncoder(config.ECG_LEADS, embed_dim, dropout=0.15)
        self.spec_encoder = ECG2DSpectrogramEncoder(config.SPEC_LEADS, embed_dim, dropout=0.15)

        # Learned modality attention gate conditioned on embeddings + availability mask
        self.gate_net = nn.Sequential(
            nn.LayerNorm(self.n_modalities * embed_dim + self.n_modalities),
            nn.Linear(self.n_modalities * embed_dim + self.n_modalities, 64),
            nn.GELU(),
            nn.Linear(64, self.n_modalities),
        )

        # Fusion bottleneck: [z_gated || z_ehr || z_ecg || z_spec || mask]
        fusion_in = (self.n_modalities + 1) * embed_dim + self.n_modalities
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_in),
            nn.Linear(fusion_in, fused_dim),
            nn.LayerNorm(fused_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            ResidualMLPBlock(fused_dim, dropout=dropout),
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        x_ehr: torch.Tensor,
        x_ecg: torch.Tensor,
        modality_mask: torch.Tensor,
        return_attention: bool = False,
    ):
        # Compute each encoder strictly on the active subset of rows in the batch.
        # Saves >2-4x compute on heterogeneous mixed batches and guarantees exact
        # zero gradients for absent modalities.
        bsz = x_ehr.size(0)
        device = x_ehr.device
        dtype = x_ehr.dtype

        z_ehr = torch.zeros(bsz, self.embed_dim, device=device, dtype=dtype)
        active_ehr = modality_mask[:, 0] > 0.5
        if active_ehr.any():
            z_ehr[active_ehr] = self.ehr_encoder(x_ehr[active_ehr])

        z_ecg = torch.zeros(bsz, self.embed_dim, device=device, dtype=dtype)
        active_ecg = modality_mask[:, 1] > 0.5
        if active_ecg.any():
            z_ecg[active_ecg] = self.ecg_encoder(x_ecg[active_ecg])

        z_spec = torch.zeros(bsz, self.embed_dim, device=device, dtype=dtype)
        active_spec = modality_mask[:, 2] > 0.5
        if active_spec.any():
            z_spec[active_spec] = self.spec_encoder(x_ecg[active_spec])

        # Presence-masked attention weights across available modalities
        concat_emb = torch.cat([z_ehr, z_ecg, z_spec, modality_mask], dim=1)
        gate_logits = self.gate_net(concat_emb)
        # Mask unavailable modalities with large negative logit before softmax
        gate_logits = gate_logits.masked_fill(modality_mask <= 0.5, -1e4)
        alpha = torch.softmax(gate_logits, dim=1) * modality_mask
        alpha = alpha / alpha.sum(dim=1, keepdim=True).clamp_min(1e-6)

        stacked = torch.stack([z_ehr, z_ecg, z_spec], dim=1)  # (B, 3, D)
        z_gated = (stacked * alpha.unsqueeze(-1)).sum(dim=1)  # (B, D)

        fused_in = torch.cat([z_gated, z_ehr, z_ecg, z_spec, modality_mask], dim=1)
        z_patient = self.fusion(fused_in)
        logits = self.classifier(z_patient).squeeze(-1)
        if return_attention:
            return logits, alpha
        return logits


# ==============================================================================
# Legacy Architectures (preserved for MIMIC / image-only backwards compatibility)
# ==============================================================================

class EHREncoder(nn.Module):
    """Legacy MLP encoder for tabular EHR features -> EMBED_DIM-d embedding."""

    def __init__(
        self,
        n_features: int,
        embed_dim: int = config.EMBED_DIM,
        dropout: float = config.DROPOUT,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class VitalsEncoder(nn.Module):
    """Legacy 1D-CNN encoder for time-series vitals -> EMBED_DIM-d embedding."""

    def __init__(
        self,
        in_channels: int = config.VITALS_CHANNELS,
        embed_dim: int = config.EMBED_DIM,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(128, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.conv(x).squeeze(-1)
        return self.fc(x)


class ImagingEncoder(nn.Module):
    """Legacy 2D-CNN encoder for grayscale medical images -> EMBED_DIM-d embedding."""

    def __init__(
        self,
        in_channels: int = config.IMG_CHANNELS,
        embed_dim: int = config.EMBED_DIM,
    ):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.GroupNorm(8, 32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(
            nn.Linear(64, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x).view(x.size(0), -1)
        return self.fc(x)


class ImageClassifier(nn.Module):
    """Binary image-recognition model for image-only datasets."""

    def __init__(self, embed_dim: int = config.EMBED_DIM, dropout: float = config.DROPOUT):
        super().__init__()
        self.encoder = ImagingEncoder(config.IMG_CHANNELS, embed_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, x_img: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x_img)).squeeze(-1)


class MultimodalFusionModel(nn.Module):
    """Legacy 3-encoder fusion model (EHR + Vitals + Grayscale Image) for MIMIC."""

    def __init__(
        self,
        n_ehr_features: int,
        embed_dim: int = config.EMBED_DIM,
        fused_dim: int = config.FUSED_DIM,
        dropout: float = config.DROPOUT,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_modalities = 3
        self.ehr_encoder = EHREncoder(n_ehr_features, embed_dim, dropout)
        self.vitals_encoder = VitalsEncoder(config.VITALS_CHANNELS, embed_dim)
        self.imaging_encoder = ImagingEncoder(config.IMG_CHANNELS, embed_dim)

        fusion_input_dim = self.n_modalities * embed_dim + self.n_modalities
        self.fusion = nn.Sequential(
            nn.LayerNorm(fusion_input_dim),
            nn.Linear(fusion_input_dim, fused_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        x_ehr: torch.Tensor,
        x_vitals: torch.Tensor,
        x_img: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> torch.Tensor:
        z_ehr = self.ehr_encoder(x_ehr) * modality_mask[:, 0:1]
        z_vit = self.vitals_encoder(x_vitals) * modality_mask[:, 1:2]
        z_img = self.imaging_encoder(x_img) * modality_mask[:, 2:3]
        fused_input = torch.cat([z_ehr, z_vit, z_img, modality_mask], dim=1)
        z_patient = self.fusion(fused_input)
        return self.classifier(z_patient).squeeze(-1)
