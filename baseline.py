"""
baseline.py -- Phase 1: Centralized Baseline Training.

Trains a single model on the combined training sets of all hospitals to
establish a centralized performance ceiling before federated learning.

Supports:
  - hybrid_multimodal (default): PTB-XL 12-lead ECG + cardio_train.csv EHR
  - ptbxl_multimodal:            PTB-XL 3-site multimodal
  - tabular / image / multimodal (legacy modes)

Usage
-----
    python baseline.py
    python baseline.py --mode hybrid_multimodal --epochs 15
    python baseline.py --mode tabular
"""
import argparse
import copy
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

import src.config as config
from src.data_utils import prepare_selected_data, split_client_validation_sets, training_pos_weight
from src.model import build_model, save_checkpoint
from src.evaluate import (
    collect_predictions,
    evaluate_model,
    evaluate_multimodal_suite,
    evaluate_validation_macro_auc,
    find_best_threshold,
    forward_batch,
    print_report,
    save_metrics,
)
from src.ptbxl_data import PreparedMultimodalData
from src.visualize import plot_baseline_history, plot_confusion_matrix


def _make_centralized_loader(train_clients, batch_size: int) -> DataLoader:
    """Create a DataLoader with tempered per-hospital sampling when cohorts differ in size."""
    full_train = ConcatDataset(train_clients)
    if len(train_clients) <= 1:
        return DataLoader(full_train, batch_size=batch_size, shuffle=True, drop_last=False)

    sizes = [len(ds) for ds in train_clients]
    if max(sizes) / max(min(sizes), 1) <= 1.5:
        return DataLoader(full_train, batch_size=batch_size, shuffle=True, drop_last=False)

    # Tempered hospital sampling (total weight per hospital ~ n_k ** FEDAVG_WEIGHT_POWER)
    # ensures centralized training balances PTB-XL cardiology and primary-care CSV cohorts.
    sample_weights = []
    for ds in train_clients:
        n_k = len(ds)
        per_sample_w = (n_k ** config.FEDAVG_WEIGHT_POWER) / max(n_k, 1)
        sample_weights.append(np.full(n_k, per_sample_w, dtype=np.float64))
    weights_tensor = torch.from_numpy(np.concatenate(sample_weights))
    # Tempered epoch budget so centralized training matches FL compute cleanly
    num_samples = int(min(sum(sizes), 24_000))
    sampler = WeightedRandomSampler(weights_tensor, num_samples=num_samples, replacement=True)
    return DataLoader(full_train, batch_size=batch_size, sampler=sampler, drop_last=False)


def train_centralized(
    model: nn.Module,
    train_clients,
    validation_dataset,
    n_epochs: int,
    device: torch.device,
    pos_weight: torch.Tensor | None = None,
    validation_cohorts: dict | None = None,
) -> dict:
    """Train centralized model and select the best checkpoint by validation ROC-AUC."""
    loader = _make_centralized_loader(train_clients, config.BATCH_SIZE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(n_epochs, 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history = {"loss": [], "accuracy": [], "val_roc_auc": []}
    best_auc = float("-inf")
    best_state = copy.deepcopy(model.state_dict())
    remaining_patience = config.EARLY_STOPPING_PATIENCE

    for epoch in range(1, n_epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for batch in loader:
            optimizer.zero_grad()
            logits, y_batch = forward_batch(model, batch, device)
            loss = criterion(logits, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = len(y_batch)
            total_loss += loss.item() * bs
            preds = (torch.sigmoid(logits) >= 0.5).long()
            correct += (preds == y_batch.long()).sum().item()
            total += bs

        scheduler.step()
        epoch_loss = total_loss / max(total, 1)
        epoch_acc = correct / max(total, 1)
        history["loss"].append(epoch_loss)
        history["accuracy"].append(epoch_acc)

        if validation_cohorts:
            val_auc, cohort_metrics = evaluate_validation_macro_auc(model, validation_cohorts, device=device)
            cohort_str = " | ".join(
                f"{k}_auc={v['roc_auc']:.4f}" for k, v in cohort_metrics.items()
            )
        else:
            val_m = evaluate_model(model, validation_dataset, device=device)
            val_auc = val_m["roc_auc"]
            cohort_str = f"val_auc={val_auc:.4f}"

        history["val_roc_auc"].append(val_auc)

        if val_auc > best_auc:
            best_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
            remaining_patience = config.EARLY_STOPPING_PATIENCE
        else:
            remaining_patience -= 1

        print(
            f"  Epoch {epoch:02d}/{n_epochs} | "
            f"loss={epoch_loss:.4f} | acc={epoch_acc:.4f} | "
            f"macro_val_auc={val_auc:.4f} ({cohort_str})"
        )
        if remaining_patience == 0:
            print(
                f"  Early stopping after {config.EARLY_STOPPING_PATIENCE} epochs "
                "without validation AUC improvement."
            )
            break

    model.load_state_dict(best_state)
    history["best_val_roc_auc"] = best_auc
    return history


def main(mode: str | None = None, epochs: int | None = None) -> dict:
    if mode is not None:
        config.refresh_experiment_paths(mode)
    n_epochs = epochs if epochs is not None else config.BASELINE_EPOCHS

    print("\n" + "=" * 64)
    print("  FEDERATED CARDIO -- Centralized Baseline")
    print("=" * 64)

    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)

    device = config.get_device()
    print(f"\n[Baseline] Device     : {device}")
    print(f"[Baseline] Epochs     : {n_epochs}")
    print(f"[Baseline] Batch      : {config.BATCH_SIZE}")
    print(f"[Baseline] LR         : {config.LEARNING_RATE}")
    print(f"[Baseline] Data mode  : {config.DATA_MODE}")

    prepared = prepare_selected_data()
    if isinstance(prepared, PreparedMultimodalData):
        train_clients = prepared.hospital_train_datasets
        validation_dataset = prepared.validation_combined
        validation_cohorts = prepared.validation_datasets
        test_datasets = prepared.test_datasets
        test_dataset = test_datasets["combined"]
        n_features = prepared.n_ehr_features
    else:
        hospital_datasets, test_dataset, _scaler, n_features = prepared
        train_clients, validation_dataset = split_client_validation_sets(hospital_datasets)
        validation_cohorts = None
        test_datasets = None

    total_train = sum(len(ds) for ds in train_clients)
    print(f"\n[Baseline] Total training samples : {total_train:,}")
    print(f"[Baseline] Validation samples     : {len(validation_dataset):,}")
    print(f"[Baseline] Held-out test samples  : {len(test_dataset):,}")
    print(f"[Baseline] Tabular feature dim    : {n_features}")

    model = build_model(n_features).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n[Baseline] Model: {type(model).__name__} ({total_params:,} parameters)")

    print(f"\n[Baseline] Training for up to {n_epochs} epochs ...")
    pos_weight = training_pos_weight(train_clients, device)
    history = train_centralized(
        model,
        train_clients,
        validation_dataset,
        n_epochs,
        device,
        pos_weight=pos_weight,
        validation_cohorts=validation_cohorts,
    )

    os.makedirs(config.BASELINE_DIR, exist_ok=True)
    ckpt_path = os.path.join(config.BASELINE_DIR, "baseline_model.pt")
    save_checkpoint(model, ckpt_path)
    print(f"\n[Baseline] Model saved -> {ckpt_path}")

    val_probs, val_labels, _ = collect_predictions(model, validation_dataset, device=device)
    threshold = find_best_threshold(val_labels, val_probs)
    print(f"[Baseline] Validation-selected F1 threshold: {threshold:.2f}")

    metrics = evaluate_model(model, test_dataset, device=device, threshold=threshold)
    metrics["best_validation_roc_auc"] = history["best_val_roc_auc"]
    print_report(metrics.copy(), title="Centralized Baseline -- Held-Out Test Set")
    save_metrics(metrics, os.path.join(config.BASELINE_DIR, "metrics.json"))

    if test_datasets is not None:
        suite = evaluate_multimodal_suite(
            model,
            test_datasets,
            device=device,
            threshold=threshold,
            title="Centralized Baseline -- Cohort & Missing-Modality Test Suite",
        )
        save_metrics(suite, os.path.join(config.BASELINE_DIR, "suite_metrics.json"))

    plot_baseline_history(
        history,
        os.path.join(config.BASELINE_DIR, "training_history.png"),
    )
    plot_confusion_matrix(
        metrics["confusion_matrix"],
        os.path.join(config.BASELINE_DIR, "confusion_matrix.png"),
        title="Centralized Baseline -- Confusion Matrix",
    )

    print(f"\n[Baseline] All results saved to: {config.BASELINE_DIR}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Centralized baseline training.")
    parser.add_argument("--mode", type=str, default=None, help="Override config.DATA_MODE")
    parser.add_argument("--epochs", type=int, default=None, help="Override BASELINE_EPOCHS")
    args = parser.parse_args()
    main(mode=args.mode, epochs=args.epochs)
